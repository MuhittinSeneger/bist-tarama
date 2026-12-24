import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import borsapy as bp
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
import requests
from scipy.signal import argrelextrema

# ==================== AYARLAR ====================
TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN") or "").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()

TAKIP_DOSYASI = "aktif_formasyonlar.json"
OZET_DOSYASI = "gunluk_ozet.json"
ARSIV_DOSYASI = "islem_arsivi.json"

SABAH_GORSEL_1 = "sabah_bulteni_1.png"
SABAH_GORSEL_2 = "sabah_bulteni_2_kap.png"
GUNSONU_GORSEL_1 = "gunsonu_1_genel.png"
GUNSONU_GORSEL_2 = "gunsonu_2_tarama.png"
PERYODIK_GORSEL_DOSYASI = "periyodik_performans.png"

ENDEKSLER = ["XU030", "XU100"]
SEKTOR_LISTESI = [
    ("XBANK", "Bankacılık"),
    ("XSGRT", "Sigorta"),
    ("XGMYO", "GYO"),
    ("XGIDA", "Gıda"),
    ("XELKT", "Elektrik"),
    ("XUTEK", "Teknoloji"),
    ("XHOLD", "Holding"),
    ("XUSIN", "Sınai"),
    ("XILTM", "İletişim"),
    ("XULAS", "Ulaştırma"),
]

MIN_RR_ORANI = 1.75
MIN_HACIM_ORANI = 1.3
KIRILIM_ALT_YAKINLIK_PCT = 0.006
KIRILIM_UST_TOLERANS_PCT = 0.012
PERİYOT_MAX_STOP = {"1h": 0.030, "4h": 0.040, "1d": 0.055}  # Periyoda göre esnek stop
MIN_GUNLUK_TL_HACIM = 30_000_000
MAX_PDDD = 20.0
BAR_SAYISI = 120

PERIYOTLAR = ["1h", "4h", "1d"]
PERIYOT_GECMIS = {"1h": "3mo", "4h": "3mo", "1d": "1y"}
PERIYOT_ETIKET = {"1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}
PERIYOT_KISA = {"1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}

# ==================== YARDIMCI FONKSİYONLAR ====================
def tr_simdi():
    return datetime.now(timezone(timedelta(hours=3)))

def json_yukle(dosya, varsayilan):
    if not os.path.exists(dosya):
        return varsayilan
    try:
        with open(dosya, "r", encoding="utf-8") as f:
            veri = json.load(f)
        return veri if isinstance(veri, type(varsayilan)) else varsayilan
    except Exception as e:
        print(f"[JSON-OKU-HATA] {dosya}: {e}", flush=True)
        return varsayilan

def json_kaydet(dosya, veri):
    try:
        with open(dosya, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[JSON-KAYDET-HATA] {dosya}: {e}", flush=True)

def ozet_yukle():
    bugun = tr_simdi().strftime("%Y-%m-%d")
    varsayilan = {
        "tarih": bugun,
        "sabah_gonderildi": False,
        "ogle_gonderildi": False,
        "rapor_gonderildi": False,
        "haftalik_gonderildi": False,
        "aylik_gonderildi": False,
        "yeni": [],
        "kapanan": [],
        "uyarilar": [],
    }
    veri = json_yukle(OZET_DOSYASI, varsayilan)
    if veri.get("tarih") != bugun:
        return varsayilan
    for k, v in varsayilan.items():
        veri.setdefault(k, v)
    return veri

def _kod_gecerli_mi(kod: str) -> bool:
    s = str(kod or "").strip().upper()
    haric = {"XU100", "XU030", "XUTUM", "XBANK", "XUSIN", "XYILDIZ", "XUHIZ", "XHOLD", "XULAS", "XGMYO", "XUTEK", "XSGRT", "XGIDA", "XELKT", "XILTM"}
    if not s or s in haric:
        return False
    return s.isalpha() and 3 <= len(s) <= 6

def _kodlari_topla(obj, hedef_set: set):
    if obj is None:
        return
    if isinstance(obj, pd.DataFrame):
        for col in ("symbol", "Symbol", "ticker", "Ticker", "code", "Code", "hisse", "Kod"):
            if col in obj.columns:
                for v in obj[col].dropna().tolist():
                    kod = str(v).strip().upper()
                    if _kod_gecerli_mi(kod):
                        hedef_set.add(kod)
                return
        for v in obj.index.tolist():
            kod = str(v).strip().upper()
            if _kod_gecerli_mi(kod):
                hedef_set.add(kod)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _kod_gecerli_mi(k):
                hedef_set.add(str(k).strip().upper())
            _kodlari_topla(v, hedef_set)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            if isinstance(item, dict):
                val = item.get("symbol") or item.get("ticker") or item.get("code") or item.get("kod")
                if _kod_gecerli_mi(val):
                    hedef_set.add(str(val).strip().upper())
            else:
                kod = str(item).strip().upper()
                if _kod_gecerli_mi(kod):
                    hedef_set.add(kod)

def tedbirli_hisseleri_al() -> set:
    tedbirliler = set()
    try:
        url = "https://borsaistanbul.com"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        if resp.ok and resp.text:
            tablolar = pd.read_html(resp.text)
            for df in tablolar:
                if len(df) > 120:
                    continue
                for col in df.columns:
                    if any(k in str(col).lower() for k in ("kod", "pay", "sembol", "bülten")):
                        for val in df[col].dropna().tolist():
                            kod = str(val).strip().upper()
                            if _kod_gecerli_mi(kod):
                                tedbirliler.add(kod)
    except Exception as e:
        print(f"[WARN] Tedbir listesi alınamadı: {e}", flush=True)
    return tedbirliler

def sembol_listesi_al():
    kodlar = set()
    for fn_name in ("ana_pazar", "yildiz_pazar", "bist_ana_pazar", "bist_yildiz_pazar", "bist_tickers", "tickers", "symbols"):
        fn = getattr(bp, fn_name, None)
        if callable(fn):
            try:
                _kodlari_topla(fn(), kodlar)
            except Exception:
                pass
    if hasattr(bp, "index_components"):
        for endeks in ("XU030", "XU100", "XUTUM"):
            try:
                _kodlari_topla(bp.index_components(endeks), kodlar)
            except Exception:
                pass
    if hasattr(bp, "Index"):
        for endeks in ("XU030", "XU100", "XUTUM"):
            try:
                idx_obj = bp.Index(endeks)
                for attr in ("components", "constituents", "symbols", "tickers"):
                    if hasattr(idx_obj, attr):
                        val = getattr(idx_obj, attr)
                        _kodlari_topla(val() if callable(val) else val, kodlar)
                        break
            except Exception:
                pass
    tedbirli_set = tedbirli_hisseleri_al()
    hisseler = sorted(k for k in kodlar if k not in ENDEKSLER and k not in tedbirli_set)
    semboller = list(ENDEKSLER) + hisseler
    print(f"[INFO] Taranacak sembol: {len(semboller)} (Tedbirli elenen: {len(tedbirli_set)})", flush=True)
    return semboller, len(tedbirli_set)

def df_normalize(df):
    if df is None or df.empty:
        return None
    d = df.copy()
    rename_map = {}
    for col in d.columns:
        low = str(col).lower()
        if low == "open": rename_map[col] = "Open"
        elif low == "high": rename_map[col] = "High"
        elif low == "low": rename_map[col] = "Low"
        elif low == "close": rename_map[col] = "Close"
        elif low == "volume": rename_map[col] = "Volume"
    d = d.rename(columns=rename_map)
    if not {"Open", "High", "Low", "Close"}.issubset(set(d.columns)):
        return None
    if "Volume" not in d.columns:
        d["Volume"] = 0.0
    if not isinstance(d.index, pd.DatetimeIndex):
        for col in ("Date", "Datetime", "date", "datetime", "time", "timestamp"):
            if col in d.columns:
                d.index = pd.to_datetime(d[col], errors="coerce")
                break
        else:
            d.index = pd.to_datetime(d.index, errors="coerce")
    d = d[~d.index.isna()].sort_index()
    if getattr(d.index, "tz", None) is not None:
        d.index = d.index.tz_localize(None)
    d = d[~d.index.duplicated(keep="last")]
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    return d if len(d) >= 45 else None

def periyot_gercek_mi(df, periyot):
    if len(df) < 10:
        return False
    try:
        idx = pd.to_datetime(df.index)
        ns = idx.to_numpy(dtype="datetime64[ns]").astype("int64")
        diffs = np.diff(ns) / 1e9
        diffs = diffs[diffs > 0]
        if len(diffs) == 0:
            return True
        med_saat = float(np.median(diffs)) / 3600.0
        if periyot == "1h" and not (0.8 <= med_saat <= 18.0):
            return False
        if periyot == "1d" and not (12.0 <= med_saat <= 156.0):
            return False
        return True
    except Exception:
        return True

def veri_cek(sembol, periyot, deneme=2, tail_limit=BAR_SAYISI):
    gecmis = PERIYOT_GECMIS.get(periyot, "1y")
    for i in range(deneme):
        try:
            time.sleep(0.15)
            if sembol.startswith("X") and len(sembol) <= 6:
                raw = bp.Index(sembol).history(period=gecmis, interval=periyot)
            else:
                raw = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
            df = df_normalize(raw)
            if df is None or not periyot_gercek_mi(df, periyot):
                return None
            return df.tail(tail_limit).copy() if tail_limit else df.copy()
        except Exception as e:
            if "429" in str(e) and i < deneme - 1:
                time.sleep(2.5 * (i + 1))
                continue
            return None
    return None

def saatlikten_4s_uret(df_1h_tam):
    if df_1h_tam is None or len(df_1h_tam) < 80:
        return None
    df_4h = df_1h_tam.resample("4h", offset="2h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    return df_4h.tail(BAR_SAYISI).copy() if len(df_4h) >= 50 else None

def temel_veri_al(sembol):
    if sembol in ENDEKSLER:
        return "-", "-", None, None
    try:
        t_obj = bp.Ticker(sembol)
        info = getattr(t_obj, "info", {}) or {}
        fk = info.get("trailingPE") or info.get("pe") or info.get("fk")
        pddd = info.get("priceToBook") or info.get("pb") or info.get("pddd")
        hasilat = info.get("totalRevenue") or info.get("revenue") or info.get("satislar")
        fk_str = f"{float(fk):.2f}" if fk else "-"
        pddd_val = float(pddd) if pddd is not None else None
        pddd_str = f"{pddd_val:.2f}" if pddd_val is not None else "-"
        hasilat_val = float(hasilat) if hasilat else None
        return fk_str, pddd_str, pddd_val, hasilat_val
    except Exception:
        return "-", "-", None, None

def spek_veya_sig_mi(df_1d, pddd_val=None):
    if df_1d is None or len(df_1d) < 20:
        return True
    if pddd_val is not None and (pddd_val <= 0 or pddd_val > MAX_PDDD):
        return True
    son20 = df_1d.tail(20)
    tl_hacim = (son20["Close"] * son20["Volume"]).mean()
    if tl_hacim < MIN_GUNLUK_TL_HACIM:
        return True
    gunluk_degisim = son20["Close"].pct_change().abs()
    if (gunluk_degisim >= 0.095).sum() >= 2:
        return True
    gunluk_marj = ((son20["High"] - son20["Low"]) / son20["Low"].replace(0, np.nan)).mean()
    if pd.notna(gunluk_marj) and gunluk_marj > 0.065:
        return True
    return False

def kuresel_ve_kur_bilgisi_al():
    sonuc = {
        "USD/TRY": ("-", 0.0),
        "EUR/TRY": ("-", 0.0),
        "ONS ALTIN": ("-", 0.0),
        "BRENT": ("-", 0.0),
        "S&P 500": ("-", 0.0),
        "NASDAQ": ("-", 0.0),
    }
    sembol_map = [
        ("USD/TRY", ["USDTRY=X", "USD/TRY"]),
        ("EUR/TRY", ["EURTRY=X", "EUR/TRY"]),
        ("ONS ALTIN", ["GC=F", "XAUUSD=X"]),
        ("BRENT", ["BZ=F"]),
        ("S&P 500", ["^GSPC"]),
        ("NASDAQ", ["^IXIC"]),
    ]
    for etiket, adaylar in sembol_map:
        for kod in adaylar:
            try:
                raw = bp.Ticker(kod).history(period="5d", interval="1d")
                df = df_normalize(raw)
                if df is not None and len(df) >= 2:
                    son = float(df["Close"].iloc[-1])
                    onc = float(df["Close"].iloc[-2])
                    deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
                    sonuc[etiket] = (f"{son:,.2f}", round(deg, 2))
                    break
            except Exception:
                continue
    return sonuc

def kap_bildirimleri_al():
    bildirimler = []
    try:
        if hasattr(bp, "kap_news") or hasattr(bp, "news"):
            fn = getattr(bp, "kap_news", None) or getattr(bp, "news", None)
            haberler = fn() if callable(fn) else []
            for h in (haberler or [])[:40]:
                baslik = str(h.get("title") or h.get("baslik") or "")
                kod = str(h.get("symbol") or h.get("ticker") or h.get("kod") or "").strip().upper()
                if not _kod_gecerli_mi(kod):
                    continue
                tur = "GENEL KAP"
                if any(k in baslik.lower() for k in ("yeni iş", "sözleşme", "ihale", "sipariş")):
                    tur = "YENİ İŞ İLİŞKİSİ"
                elif any(k in baslik.lower() for k in ("sermaye", "bedelsiz", "bedelli", "temettü")):
                    tur = "SERMAYE / TEMETTÜ"
                elif any(k in baslik.lower() for k in ("geri alım", "pay alım")):
                    tur = "PAY ALIMI"
                else:
                    continue

                oran_str = ""
                m_oran = re.search(r"%\s*(\d+(?:[.,]\d+)?)", baslik)
                if m_oran:
                    oran_str = f"Yıllık Satışa Oranı: %{m_oran.group(1)}"
                elif tur == "YENİ İŞ İLİŞKİSİ":
                    m_tutar = re.search(r"(\d[\d.,]*)\s*(milyon|milyar|tl|usd|eur)", baslik.lower())
                    if m_tutar:
                        _, _, _, hasilat = temel_veri_al(kod)
                        if hasilat and hasilat > 0:
                            sayi = float(m_tutar.group(1).replace(".", "").replace(",", "."))
                            birim = m_tutar.group(2)
                            carpan = 1e9 if "milyar" in birim else (1e6 if "milyon" in birim else 1.0)
                            if "usd" in birim: carpan *= 51.6
                            elif "eur" in birim: carpan *= 55.3
                            hesap_oran = (sayi * carpan / hasilat) * 100.0
                            if 0.1 <= hesap_oran <= 500:
                                oran_str = f"Yıllık Satışa Oranı: ~%{hesap_oran:.1f}"

                bildirimler.append({
                    "sembol": kod,
                    "tur": tur,
                    "baslik": baslik[:95],
                    "oran": oran_str,
                })
                if len(bildirimler) >= 8:
                    break
    except Exception as e:
        print(f"[INFO] KAP akışı pas geçildi: {e}", flush=True)
    return bildirimler
# ==================== TEKNİK İNDİKATÖRLER & KALİTE SKORU ====================
def ema_hesapla(seri, periyot):
    return seri.ewm(span=periyot, adjust=False).mean()

def rsi_hesapla(seri, periyot=14):
    delta = seri.diff()
    kazanc = delta.clip(lower=0).ewm(alpha=1 / periyot, adjust=False).mean()
    kayip = (-delta.clip(upper=0)).ewm(alpha=1 / periyot, adjust=False).mean()
    rs = kazanc / kayip.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def macd_hesapla(seri):
    macd = ema_hesapla(seri, 12) - ema_hesapla(seri, 26)
    sinyal = ema_hesapla(macd, 9)
    return macd, sinyal

def bollinger_hesapla(seri, periyot=20, std_carpan=2.0):
    orta = seri.rolling(periyot).mean()
    std = seri.rolling(periyot).std()
    return orta + std_carpan * std, orta, orta - std_carpan * std

def hacim_orani_hesapla(df):
    if "Volume" not in df.columns or len(df) < 21:
        return 1.0
    ort = df["Volume"].iloc[-21:-1].mean()
    son = df["Volume"].iloc[-1]
    return float(son / ort) if ort and ort > 0 else 1.0

def kalite_skoru_hesapla(df, kirilim_seviyesi, hedef, stop):
    son = float(df["Close"].iloc[-1])
    if son <= 0 or stop >= son or hedef <= son:
        return 0, {}
    ema20 = float(ema_hesapla(df["Close"], 20).iloc[-1])
    ema50 = float(ema_hesapla(df["Close"], 50).iloc[-1])
    rsi_val = float(rsi_hesapla(df["Close"], 14).iloc[-1])
    macd, sinyal = macd_hesapla(df["Close"])
    hacim_orani = hacim_orani_hesapla(df)
    rr = (hedef - son) / max(son - stop, 1e-6)

    puan = 0
    if son > ema20:
        puan += 15
    if ema20 > ema50:
        puan += 15
    if 48 <= rsi_val <= 66:
        puan += 20
    elif 40 <= rsi_val <= 72:
        puan += 10
    if float(macd.iloc[-1]) > float(sinyal.iloc[-1]):
        puan += 15
    if hacim_orani >= 1.5:
        puan += 20
    elif hacim_orani >= MIN_HACIM_ORANI:
        puan += 12
    if rr >= 2.2:
        puan += 15
    elif rr >= MIN_RR_ORANI:
        puan += 8

    detay = {
        "rsi": round(rsi_val, 1),
        "hacim": round(hacim_orani, 2),
        "rr": round(rr, 2),
        "ema_durum": "EMA20 Üstü" if son > ema20 else "EMA20 Altı",
    }
    return min(puan, 100), detay

def hedef_stop_ayarla(son_fiyat, ham_hedef, ham_stop, periyot="1d", yon="YUKARI"):
    max_stop_pct = PERİYOT_MAX_STOP.get(periyot, 0.030)
    if yon == "YUKARI":
        en_dusuk_stop = son_fiyat * (1.0 - max_stop_pct)
        stop = max(ham_stop, en_dusuk_stop)
        if stop >= son_fiyat * 0.994:
            stop = son_fiyat * (1.0 - max_stop_pct)
        risk = son_fiyat - stop
        hedef = max(ham_hedef, son_fiyat + risk * MIN_RR_ORANI)
    else:
        en_yuksek_stop = son_fiyat * (1.0 + max_stop_pct)
        stop = min(ham_stop, en_yuksek_stop)
        if stop <= son_fiyat * 1.006:
            stop = son_fiyat * (1.0 + max_stop_pct)
        risk = stop - son_fiyat
        hedef = min(ham_hedef, son_fiyat - risk * MIN_RR_ORANI)
    return round(hedef, 2), round(stop, 2)

def sinyal_durumu_belirle(df, boyun, yon="YUKARI"):
    if boyun <= 0 or len(df) < 2:
        return None, 0.0
    son_kapanis = float(df["Close"].iloc[-1])
    son_acilis = float(df["Open"].iloc[-1])
    onceki_kapanis = float(df["Close"].iloc[-2])
    hacim_orani = hacim_orani_hesapla(df)
    fark_pct = ((son_kapanis - boyun) / boyun) * 100.0

    if yon == "YUKARI":
        yesil_mum = son_kapanis > son_acilis
        if -1.0 <= fark_pct < -KIRILIM_ALT_YAKINLIK_PCT * 100.0:
            return "ON_UYARI", round(fark_pct, 2)
        if (
            -KIRILIM_ALT_YAKINLIK_PCT * 100.0 <= fark_pct <= KIRILIM_UST_TOLERANS_PCT * 100.0
            and yesil_mum
            and hacim_orani >= MIN_HACIM_ORANI
            and onceki_kapanis <= boyun * 1.005
        ):
            return "TEYITLI", round(fark_pct, 2)
    else:
        kirmizi_mum = son_kapanis < son_acilis
        if KIRILIM_ALT_YAKINLIK_PCT * 100.0 < fark_pct <= 1.0:
            return "ON_UYARI", round(fark_pct, 2)
        if (
            -KIRILIM_UST_TOLERANS_PCT * 100.0 <= fark_pct <= KIRILIM_ALT_YAKINLIK_PCT * 100.0
            and kirmizi_mum
            and hacim_orani >= MIN_HACIM_ORANI
            and onceki_kapanis >= boyun * 0.995
        ):
            return "TEYITLI", round(fark_pct, 2)
    return None, round(fark_pct, 2)

# ==================== FORMASYON & FİBONACCİ TESPİTİ ====================
def pivotlari_bul(df, pencere=5):
    yuksekler = df["High"].values
    dusukler = df["Low"].values
    tepe_idx = argrelextrema(yuksekler, np.greater_equal, order=pencere)[0]
    dip_idx = argrelextrema(dusukler, np.less_equal, order=pencere)[0]
    return tepe_idx, dip_idx

def dusen_trend_ve_ucgen_bul(df, periyot="1d"):
    n = len(df)
    if n < 50:
        return None
    tepe_idx, dip_idx = pivotlari_bul(df, pencere=5)
    son_fiyat = float(df["Close"].iloc[-1])

    if len(tepe_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        if t2 - t1 >= 8 and n - 1 - t2 <= 25:
            y1, y2 = float(df["High"].iloc[t1]), float(df["High"].iloc[t2])
            if y2 < y1 * 0.992:
                egim_ust = (y2 - y1) / (t2 - t1)
                direnc_simdi = y2 + egim_ust * ((n - 1) - t2)
                dip_aralik = float(df["Low"].iloc[t1:n].min())
                yukseklik = max(y1 - dip_aralik, son_fiyat * 0.04)

                formasyon_adi = "Düşen Trend"
                yon = "YUKARI"
                if len(dip_idx) >= 2:
                    d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
                    if d2 - d1 >= 8:
                        l1, l2 = float(df["Low"].iloc[d1]), float(df["Low"].iloc[d2])
                        egim_alt = (l2 - l1) / (d2 - d1)
                        if egim_alt < 0 and abs(egim_alt) < abs(egim_ust):
                            formasyon_adi = "Alçalan Kama"
                        elif egim_alt > 0:
                            formasyon_adi = "Simetrik Üçgen"

                durum, fark_pct = sinyal_durumu_belirle(df, direnc_simdi, yon="YUKARI")
                if durum:
                    ham_hedef = direnc_simdi + yukseklik * 0.85
                    ham_stop = min(float(df["Low"].iloc[-3:].min()) * 0.992, direnc_simdi * 0.97)
                    hedef, stop = hedef_stop_ayarla(son_fiyat, ham_hedef, ham_stop, periyot=periyot, yon="YUKARI")
                    puan, detay = kalite_skoru_hesapla(df, direnc_simdi, hedef, stop)
                    if puan >= 55:
                        return {
                            "ad": formasyon_adi,
                            "yon": yon,
                            "durum": durum,
                            "fark_pct": fark_pct,
                            "boyun": round(direnc_simdi, 2),
                            "hedef": hedef,
                            "stop": stop,
                            "puan": puan,
                            "detay": detay,
                            "cizgi_ust": [(t1, y1), (n - 1, direnc_simdi)],
                        }
    return None

def klasik_formasyon_bul(df, periyot="1d"):
    n = len(df)
    if n < 55:
        return None
    tepe_idx, dip_idx = pivotlari_bul(df, pencere=5)
    son_fiyat = float(df["Close"].iloc[-1])

    if len(dip_idx) >= 2:
        d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
        if 8 <= (d2 - d1) <= 45 and (n - 1 - d2) <= 18:
            l1, l2 = float(df["Low"].iloc[d1]), float(df["Low"].iloc[d2])
            if abs(l1 - l2) / max(l1, 1e-6) <= 0.025:
                ara_tepe = float(df["High"].iloc[d1:d2 + 1].max())
                yukseklik = ara_tepe - min(l1, l2)
                if yukseklik > son_fiyat * 0.03:
                    durum, fark_pct = sinyal_durumu_belirle(df, ara_tepe, yon="YUKARI")
                    if durum:
                        hedef, stop = hedef_stop_ayarla(
                            son_fiyat, ara_tepe + yukseklik * 0.9, min(l1, l2) * 0.985, periyot=periyot, yon="YUKARI"
                        )
                        puan, detay = kalite_skoru_hesapla(df, ara_tepe, hedef, stop)
                        if puan >= 55:
                            return {
                                "ad": "İkili Dip",
                                "yon": "YUKARI",
                                "durum": durum,
                                "fark_pct": fark_pct,
                                "boyun": round(ara_tepe, 2),
                                "hedef": hedef,
                                "stop": stop,
                                "puan": puan,
                                "detay": detay,
                                "cizgi_ust": [(d1, ara_tepe), (n - 1, ara_tepe)],
                            }

    if len(dip_idx) >= 3:
        d1, d2, d3 = int(dip_idx[-3]), int(dip_idx[-2]), int(dip_idx[-1])
        if (n - 1 - d3) <= 18 and (d3 - d1) <= 65:
            l1, l2, l3 = float(df["Low"].iloc[d1]), float(df["Low"].iloc[d2]), float(df["Low"].iloc[d3])
            if l2 < l1 * 0.985 and l2 < l3 * 0.985 and abs(l1 - l3) / max(l1, 1e-6) <= 0.035:
                t_sol = float(df["High"].iloc[d1:d2 + 1].max())
                t_sag = float(df["High"].iloc[d2:d3 + 1].max())
                boyun = max(t_sol, t_sag)
                yukseklik = boyun - l2
                if yukseklik > son_fiyat * 0.035:
                    durum, fark_pct = sinyal_durumu_belirle(df, boyun, yon="YUKARI")
                    if durum:
                        hedef, stop = hedef_stop_ayarla(
                            son_fiyat, boyun + yukseklik * 0.9, l3 * 0.985, periyot=periyot, yon="YUKARI"
                        )
                        puan, detay = kalite_skoru_hesapla(df, boyun, hedef, stop)
                        if puan >= 55:
                            return {
                                "ad": "TOBO",
                                "yon": "YUKARI",
                                "durum": durum,
                                "fark_pct": fark_pct,
                                "boyun": round(boyun, 2),
                                "hedef": hedef,
                                "stop": stop,
                                "puan": puan,
                                "detay": detay,
                                "cizgi_ust": [(d1, boyun), (n - 1, boyun)],
                            }
    return None

def fibonacci_formasyon_bul(df, periyot="1d"):
    n = len(df)
    if n < 55:
        return None
    pencere = df.tail(90)
    dip = float(pencere["Low"].min())
    tepe = float(pencere["High"].max())
    dip_pos = int(np.argmin(pencere["Low"].values))
    tepe_pos = int(np.argmax(pencere["High"].values))
    fark = tepe - dip
    if fark <= 0 or fark / max(dip, 1e-6) < 0.08:
        return None

    son_fiyat = float(df["Close"].iloc[-1])
    son_acilis = float(df["Open"].iloc[-1])
    onceki_fiyat = float(df["Close"].iloc[-2])
    hacim_orani = hacim_orani_hesapla(df)

    if dip_pos < tepe_pos:
        fib_0382 = tepe - fark * 0.382
        fib_0500 = tepe - fark * 0.500
        fib_0618 = tepe - fark * 0.618
        if fib_0618 * 0.985 <= son_fiyat <= fib_0500 * 1.015:
            if son_fiyat > son_acilis and son_fiyat > onceki_fiyat and hacim_orani >= MIN_HACIM_ORANI:
                hedef, stop = hedef_stop_ayarla(son_fiyat, tepe, fib_0618 * 0.975, periyot=periyot, yon="YUKARI")
                puan, detay = kalite_skoru_hesapla(df, fib_0500, hedef, stop)
                if puan >= 55:
                    return {
                        "ad": "Fib Golden Zone AL",
                        "yon": "YUKARI",
                        "durum": "TEYITLI",
                        "fark_pct": round(((son_fiyat - fib_0500) / fib_0500) * 100.0, 2),
                        "boyun": round(fib_0500, 2),
                        "hedef": hedef,
                        "stop": stop,
                        "puan": puan,
                        "detay": detay,
                        "fib_seviyeler": {"0.382": fib_0382, "0.500": fib_0500, "0.618": fib_0618},
                    }
    else:
        fib_0214 = dip + fark * 0.214
        fib_0382 = dip + fark * 0.382
        if dip < son_fiyat <= fib_0214 * 1.008 and onceki_fiyat <= fib_0214:
            if son_fiyat > son_acilis and son_fiyat > onceki_fiyat and hacim_orani >= MIN_HACIM_ORANI:
                hedef, stop = hedef_stop_ayarla(son_fiyat, fib_0382, dip * 0.98, periyot=periyot, yon="YUKARI")
                puan, detay = kalite_skoru_hesapla(df, fib_0214, hedef, stop)
                if puan >= 55:
                    return {
                        "ad": "Fib Dip Bölgesi AL",
                        "yon": "YUKARI",
                        "durum": "TEYITLI",
                        "fark_pct": round(((son_fiyat - fib_0214) / fib_0214) * 100.0, 2),
                        "boyun": round(fib_0214, 2),
                        "hedef": hedef,
                        "stop": stop,
                        "puan": puan,
                        "detay": detay,
                        "fib_seviyeler": {"0.214": fib_0214, "0.382": fib_0382},
                    }
    return None

# ==================== TELEGRAM & SİNYAL GRAFİK ÇİZİMİ ====================
def telegram_mesaj_gonder(metin):
    if not TOKEN or not CHAT_ID or not metin:
        return
    url = "https://" + "api.telegram.org/bot" + TOKEN + "/sendMessage"
    parcalar = [metin[i:i + 4000] for i in range(0, len(metin), 4000)]
    for p in parcalar:
        try:
            requests.post(
                url,
                json={"chat_id": CHAT_ID, "text": p, "parse_mode": "HTML", "disable_web_page_preview": True},
                timeout=20,
            )
            time.sleep(0.3)
        except Exception as e:
            print(f"[TG-MSG-HATA] {e}", flush=True)

def telegram_foto_gonder(dosya_yolu, aciklama=""):
    if not TOKEN or not CHAT_ID or not os.path.exists(dosya_yolu):
        return
    url = "https://" + "api.telegram.org/bot" + TOKEN + "/sendPhoto"
    try:
        with open(dosya_yolu, "rb") as f:
            requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": aciklama[:1020], "parse_mode": "HTML"},
                files={"photo": f},
                timeout=30,
            )
    except Exception as e:
        print(f"[TG-FOTO-HATA] {e}", flush=True)

def grafik_ciz_ve_gonder(df, sembol, periyot, sonuc, fk_str="-", pddd_str="-"):
    dosya = f"grafik_{sembol}_{periyot}.png"
    goster_df = df.tail(75).copy()
    ema20 = ema_hesapla(goster_df["Close"], 20)
    ema50 = ema_hesapla(goster_df["Close"], 50)
    bb_ust, _, bb_alt = bollinger_hesapla(goster_df["Close"], 20, 2.0)

    ek_cizimler = [
        mpf.make_addplot(ema20, color="#38bdf8", width=1.2),
        mpf.make_addplot(ema50, color="#f59e0b", width=1.2),
        mpf.make_addplot(bb_ust, color="#64748b", width=0.8, linestyle="--"),
        mpf.make_addplot(bb_alt, color="#64748b", width=0.8, linestyle="--"),
    ]

    yatay_cizgiler = [sonuc["boyun"], sonuc["hedef"], sonuc["stop"]]
    yatay_renkler = ["#facc15", "#22c55e", "#ef4444"]
    for _, sev in (sonuc.get("fib_seviyeler") or {}).items():
        yatay_cizgiler.append(float(sev))
        yatay_renkler.append("#a855f7")

    mc = mpf.make_marketcolors(up="#22c55e", down="#ef4444", edge="inherit", wick="inherit", volume="in")
    stil = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, facecolor="#0b1120", gridcolor="#1e293b")

    per_ad = PERIYOT_ETIKET.get(periyot, periyot)
    baslik = f"{sembol} [{per_ad}] • {sonuc['ad']} • Puan: {sonuc['puan']}/100"
    fig, axes = mpf.plot(
        goster_df,
        type="candle",
        style=stil,
        volume=True,
        addplot=ek_cizimler,
        hlines=dict(hlines=yatay_cizgiler, colors=yatay_renkler, linewidths=1.1, linestyle="--"),
        title=baslik,
        figsize=(12, 6.8),
        returnfig=True,
    )
    fig.text(0.5, 0.5, "MSNGR", fontsize=85, color="#ffffff", alpha=0.05, ha="center", va="center", rotation=25)
    fig.savefig(dosya, dpi=150, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig)

    son_fiyat = float(df["Close"].iloc[-1])
    detay = sonuc.get("detay", {})
    etiket = "🚨 <b>ONAYLI KIRILIM</b>" if sonuc["durum"] == "TEYITLI" else "⏳ <b>KIRILIMA YAKIN (ÖN UYARI)</b>"
    mesaj = (
        f"{etiket}\n"
        f"📌 <b>#{sembol}</b> [{per_ad}] — <b>{sonuc['ad']}</b>\n"
        f"💰 Fiyat: <b>{son_fiyat:.2f} TL</b> | Eşik: <b>{sonuc['boyun']:.2f}</b> (%{sonuc['fark_pct']:+.2f})\n"
        f"🎯 1. Hedef: <b>{sonuc['hedef']:.2f}</b> | 🛑 Stop: <b>{sonuc['stop']:.2f}</b>\n"
        f"📊 R/R: <b>{detay.get('rr', '-')}</b> | RSI: <b>{detay.get('rsi', '-')}</b> | Hacim: <b>{detay.get('hacim', '-')}x</b>\n"
        f"💎 F/K: <b>{fk_str}</b> | PD/DD: <b>{pddd_str}</b> | Kalite: <b>{sonuc['puan']}/100</b>"
    )
    telegram_foto_gonder(dosya, mesaj)
    if os.path.exists(dosya):
        os.remove(dosya)
# ==================== AKTİF POZİSYON & HİBRİT İZ SÜREN STOP TAKİBİ ====================
def aktif_formasyonlari_kontrol_et(aktifler, ozet):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    bugun_str = tr_simdi().strftime("%Y-%m-%d")
    silinecekler = []

    for anahtar, kayit in list(aktifler.items()):
        sembol = kayit.get("sembol")
        periyot = kayit.get("periyot")
        if not sembol or not periyot:
            continue

        df = veri_cek(sembol, "1h" if periyot == "4h" else periyot, tail_limit=30)
        if df is None or df.empty:
            continue
        if periyot == "4h":
            df_4h = saatlikten_4s_uret(veri_cek(sembol, "1h", tail_limit=150))
            if df_4h is not None:
                df = df_4h

        son_fiyat = float(df["Close"].iloc[-1])
        giris = float(kayit.get("giris", son_fiyat))
        hedef = float(kayit.get("hedef", 0))
        stop = float(kayit.get("stop", 0))
        zirve = max(float(kayit.get("zirve", giris)), son_fiyat)
        kayit["zirve"] = round(zirve, 2)
        kayit["son_fiyat"] = round(son_fiyat, 2)
        kar_pct = ((son_fiyat - giris) / giris * 100.0) if giris > 0 else 0.0
        kayit["kar_pct"] = round(kar_pct, 2)

        per_ad = PERIYOT_ETIKET.get(periyot, periyot)

        # 1. STOP KONTROLÜ (Başlangıç stopu, maliyete çekilmiş stop veya iz süren kâr koruma stopu)
        if stop > 0 and son_fiyat <= stop:
            gercek_kar = ((stop - giris) / giris * 100.0) if giris > 0 else kar_pct
            if gercek_kar >= 1.0:
                etiket_tur = "KÂR KORUMA STOP"
                ikon = "🎯"
            elif gercek_kar >= -0.3:
                etiket_tur = "MALİYET STOP"
                ikon = "🛡️"
            else:
                etiket_tur = "ZARAR-KES STOP"
                ikon = "🛑"

            ozet["kapanan"].append({
                "sembol": sembol,
                "periyot": periyot,
                "formasyon": kayit.get("formasyon", "-"),
                "durum": etiket_tur,
                "kar_pct": round(gercek_kar, 2),
                "fiyat": round(stop, 2),
            })
            arsiv.append({
                "tarih": bugun_str,
                "sembol": sembol,
                "periyot": periyot,
                "formasyon": kayit.get("formasyon", "-"),
                "sonuc": etiket_tur,
                "kar_pct": round(gercek_kar, 2),
            })
            telegram_mesaj_gonder(
                f"{ikon} <b>{etiket_tur}</b> | <b>#{sembol}</b> [{per_ad}]\n"
                f"Formasyon: {kayit.get('formasyon')} | Çıkış: <b>{stop:.2f} TL</b> | Net: <b>%{gercek_kar:+.2f}</b>"
            )
            silinecekler.append(anahtar)
            continue

        # 2. 1. HEDEF ONAYI + İZ SÜREN STOP KİLİTLEME (İşlemi kapatmaz, kârı kilitleyip trendi sürer)
        if hedef > 0 and son_fiyat >= hedef and not kayit.get("hedef_gecildi"):
            kayit["hedef_gecildi"] = True
            yeni_stop = round(max(stop, hedef * 0.985, zirve * 0.975), 2)
            kayit["stop"] = yeni_stop
            kayit["maliyete_cekildi"] = True
            telegram_mesaj_gonder(
                f"🚀 <b>1. HEDEF GEÇİLDİ (İZ SÜREN AKTİF)</b> | <b>#{sembol}</b> [{per_ad}]\n"
                f"Fiyat: <b>{son_fiyat:.2f} TL</b> (%{kar_pct:+.2f}) | Yeni İz Süren Stop: <b>{yeni_stop:.2f} TL</b>"
            )

        # 3. KADEMELİ KÂR KİLİTLEME & ZİRVE TAKİPLİ İZ SÜREN STOP
        if kayit.get("hedef_gecildi") or kar_pct >= 10.0:
            iz_stop = round(zirve * 0.972, 2)
            if iz_stop > stop:
                kayit["stop"] = iz_stop
        elif kar_pct >= 7.0:
            kilit_stop = round(giris * 1.035, 2)
            if kilit_stop > stop:
                kayit["stop"] = kilit_stop
                kayit["maliyete_cekildi"] = True
        elif kar_pct >= 3.5 and not kayit.get("maliyete_cekildi"):
            if giris > stop:
                kayit["stop"] = round(giris, 2)
                kayit["maliyete_cekildi"] = True

    for k in silinecekler:
        aktifler.pop(k, None)
    json_kaydet(ARSIV_DOSYASI, arsiv[-500:])

# ==================== SABAH 08:30 BÜLTENİ (2 SAYFA GÖRSEL + DETAYLI METİN) ====================
def sabah_bulteni_olustur_ve_gonder(semboller, tedbirli_sayisi, aktifler, ozet):
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    kuresel = kuresel_ve_kur_bilgisi_al()
    kap_listesi = kap_bildirimleri_al()

    # Endeks ve sektör verileri
    endeks_kartlar = []
    xu100_destek, xu100_direnc, xu100_rsi, xu100_ema_durum = "-", "-", "-", "EMA20 Üstü"
    for kod, ad in [("XU100", "XU100"), ("XU030", "XU030"), ("XBANK", "XBANK"), ("XUSIN", "XUSIN"), ("XULAS", "XULAS")]:
        df_e = veri_cek(kod, "1d", tail_limit=60)
        if df_e is not None and len(df_e) >= 20:
            son = float(df_e["Close"].iloc[-1])
            onc = float(df_e["Close"].iloc[-2])
            deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
            renk = "#15803d" if deg >= 0 else "#b91c1c"
            endeks_kartlar.append((ad, f"{son:,.2f} (%{deg:+.2f})", renk))
            if kod == "XU100":
                ema20 = float(ema_hesapla(df_e["Close"], 20).iloc[-1])
                ma50 = float(df_e["Close"].rolling(50).mean().iloc[-1])
                rsi_v = float(rsi_hesapla(df_e["Close"], 14).iloc[-1])
                d1 = float(df_e["Low"].tail(10).min())
                r1 = float(df_e["High"].tail(10).max())
                xu100_destek = f"{ema20:,.0f} / {d1:,.0f}"
                xu100_direnc = f"{r1:,.0f} / {ma50:,.0f} (MA50)"
                xu100_rsi = f"{rsi_v:.0f}"
                xu100_ema_durum = "EMA20 Üstü" if son >= ema20 else "EMA20 Altı"

    # Kırılıma yakın adayları paralel tara
    adaylar = []
    yukselis_sayisi, dusus_sayisi = 0, 0
    kap_sembol_set = {k["sembol"] for k in kap_listesi}

    def _sabah_aday_tara(s):
        if s in ENDEKSLER:
            return None, 0
        df_1d = veri_cek(s, "1d", tail_limit=100)
        if df_1d is None or len(df_1d) < 30:
            return None, 0
        yon_flag = 1 if float(df_1d["Close"].iloc[-1]) >= float(df_1d["Close"].iloc[-2]) else -1
        if spek_veya_sig_mi(df_1d):
            return None, yon_flag
        bulunan = []
        for fn in (dusen_trend_ve_ucgen_bul, klasik_formasyon_bul):
            res = fn(df_1d, periyot="1d")
            if res and res["durum"] == "ON_UYARI":
                bulunan.append((s, "1d", res))
        fib_res = fibonacci_formasyon_bul(df_1d, periyot="1d")
        if bulunan and fib_res:
            bulunan[0][2]["cift_onay"] = True
        return bulunan, yon_flag

    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in as_completed({ex.submit(_sabah_aday_tara, s): s for s in semboller[:320]}):
            try:
                res_list, y_flag = fut.result()
                if y_flag > 0:
                    yukselis_sayisi += 1
                elif y_flag < 0:
                    dusus_sayisi += 1
                if res_list:
                    adaylar.extend(res_list)
            except Exception:
                pass

    adaylar.sort(key=lambda x: (not x[2].get("cift_onay", False), abs(x[2]["fark_pct"])))

    # Açık pozisyon özeti
    hedefe_yakin, stopa_yakin = [], []
    karda_sayisi = 0
    for k, v in aktifler.items():
        kp = float(v.get("kar_pct", 0))
        if kp > 0:
            karda_sayisi += 1
        sf = float(v.get("son_fiyat", 0))
        hf = float(v.get("hedef", 0))
        st = float(v.get("stop", 0))
        per_ad = PERIYOT_ETIKET.get(v.get("periyot", "1d"), "GÜNLÜK")
        if sf > 0 and hf > sf and ((hf - sf) / sf * 100.0) <= 3.5:
            hedefe_yakin.append((v["sembol"], per_ad, f"Hedefe %{(hf - sf) / sf * 100:.1f} Kaldı"))
        if sf > 0 and st > 0 and ((sf - st) / sf * 100.0) <= 1.2:
            stopa_yakin.append((v["sembol"], per_ad, f"Stopa %{(sf - st) / sf * 100:.1f} Kaldı"))

    # --- SAYFA 1/2 ÇİZİMİ ---
    fig = plt.figure(figsize=(16, 9.2), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    ax.text(0.03, 0.945, "MSNGR • SEANS ÖNCESİ PİYASA & İZLEME BÜLTENİ", color="#ffffff", fontsize=18.5, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.945, simdi_str, color="#38bdf8", fontsize=13.5, fontweight="bold", ha="right", va="center")

    xp = 0.03
    for ad, val, bg in endeks_kartlar[:5]:
        ax.text(xp, 0.88, f" {ad}: {val} ", color="#ffffff", fontsize=11.5, fontweight="bold", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.45", facecolor=bg, edgecolor="#334155"))
        xp += 0.19

    kur_satir = (
        f"KÜRESEL & KUR:   USD/TRY: {kuresel['USD/TRY'][0]}   |   ONS ALTIN: {kuresel['ONS ALTIN'][0]} $   |   "
        f"BRENT: {kuresel['BRENT'][0]} $   |   S&P 500: %{kuresel['S&P 500'][1]:+.2f}   |   NASDAQ: %{kuresel['NASDAQ'][1]:+.2f}"
    )
    ax.add_patch(patches.FancyBboxPatch((0.03, 0.805), 0.94, 0.045, boxstyle="round,pad=0.005", facecolor="#1e293b", edgecolor="#334155"))
    ax.text(0.045, 0.827, kur_satir, color="#e2e8f0", fontsize=11, fontweight="bold", ha="left", va="center")

    sutun1_satirlar = []
    for s, p, r in adaylar[:7]:
        per_ad = PERIYOT_ETIKET.get(p, p)
        ikon = "⭐" if r.get("cift_onay") else ("🔥" if s in kap_sembol_set else "○")
        renk = "#facc15" if r.get("cift_onay") else ("#38bdf8" if s in kap_sembol_set else "#22c55e")
        sutun1_satirlar.append((f"{ikon} {s} [{per_ad}]", f"{r['ad']} • %{r['fark_pct']:+.2f}", renk))
    if not sutun1_satirlar:
        sutun1_satirlar.append(("○ Yakın Aday Yok", "Seans içi kırılım bekleniyor", "#94a3b8"))

    sutun2_satirlar = []
    for s, pa, acik in hedefe_yakin[:3]:
        sutun2_satirlar.append((f"🎯 {s} [{pa}]", acik, "#22c55e"))
    for s, pa, acik in stopa_yakin[:3]:
        sutun2_satirlar.append((f"🛑 {s} [{pa}]", acik, "#ef4444"))
    sutun2_satirlar.append(("📊 Toplam Takip:", f"{len(aktifler)} Aktif  |  {karda_sayisi} Kârda", "#38bdf8"))

    sutun3_satirlar = [
        ("📍 XU100 Destek:", xu100_destek, "#ef4444"),
        ("📍 XU100 Direnç:", xu100_direnc, "#22c55e"),
        ("📈 Trend & RSI:", f"{xu100_ema_durum} • RSI(14): {xu100_rsi}", "#38bdf8"),
        ("📊 Piyasa Genişliği:", f"{yukselis_sayisi} ▲ / {dusus_sayisi} ▼", "#cbd5e1"),
        ("🚫 Elenen Tedbirli:", f"{tedbirli_sayisi} Hisse Filtrelendi", "#f59e0b"),
        ("💡 Günün Notu:", "Açılışta İlk 15 Dk Hacim Teyidi Önemli", "#ffffff"),
    ]

    for baslik, renk, x0, satirlar in [
        ("1. KIRILIMA EN YAKIN ADAYLAR", "#22c55e", 0.03, sutun1_satirlar),
        ("2. AÇIK POZİSYON & KRİTİK SEVİYELER", "#f59e0b", 0.355, sutun2_satirlar),
        ("3. BIST 100 TEKNİK & PİYASA GÖRÜNÜMÜ", "#38bdf8", 0.68, sutun3_satirlar),
    ]:
        ax.add_patch(patches.FancyBboxPatch((x0, 0.09), 0.29, 0.685, boxstyle="round,pad=0.006", facecolor="#111827", edgecolor="#334155", linewidth=1.2))
        ax.add_patch(plt.Rectangle((x0, 0.09), 0.006, 0.685, facecolor=renk, edgecolor="none"))
        ax.text(x0 + 0.018, 0.742, baslik, color="#ffffff", fontsize=12.5, fontweight="bold", ha="left", va="center")
        ax.plot([x0 + 0.015, x0 + 0.275], [0.715, 0.715], color="#334155", linewidth=1.2)
        ys = 0.665
        for sol, sag, cr in satirlar[:7]:
            ax.text(x0 + 0.018, ys, sol, color="#ffffff", fontsize=11.5, fontweight="bold", ha="left", va="center")
            ax.text(x0 + 0.275, ys - 0.032, sag, color=cr, fontsize=10.5, fontweight="bold", ha="right", va="center")
            ax.plot([x0 + 0.018, x0 + 0.275], [ys - 0.052, ys - 0.052], color="#1e293b", linewidth=0.8)
            ys -= 0.082

    ax.text(0.5, 0.04, "MSNGR PRO • Sayfa 1/2: Piyasa & Teknik Görünüm • KAP Detayları 2. Görseldedir • Yatırım tavsiyesi değildir.",
            color="#94a3b8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    fig.savefig(SABAH_GORSEL_1, dpi=190, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig)
    telegram_foto_gonder(SABAH_GORSEL_1, f"🌅 <b>MSNGR SEANS ÖNCESİ BÜLTENİ (Sayfa 1/2)</b> — {simdi_str}")
    if os.path.exists(SABAH_GORSEL_1):
        os.remove(SABAH_GORSEL_1)

    # --- SAYFA 2/2: KAP & YENİ İŞ İLİŞKİLERİ ---
    if kap_listesi:
        fig2 = plt.figure(figsize=(15.5, 8.2), facecolor="#0b1120")
        ax2 = fig2.add_axes([0, 0, 1, 1])
        ax2.set_facecolor("#0b1120")
        ax2.axis("off")
        ax2.text(0.03, 0.935, "MSNGR • ÖNEMLİ KAP BİLDİRİMLERİ & YENİ İŞ İLİŞKİLERİ", color="#ffffff", fontsize=18, fontweight="bold", ha="left", va="center")
        ax2.text(0.97, 0.935, f"Sayfa 2/2 • {simdi_str}", color="#facc15", fontsize=13, fontweight="bold", ha="right", va="center")

        yk = 0.83
        aday_set = {a[0] for a in adaylar}
        for item in kap_listesi[:6]:
            eslesme = "  🔥 [TEKNİK KIRILIMA YAKIN]" if item["sembol"] in aday_set else ""
            ax2.add_patch(patches.FancyBboxPatch((0.03, yk - 0.085), 0.94, 0.10, boxstyle="round,pad=0.005", facecolor="#111827", edgecolor="#334155"))
            ax2.text(0.045, yk - 0.02, f"#{item['sembol']}  •  {item['tur']}{eslesme}", color="#38bdf8", fontsize=12.5, fontweight="bold", ha="left", va="center")
            if item["oran"]:
                ax2.text(0.955, yk - 0.02, item["oran"], color="#22c55e", fontsize=12.5, fontweight="bold", ha="right", va="center")
            ax2.text(0.045, yk - 0.062, item["baslik"], color="#e2e8f0", fontsize=11, ha="left", va="center")
            yk -= 0.125

        ax2.text(0.5, 0.04, "MSNGR PRO • KAP & Yıllık Satış Oranı Analizi • Yatırım tavsiyesi değildir.", color="#94a3b8", fontsize=10.5, ha="center", va="center")
        fig2.savefig(SABAH_GORSEL_2, dpi=190, bbox_inches="tight", facecolor="#0b1120")
        plt.close(fig2)
        telegram_foto_gonder(SABAH_GORSEL_2, f"📰 <b>MSNGR KAP & YENİ İŞ İLİŞKİLERİ (Sayfa 2/2)</b> — {simdi_str}")
        if os.path.exists(SABAH_GORSEL_2):
            os.remove(SABAH_GORSEL_2)

    detay_satirlar = [f"📋 <b>SEANS ÖNCESİ DETAYLI İZLEME LİSTESİ ({simdi_str})</b>"]
    if adaylar:
        detay_satirlar.append("\n🎯 <b>Kırılıma En Yakın Adaylar:</b>")
        for s, p, r in adaylar[:10]:
            per_ad = PERIYOT_ETIKET.get(p, p)
            yildiz = "⭐ " if r.get("cift_onay") else "• "
            detay_satirlar.append(
                f"{yildiz}<b>#{s}</b> [{per_ad}] — {r['ad']} | Eşik: <b>{r['boyun']:.2f}</b> (%{r['fark_pct']:+.2f}) | Hedef: <b>{r['hedef']:.2f}</b> | Stop: <b>{r['stop']:.2f}</b>"
            )
    if kap_listesi:
        detay_satirlar.append("\n📰 <b>Öne Çıkan KAP Bildirimleri:</b>")
        for k in kap_listesi[:6]:
            oran_ek = f" (<b>{k['oran']}</b>)" if k["oran"] else ""
            detay_satirlar.append(f"• <b>#{k['sembol']}</b> — {k['baslik']}{oran_ek}")

    telegram_mesaj_gonder("\n".join(detay_satirlar))
    ozet["sabah_gonderildi"] = True
    json_kaydet(OZET_DOSYASI, ozet)

# ==================== 2 DOSYALI GÜN SONU RAPORU (18:15) ====================
def gun_sonu_raporu_gonder(aktifler, ozet):
    simdi = tr_simdi()
    if ozet.get("rapor_gonderildi"):
        return

    simdi_str = simdi.strftime("%d.%m.%Y • %H:%M TSİ")
    kuresel = kuresel_ve_kur_bilgisi_al()

    # 1. BIST Genel Verileri & Sektör Performansları
    bist100_str, bist30_str = "-", "-"
    for kod in ("XU100", "XU030"):
        df_e = veri_cek(kod, "1d", tail_limit=5)
        if df_e is not None and len(df_e) >= 2:
            son = float(df_e["Close"].iloc[-1])
            onc = float(df_e["Close"].iloc[-2])
            deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
            if kod == "XU100":
                bist100_str = f"{son:,.2f} (%{deg:+.2f})"
            else:
                bist30_str = f"{son:,.2f} (%{deg:+.2f})"

    sektor_sonuclari = []
    for skod, sad in SEKTOR_LISTESI:
        df_s = veri_cek(skod, "1d", tail_limit=5)
        if df_s is not None and len(df_s) >= 2:
            son = float(df_s["Close"].iloc[-1])
            onc = float(df_s["Close"].iloc[-2])
            deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
            sektor_sonuclari.append((f"{sad} ({skod})", round(deg, 2)))
    sektor_sonuclari.sort(key=lambda x: x[1], reverse=True)

    # BIST En Çok Yükselen / Düşenler (Örnek tarama havuzundan)
    semboller, _ = sembol_listesi_al()
    gunluk_degisimler = []
    yukselis_say, dusus_say = 0, 0

    def _gunluk_deg_cek(s):
        if s in ENDEKSLER:
            return None
        df_d = veri_cek(s, "1d", tail_limit=3)
        if df_d is not None and len(df_d) >= 2:
            son = float(df_d["Close"].iloc[-1])
            onc = float(df_d["Close"].iloc[-2])
            if onc > 0:
                return (s, round(son, 2), round((son - onc) / onc * 100.0, 2))
        return None

    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in as_completed({ex.submit(_gunluk_deg_cek, s): s for s in semboller[:350]}):
            res = fut.result()
            if res:
                gunluk_degisimler.append(res)
                if res[2] > 0:
                    yukselis_say += 1
                elif res[2] < 0:
                    dusus_say += 1

    gunluk_degisimler.sort(key=lambda x: x[2], reverse=True)
    en_cok_yukselen = gunluk_degisimler[:5]
    en_cok_dusen = sorted(gunluk_degisimler, key=lambda x: x[2])[:5]

    # --- DOSYA 1: BIST GENEL PİYASA ÖZETİ ---
    fig1 = plt.figure(figsize=(15.5, 9.2), facecolor="#0b1120")
    ax1 = fig1.add_axes([0, 0, 1, 1])
    ax1.set_facecolor("#0b1120")
    ax1.axis("off")

    ax1.text(0.03, 0.945, "MSNGR • BIST GENEL PİYASA ÖZETİ (1/2)", color="#ffffff", fontsize=18.5, fontweight="bold", ha="left", va="center")
    ax1.text(0.97, 0.945, simdi_str, color="#38bdf8", fontsize=13.5, fontweight="bold", ha="right", va="center")

    ax1.text(0.03, 0.87, f"  BIST 100: {bist100_str}  ", color="#ffffff", fontsize=12.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#15803d", edgecolor="#334155"))
    ax1.text(0.36, 0.87, f"  BIST 30: {bist30_str}  ", color="#ffffff", fontsize=12.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#15803d", edgecolor="#334155"))
    ax1.text(0.68, 0.87, f"  GENİŞLİK: {yukselis_say} ▲ / {dusus_say} ▼  ", color="#ffffff", fontsize=12.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#1e293b", edgecolor="#334155"))

    kur_txt = (
        f"USD/TRY: {kuresel['USD/TRY'][0]} (%{kuresel['USD/TRY'][1]:+.2f})   |   "
        f"EUR/TRY: {kuresel['EUR/TRY'][0]} (%{kuresel['EUR/TRY'][1]:+.2f})   |   "
        f"ONS ALTIN: {kuresel['ONS ALTIN'][0]} $   |   BRENT: {kuresel['BRENT'][0]} $"
    )
    ax1.add_patch(patches.FancyBboxPatch((0.03, 0.795), 0.94, 0.045, boxstyle="round,pad=0.005", facecolor="#1e293b", edgecolor="#334155"))
    ax1.text(0.045, 0.817, kur_txt, color="#e2e8f0", fontsize=11, fontweight="bold", ha="left", va="center")

    # En Çok Yükselenler & Düşenler
    for baslik_yd, liste_yd, renk_yd, x_yd in [
        ("BIST EN ÇOK YÜKSELENLER", en_cok_yukselen, "#22c55e", 0.03),
        ("BIST EN ÇOK DÜŞENLER", en_cok_dusen, "#ef4444", 0.51),
    ]:
        ax1.add_patch(patches.FancyBboxPatch((x_yd, 0.44), 0.46, 0.33, boxstyle="round,pad=0.006", facecolor="#111827", edgecolor="#334155"))
        ax1.add_patch(plt.Rectangle((x_yd, 0.44), 0.006, 0.33, facecolor=renk_yd, edgecolor="none"))
        ax1.text(x_yd + 0.02, 0.74, baslik_yd, color="#ffffff", fontsize=12.5, fontweight="bold", ha="left", va="center")
        y_row = 0.68
        for kod_h, fyt_h, deg_h in liste_yd:
            ax1.text(x_yd + 0.02, y_row, kod_h, color="#ffffff", fontsize=11.5, fontweight="bold", ha="left", va="center")
            ax1.text(x_yd + 0.25, y_row, f"{fyt_h:.2f} TL", color="#cbd5e1", fontsize=11, ha="center", va="center")
            ax1.text(x_yd + 0.44, y_row, f"%{deg_h:+.2f}", color=renk_yd, fontsize=11.5, fontweight="bold", ha="right", va="center")
            y_row -= 0.052

    # Sektör Endeksleri Bar Grafiği
    ax1.add_patch(patches.FancyBboxPatch((0.03, 0.08), 0.94, 0.33, boxstyle="round,pad=0.006", facecolor="#111827", edgecolor="#334155"))
    ax1.text(0.05, 0.38, "SEKTÖR ENDEKSLERİ PERFORMANSI", color="#38bdf8", fontsize=12.5, fontweight="bold", ha="left", va="center")
    max_abs = max([abs(x[1]) for x in sektor_sonuclari] + [1.0])
    for idx_s, (s_ad, s_deg) in enumerate(sektor_sonuclari[:10]):
        col_i = idx_s // 5
        row_i = idx_s % 5
        bx = 0.05 + col_i * 0.47
        by = 0.32 - row_i * 0.048
        bar_renk = "#22c55e" if s_deg >= 0 else "#ef4444"
        ax1.text(bx, by, s_ad, color="#e2e8f0", fontsize=10.5, fontweight="bold", ha="left", va="center")
        bar_w = (abs(s_deg) / max_abs) * 0.14
        ax1.add_patch(plt.Rectangle((bx + 0.21, by - 0.01), max(bar_w, 0.005), 0.02, facecolor=bar_renk, edgecolor="none"))
        ax1.text(bx + 0.43, by, f"%{s_deg:+.2f}", color=bar_renk, fontsize=10.5, fontweight="bold", ha="right", va="center")

    ax1.text(0.5, 0.035, "MSNGR PRO • Borsa İstanbul Genel Piyasa Karnesi • Yatırım tavsiyesi değildir.", color="#94a3b8", fontsize=10.5, ha="center", va="center")
    fig1.savefig(GUNSONU_GORSEL_1, dpi=190, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig1)
    telegram_foto_gonder(GUNSONU_GORSEL_1, f"📊 <b>BIST GENEL PİYASA ÖZETİ (1/2)</b> — {simdi_str}")
    if os.path.exists(GUNSONU_GORSEL_1):
        os.remove(GUNSONU_GORSEL_1)

    # --- DOSYA 2: MSNGR TARAMA & PORTFÖY KARNESİ ---
    aktif_list = sorted(aktifler.values(), key=lambda x: float(x.get("kar_pct", 0)), reverse=True)
    hedef_ustu_say = sum(1 for x in aktif_list if x.get("hedef_gecildi"))
    kapanan_list = ozet.get("kapanan", [])
    yeni_list = ozet.get("yeni", [])

    fig2 = plt.figure(figsize=(16, 9.2), facecolor="#0b1120")
    ax2 = fig2.add_axes([0, 0, 1, 1])
    ax2.set_facecolor("#0b1120")
    ax2.axis("off")

    ax2.text(0.03, 0.945, "MSNGR • TARAMA & PORTFÖY PERFORMANS KARNESİ (2/2)", color="#ffffff", fontsize=18, fontweight="bold", ha="left", va="center")
    ax2.text(0.97, 0.945, simdi_str, color="#38bdf8", fontsize=13.5, fontweight="bold", ha="right", va="center")

    kpi_kartlar = [
        (f"Aktif Takip: {len(aktif_list)}", "#1e3a8a", 0.03),
        (f"Yeni Alım: {len(yeni_list)}", "#0369a1", 0.27),
        (f"1. Hedef Üstü (İz Süren): {hedef_ustu_say}", "#15803d", 0.50),
        (f"Kapanan (Stop / Kâr Koruma): {len(kapanan_list)}", "#b91c1c", 0.76),
    ]
    for k_txt, k_bg, k_x in kpi_kartlar:
        ax2.text(k_x, 0.87, f"  {k_txt}  ", color="#ffffff", fontsize=11.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.45", facecolor=k_bg, edgecolor="#334155"))

    s1_rows = []
    for item in aktif_list[:7]:
        pa = PERIYOT_ETIKET.get(item.get("periyot", "1d"), "GÜNLÜK")
        kp = float(item.get("kar_pct", 0))
        yildiz = "🚀 " if item.get("hedef_gecildi") else ""
        s1_rows.append((f"{yildiz}{item['sembol']} [{pa}]", f"{item.get('formasyon')} • %{kp:+.2f}", "#22c55e" if kp >= 0 else "#ef4444"))
    if not s1_rows:
        s1_rows.append(("Aktif Pozisyon Yok", "-", "#94a3b8"))

    s2_rows = []
    for item in kapanan_list[:7]:
        pa = PERIYOT_ETIKET.get(item.get("periyot", "1d"), "GÜNLÜK")
        kp = float(item.get("kar_pct", 0))
        renk_k = "#22c55e" if kp >= 1.0 else ("#38bdf8" if kp >= -0.3 else "#ef4444")
        s2_rows.append((f"{item['sembol']} [{pa}]", f"{item.get('durum')} • %{kp:+.2f}", renk_k))
    if not s2_rows:
        s2_rows.append(("Bugün Kapanan İşlem Yok", "Tüm pozisyonlar takipte", "#94a3b8"))

    en_zayif_aktif = sorted(aktif_list, key=lambda x: float(x.get("kar_pct", 0)))[:7]
    s3_rows = []
    for item in en_zayif_aktif:
        pa = PERIYOT_ETIKET.get(item.get("periyot", "1d"), "GÜNLÜK")
        kp = float(item.get("kar_pct", 0))
        s3_rows.append((f"{item['sembol']} [{pa}]", f"{item.get('formasyon')} • %{kp:+.2f}", "#f59e0b" if kp >= -2.0 else "#ef4444"))
    if not s3_rows:
        s3_rows.append(("Kayıt Yok", "-", "#94a3b8"))

    for baslik_p, renk_p, x_p, rows_p in [
        ("1. DEVAM EDEN EN GÜÇLÜLER", "#22c55e", 0.03, s1_rows),
        ("2. GÜN İÇİ KAPANANLAR (YÜZDE)", "#f59e0b", 0.355, s2_rows),
        ("3. STOP SINIRINA YAKLAŞANLAR", "#ef4444", 0.68, s3_rows),
    ]:
        ax2.add_patch(patches.FancyBboxPatch((x_p, 0.09), 0.29, 0.72, boxstyle="round,pad=0.006", facecolor="#111827", edgecolor="#334155"))
        ax2.add_patch(plt.Rectangle((x_p, 0.09), 0.006, 0.72, facecolor=renk_p, edgecolor="none"))
        ax2.text(x_p + 0.018, 0.775, baslik_p, color="#ffffff", fontsize=12.5, fontweight="bold", ha="left", va="center")
        ax2.plot([x_p + 0.015, x_p + 0.275], [0.745, 0.745], color="#334155", linewidth=1.2)
        yp = 0.695
        for sol, sag, cr in rows_p:
            ax2.text(x_p + 0.018, yp, sol, color="#ffffff", fontsize=11.5, fontweight="bold", ha="left", va="center")
            ax2.text(x_p + 0.275, yp - 0.032, sag, color=cr, fontsize=10.5, fontweight="bold", ha="right", va="center")
            ax2.plot([x_p + 0.018, x_p + 0.275], [yp - 0.052, yp - 0.052], color="#1e293b", linewidth=0.8)
            yp -= 0.085

    ax2.text(0.5, 0.04, "MSNGR PRO • Tüm aktif hisselerin tam listesi alt metin mesajındadır • Yatırım tavsiyesi değildir.",
             color="#94a3b8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    fig2.savefig(GUNSONU_GORSEL_2, dpi=190, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig2)
    telegram_foto_gonder(GUNSONU_GORSEL_2, f"🎯 <b>MSNGR TARAMA & PORTFÖY KARNESİ (2/2)</b> — {simdi_str}")
    if os.path.exists(GUNSONU_GORSEL_2):
        os.remove(GUNSONU_GORSEL_2)

    ozet_metin = [f"📑 <b>GÜN SONU TAM PORTFÖY & PİYASA DÖKÜMÜ ({simdi_str})</b>"]
    ozet_metin.append(f"• BIST 100: <b>{bist100_str}</b> | BIST 30: <b>{bist30_str}</b> | Yükselen/Düşen: <b>{yukselis_say} ▲ / {dusus_say} ▼</b>")
    if kapanan_list:
        ozet_metin.append("\n🔔 <b>Gün İçi Kapanan İşlemler:</b>")
        for k in kapanan_list:
            pa = PERIYOT_ETIKET.get(k.get("periyot", "1d"), "GÜNLÜK")
            ozet_metin.append(f"• <b>#{k['sembol']}</b> [{pa}] — {k['durum']} | Net: <b>%{k['kar_pct']:+.2f}</b>")
    if aktif_list:
        ozet_metin.append(f"\n📌 <b>Devam Eden Pozisyonlar ({len(aktif_list)} Adet - İlk 25):</b>")
        for a in aktif_list[:25]:
            pa = PERIYOT_ETIKET.get(a.get("periyot", "1d"), "GÜNLÜK")
            hedef_etiket = " 🚀(1.Hedef Üstü)" if a.get("hedef_gecildi") else ""
            ozet_metin.append(
                f"• <b>#{a['sembol']}</b> [{pa}] — {a.get('formasyon')} | Kâr: <b>%{a.get('kar_pct', 0):+.2f}</b> | Stop: <b>{a.get('stop')}</b>{hedef_etiket}"
            )
    telegram_mesaj_gonder("\n".join(ozet_metin))
    ozet["rapor_gonderildi"] = True
    json_kaydet(OZET_DOSYASI, ozet)

# ==================== TARAMA & ANA ÇALIŞMA AKIŞI ====================
def _tek_sembol_tara(sembol):
    df_1d = veri_cek(sembol, "1d", tail_limit=BAR_SAYISI)
    if df_1d is None or len(df_1d) < 50:
        return sembol, [], False

    fk_str, pddd_str, pddd_val, _ = temel_veri_al(sembol)
    if sembol not in ENDEKSLER and spek_veya_sig_mi(df_1d, pddd_val):
        return sembol, [], False

    ema20_1d = float(ema_hesapla(df_1d["Close"], 20).iloc[-1])
    gunluk_ema20_ustu = float(df_1d["Close"].iloc[-1]) >= ema20_1d

    df_1h_tam = veri_cek(sembol, "1h", tail_limit=240)
    df_1h = df_1h_tam.tail(BAR_SAYISI).copy() if df_1h_tam is not None else None
    df_4h = saatlikten_4s_uret(df_1h_tam)

    periyot_verileri = {"1d": df_1d, "1h": df_1h, "4h": df_4h}
    bulunanlar = []

    for periyot in PERIYOTLAR:
        df_p = periyot_verileri.get(periyot)
        if df_p is None or len(df_p) < 50:
            continue
        for fn, kat in [
            (dusen_trend_ve_ucgen_bul, "TREND"),
            (klasik_formasyon_bul, "KLASIK"),
            (fibonacci_formasyon_bul, "FIBO"),
        ]:
            sonuc = fn(df_p, periyot=periyot)
            if sonuc:
                sonuc["fk"] = fk_str
                sonuc["pddd"] = pddd_str
                bulunanlar.append((df_p, periyot, sonuc, kat))
    return sembol, bulunanlar, gunluk_ema20_ustu

def xu100_trend_durumu():
    df = veri_cek("XU100", "1d", tail_limit=40)
    if df is None or len(df) < 20:
        return True, "XU100 Veri Bekleniyor", "#94a3b8"
    son = float(df["Close"].iloc[-1])
    onc = float(df["Close"].iloc[-2])
    ema20 = float(ema_hesapla(df["Close"], 20).iloc[-1])
    gunluk_deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
    guclu = (son >= ema20) and (gunluk_deg > -1.5)
    return guclu, f"XU100: {son:,.0f} (%{gunluk_deg:+.2f})", "#22c55e" if guclu else "#ef4444"

def tara():
    simdi = tr_simdi()
    manuel_mi = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    saat_dk = (simdi.hour, simdi.minute)

    sabah_penceresi = (simdi.weekday() < 5) and ((8, 15) <= saat_dk <= (10, 0))
    seans_tarama_penceresi = (simdi.weekday() < 5) and ((10, 0) < saat_dk <= (17, 50))
    rapor_penceresi = (simdi.weekday() < 5) and ((18, 12) <= saat_dk <= (19, 30))

    print(f"[BASLANGIC] {simdi.strftime('%Y-%m-%d %H:%M:%S')} TSİ | Manuel={manuel_mi}", flush=True)
    if not TOKEN or not CHAT_ID:
        print("[HATA] TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID eksik.", flush=True)
        return

    if not manuel_mi and not (sabah_penceresi or seans_tarama_penceresi or rapor_penceresi):
        print("[BILGI] Tarama veya rapor penceresi dışında, işlem atlandı.", flush=True)
        return

    aktifler = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()

    # 1. SABAH 08:30 BÜLTENİ (2 Sayfa Görsel + Detaylı Metin)
    if not manuel_mi and sabah_penceresi:
        if not ozet.get("sabah_gonderildi"):
            semboller, tedbirli_sayisi = sembol_listesi_al()
            sabah_bulteni_olustur_ve_gonder(semboller, tedbirli_sayisi, aktifler, ozet)
        print("[BITIS] Sabah bülteni kontrolü tamamlandı.", flush=True)
        return

    # Açık pozisyonların güncel fiyat / hibrit hedef & iz süren stop kontrolü
    aktif_formasyonlari_kontrol_et(aktifler, ozet)

    # 2. GÜN SONU RAPORU MODU (18:12 - 19:30 Arası - Yeni sinyal aramaz, 2 Dosya Karne atar)
    if not manuel_mi and rapor_penceresi:
        json_kaydet(TAKIP_DOSYASI, aktifler)
        json_kaydet(OZET_DOSYASI, ozet)
        gun_sonu_raporu_gonder(aktifler, ozet)
        print("[BITIS] Gün sonu kapanış kontrolü ve 2 parçalı rapor tamamlandı.", flush=True)
        return

    # 3. SEANS İÇİ TARAMA (10:00 - 17:50 Arası - Son tarama 17:20 cron ile çalışır)
    semboller, _ = sembol_listesi_al()
    xu100_guclu, _, _ = xu100_trend_durumu()

    with ThreadPoolExecutor(max_workers=3) as executor:
        gelecekler = {executor.submit(_tek_sembol_tara, s): s for s in semboller}
        for future in as_completed(gelecekler):
            try:
                sembol, bulunanlar, gunluk_ema20_ustu = future.result()
                for df_p, periyot, sonuc, _ in bulunanlar:
                    if periyot in ("1h", "4h") and not (xu100_guclu and gunluk_ema20_ustu):
                        continue
                    anahtar = f"{sembol}_{periyot}_{sonuc['ad']}"
                    if anahtar in aktifler:
                        continue
                    son_fiyat = float(df_p["Close"].iloc[-1])
                    if sonuc["durum"] == "TEYITLI":
                        aktifler[anahtar] = {
                            "sembol": sembol,
                            "periyot": periyot,
                            "formasyon": sonuc["ad"],
                            "giris": round(son_fiyat, 2),
                            "son_fiyat": round(son_fiyat, 2),
                            "zirve": round(son_fiyat, 2),
                            "hedef": sonuc["hedef"],
                            "stop": sonuc["stop"],
                            "kar_pct": 0.0,
                            "hedef_gecildi": False,
                            "maliyete_cekildi": False,
                            "tarih": simdi.strftime("%Y-%m-%d %H:%M"),
                        }
                        ozet["yeni"].append({"sembol": sembol, "periyot": periyot, "formasyon": sonuc["ad"]})
                        grafik_ciz_ve_gonder(df_p, sembol, periyot, sonuc, sonuc.get("fk", "-"), sonuc.get("pddd", "-"))
                    elif sonuc["durum"] == "ON_UYARI":
                        uyari_key = f"UYARI_{anahtar}"
                        if uyari_key not in ozet["uyarilar"]:
                            ozet["uyarilar"].append(uyari_key)
                            grafik_ciz_ve_gonder(df_p, sembol, periyot, sonuc, sonuc.get("fk", "-"), sonuc.get("pddd", "-"))
            except Exception as e:
                print(f"[PARALEL-HATA] {e}", flush=True)

    json_kaydet(TAKIP_DOSYASI, aktifler)
    json_kaydet(OZET_DOSYASI, ozet)
    if manuel_mi:
        gun_sonu_raporu_gonder(aktifler, ozet)
    print("[BITIS] Tarama tamamlandı.", flush=True)

if __name__ == "__main__":
    tara()

