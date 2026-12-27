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
SABAH_GORSEL_1 = "sabah_bulteni_1.png"
SABAH_GORSEL_2 = "sabah_bulteni_2_kap.png"
GUNSONU_GORSEL_1 = "gunsonu_1_genel.png"
GUNSONU_GORSEL_2 = "gunsonu_2_tarama.png"
ARSIV_DOSYASI = "islem_arsivi.json"
PERYODIK_GORSEL_DOSYASI = "periyodik_performans.png"

ENDEKSLER = ["XU030", "XU100"]
SEKTOR_LISTESI = [
    ("XBANK", "Bankacılık"),
    ("XUSIN", "Sınai"),
    ("XUMAL", "Mali"),
    ("XUHIZ", "Hizmetler"),
    ("XHOLD", "Holding"),
    ("XULAS", "Ulaştırma"),
    ("XUTEK", "Teknoloji"),
    ("XGMYO", "GYO"),
    ("XELKT", "Elektrik"),
    ("XGIDA", "Gıda İçecek"),
]

MIN_RR_ORANI = 1.75
MIN_HACIM_ORANI = 1.3
KIRILIM_ALT_YAKINLIK_PCT = 0.006
KIRILIM_UST_TOLERANS_PCT = 0.012
PERIYOT_MAX_STOP = {"1h": 0.030, "4h": 0.040, "1d": 0.055}  # Periyoda göre esnek stop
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
        "basarili": [],
        "stop": [],
        "iptal": [],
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
                    if any(k in str(col).lower() for k in ("kod", "pay", "sembol")):
                        for val in df[col].dropna().tolist():
                            kod = str(val).strip().upper()
                            if _kod_gecerli_mi(kod):
                                tedbirliler.add(kod)
    except Exception as e:
        print(f"[WARN] Tedbir listesi çekilemedi: {e}", flush=True)
    print(f"[INFO] Taramadan hariç tutulan tedbirli hisse sayısı: {len(tedbirliler)}", flush=True)
    return tedbirliler

def sembol_listesi_al():
    kodlar = set()
    for fn_name in (
        "ana_pazar", "yildiz_pazar", "bist_ana_pazar",
        "bist_yildiz_pazar", "bist_tickers", "tickers", "symbols",
    ):
        fn = getattr(bp, fn_name, None)
        if callable(fn):
            try:
                _kodlari_topla(fn(), kodlar)
            except Exception as e:
                print(f"[WARN] bp.{fn_name}(): {e}", flush=True)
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
    print(f"[INFO] Taranacak sembol sayısı: {len(semboller)} (Tedbirli elenen: {len(tedbirli_set)})", flush=True)
    return semboller, len(tedbirli_set)

def df_normalize(df):
    if df is None or df.empty:
        return None
    d = df.copy()
    rename_map = {}
    for col in d.columns:
        low = str(col).lower()
        if low == "open":
            rename_map[col] = "Open"
        elif low == "high":
            rename_map[col] = "High"
        elif low == "low":
            rename_map[col] = "Low"
        elif low == "close":
            rename_map[col] = "Close"
        elif low == "volume":
            rename_map[col] = "Volume"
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
            time.sleep(0.16)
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
        info = getattr(bp.Ticker(sembol), "info", {}) or {}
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
        "GRAM ALTIN": ("-", 0.0),
        "ONS ALTIN": ("-", 0.0),
        "BRENT": ("-", 0.0),
        "S&P 500": ("-", 0.0),
        "NASDAQ": ("-", 0.0),
    }
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    # 1. Kaynak: Yahoo Finance Chart API
    sembol_map = [
        ("USD/TRY", "USDTRY=X"),
        ("EUR/TRY", "EURTRY=X"),
        ("ONS ALTIN", "GC=F"),
        ("BRENT", "BZ=F"),
        ("S&P 500", "%5EGSPC"),
        ("NASDAQ", "%5EIXIC"),
    ]
    for etiket, kod in sembol_map:
        try:
            url = f"https://yahoo.com{kod}?range=5d&interval=1d"
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.ok:
                data = resp.json()
                res = data["chart"]["result"][0]
                meta = res["meta"]
                closes = [c for c in res["indicators"]["quote"][0]["close"] if c is not None]
                son = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0))
                onc = float(closes[-2]) if len(closes) >= 2 else float(meta.get("previousClose") or son)
                if son > 0:
                    deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
                    sonuc[etiket] = (f"{son:,.2f}", round(deg, 2))
        except Exception:
            continue

    # 2. Kaynak (Yedek & Gram Altın): Truncgil Finans Canlı JSON API
    try:
        r_tr = requests.get("https://truncgil.com", headers=headers, timeout=10)
        if r_tr.ok:
            d_tr = r_tr.json()
            eslesme = [
                ("USD/TRY", ["USD", "ABD DOLARI"]),
                ("EUR/TRY", ["EUR", "EURO"]),
                ("GRAM ALTIN", ["gram-altin", "GRA", "GRAM ALTIN"]),
                ("ONS ALTIN", ["ons", "ONS", "ONS ALTIN"]),
            ]
            for hedef_etiket, anahtarlar in eslesme:
                if sonuc[hedef_etiket][0] != "-" and hedef_etiket != "GRAM ALTIN":
                    continue
                for k in anahtarlar:
                    if k in d_tr and isinstance(d_tr[k], dict):
                        raw_f = str(d_tr[k].get("Satış") or d_tr[k].get("Selling") or "").replace("$", "").replace("₺", "").strip()
                        raw_d = str(d_tr[k].get("Değişim") or d_tr[k].get("Change") or "0").replace("%", "").replace(",", ".").strip()
                        if "," in raw_f and "." in raw_f:
                            raw_f = raw_f.replace(".", "").replace(",", ".")
                        elif "," in raw_f:
                            raw_f = raw_f.replace(",", ".")
                        f_val = float(raw_f)
                        if f_val > 0:
                            sonuc[hedef_etiket] = (f"{f_val:,.2f}", round(float(raw_d or 0), 2))
                            break
    except Exception:
        pass

    # 3. Kaynak (Hesaplama): Gram Altın veya Ons hâlâ boşsa formülle hesapla
    try:
        if sonuc["GRAM ALTIN"][0] == "-" and sonuc["ONS ALTIN"][0] != "-" and sonuc["USD/TRY"][0] != "-":
            ons_v = float(sonuc["ONS ALTIN"][0].replace(",", ""))
            usd_v = float(sonuc["USD/TRY"][0].replace(",", ""))
            gram_hesap = (ons_v * usd_v) / 31.1034768
            sonuc["GRAM ALTIN"] = (f"{gram_hesap:,.2f}", sonuc["ONS ALTIN"][1])
        elif sonuc["ONS ALTIN"][0] == "-" and sonuc["GRAM ALTIN"][0] != "-" and sonuc["USD/TRY"][0] != "-":
            g_v = float(sonuc["GRAM ALTIN"][0].replace(",", ""))
            u_v = float(sonuc["USD/TRY"][0].replace(",", ""))
            sonuc["ONS ALTIN"] = (f"{(g_v * 31.1034768 / u_v):,.2f}", sonuc["GRAM ALTIN"][1])
    except Exception:
        pass

    return sonuc



def kap_bildirimleri_al():
    bildirimler = []
    try:
        fn = getattr(bp, "kap_news", None) or getattr(bp, "news", None)
        if callable(fn):
            haberler = fn() or []
            for h in haberler[:40]:
                baslik = str(h.get("title") or h.get("baslik") or "")
                kod = str(h.get("symbol") or h.get("ticker") or h.get("kod") or "").strip().upper()
                if not _kod_gecerli_mi(kod):
                    continue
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
                            if "usd" in birim:
                                carpan *= 51.6
                            elif "eur" in birim:
                                carpan *= 55.3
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
# ==================== TEKNİK İNDİKATÖRLER & FİLTRE ====================
def rsi_serisi_hesapla(close_series, periyot=14):
    delta = close_series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=periyot, min_periods=periyot).mean()
    avg_loss = loss.rolling(window=periyot, min_periods=periyot).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)

def rsi_hesapla(close_series, periyot=14):
    son = rsi_serisi_hesapla(close_series, periyot).iloc[-1]
    return round(float(son), 2) if pd.notna(son) else 0.0

def hacim_orani_hesapla(df, periyot=20):
    if "Volume" not in df.columns or len(df) < periyot + 1:
        return 0.0
    ort = df["Volume"].iloc[-(periyot + 1):-1].mean()
    son = df["Volume"].iloc[-1]
    return round(float(son / ort), 2) if (ort and ort > 0) else 0.0

def yon_ve_rr_gecerli_mi(fiyat, hedef, stop):
    if fiyat <= 0 or hedef <= 0 or stop <= 0:
        return False, None, None
    if hedef > fiyat > stop:
        yon = "YUKARI"
    elif hedef < fiyat < stop:
        yon = "ASAGI"
    else:
        return False, None, None
    risk = abs(fiyat - stop)
    odul = abs(hedef - fiyat)
    if risk <= 0:
        return False, None, None
    rr = round(odul / risk, 2)
    return rr >= MIN_RR_ORANI, yon, rr

def sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani, sembol=""):
    if sembol not in ENDEKSLER and MIN_HACIM_ORANI > 0:
        if hacim_orani < MIN_HACIM_ORANI:
            return False, ""
    if boyun <= 0 or df is None or len(df) < 2:
        return False, ""
    son_acilis = float(df["Open"].iloc[-1])
    son_kapanis = float(df["Close"].iloc[-1])
    if yon == "YUKARI":
        if son_kapanis <= son_acilis:
            return False, ""
        alt_sinir = boyun * (1.0 - KIRILIM_ALT_YAKINLIK_PCT)
        ust_sinir = boyun * (1.0 + KIRILIM_UST_TOLERANS_PCT)
        if not (alt_sinir <= fiyat <= ust_sinir):
            return False, ""
        durum_etiket = "KIRILIMA ÇOK YAKIN" if fiyat < boyun else "TAM KIRILIM ANINDA"
        return True, durum_etiket
    elif yon == "ASAGI":
        if son_kapanis >= son_acilis:
            return False, ""
        ust_sinir = boyun * (1.0 + KIRILIM_ALT_YAKINLIK_PCT)
        alt_sinir = boyun * (1.0 - KIRILIM_UST_TOLERANS_PCT)
        if not (alt_sinir <= fiyat <= ust_sinir):
            return False, ""
        durum_etiket = "KIRILIMA ÇOK YAKIN" if fiyat > boyun else "TAM KIRILIM ANINDA"
        return True, durum_etiket
    return False, ""

# ==================== ORİJİNAL 8 FORMASYON TESPİTİ ====================
def formasyon_bul(df, periyot="1d"):
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.030)
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in df.index]
    n = len(df)
    if n < 50:
        return None
    fiyat = float(close[-1])
    order = 5
    tepe_idx = argrelextrema(high, np.greater_equal, order=order)[0]
    dip_idx = argrelextrema(low, np.less_equal, order=order)[0]
    if len(tepe_idx) < 2 or len(dip_idx) < 2:
        return None

    # 1. İkili Dip
    if len(dip_idx) >= 2:
        d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
        v1, v2 = float(low[d1]), float(low[d2])
        ara_tepeler = [int(t) for t in tepe_idx if d1 < t < d2]
        if ara_tepeler and 8 <= (d2 - d1) <= 85:
            t_mid = max(ara_tepeler, key=lambda x: high[x])
            boyun = float(high[t_mid])
            fark_pct = abs(v1 - v2) / max(v1, v2)
            if fark_pct <= 0.045 and boyun * 0.992 <= fiyat <= boyun * 1.012:
                yukseklik = max(boyun - min(v1, v2), fiyat * 0.055)
                hedef = round(boyun + yukseklik, 2)
                stop = round(max(min(v1, v2) * 0.985, fiyat * (1.0 - max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[d1], v1), (idx_str[t_mid], boyun), (idx_str[d2], v2)],
                        [(idx_str[t_mid], boyun), (idx_str[-1], boyun)],
                    ]
                    return ("İkili Dip", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 2. İkili Tepe
    if len(tepe_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        v1, v2 = float(high[t1]), float(high[t2])
        ara_dipler = [int(d) for d in dip_idx if t1 < d < t2]
        if ara_dipler and 8 <= (t2 - t1) <= 85:
            d_mid = min(ara_dipler, key=lambda x: low[x])
            boyun = float(low[d_mid])
            fark_pct = abs(v1 - v2) / max(v1, v2)
            if fark_pct <= 0.045 and boyun * 0.988 <= fiyat <= boyun * 1.008:
                yukseklik = max(max(v1, v2) - boyun, fiyat * 0.055)
                hedef = round(boyun - yukseklik, 2)
                stop = round(min(max(v1, v2) * 1.015, fiyat * (1.0 + max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[t1], v1), (idx_str[d_mid], boyun), (idx_str[t2], v2)],
                        [(idx_str[d_mid], boyun), (idx_str[-1], boyun)],
                    ]
                    return ("İkili Tepe", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 3. TOBO
    if len(dip_idx) >= 3:
        s1, bas, s2 = int(dip_idx[-3]), int(dip_idx[-2]), int(dip_idx[-1])
        v_s1, v_bas, v_s2 = float(low[s1]), float(low[bas]), float(low[s2])
        t_sol = [int(t) for t in tepe_idx if s1 < t < bas]
        t_sag = [int(t) for t in tepe_idx if bas < t < s2]
        if t_sol and t_sag and (s2 - s1) <= 100:
            p1, p2 = max(t_sol, key=lambda x: high[x]), max(t_sag, key=lambda x: high[x])
            boyun = (float(high[p1]) + float(high[p2])) / 2.0
            if (
                v_bas < v_s1 * 0.96
                and v_bas < v_s2 * 0.96
                and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12
                and boyun * 0.992 <= fiyat <= boyun * 1.012
            ):
                yukseklik = max(boyun - v_bas, fiyat * 0.055)
                hedef = round(boyun + yukseklik, 2)
                stop = round(max(min(v_s1, v_s2) * 0.98, fiyat * (1.0 - max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)],
                        [(idx_str[p1], float(high[p1])), (idx_str[p2], float(high[p2]))],
                    ]
                    return ("TOBO", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 4. OBO
    if len(tepe_idx) >= 3:
        s1, bas, s2 = int(tepe_idx[-3]), int(tepe_idx[-2]), int(tepe_idx[-1])
        v_s1, v_bas, v_s2 = float(high[s1]), float(high[bas]), float(high[s2])
        d_sol = [int(d) for d in dip_idx if s1 < d < bas]
        d_sag = [int(d) for d in dip_idx if bas < d < s2]
        if d_sol and d_sag and (s2 - s1) <= 100:
            k1, k2 = min(d_sol, key=lambda x: low[x]), min(d_sag, key=lambda x: low[x])
            boyun = (float(low[k1]) + float(low[k2])) / 2.0
            if (
                v_bas > v_s1 * 1.04
                and v_bas > v_s2 * 1.04
                and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12
                and boyun * 0.988 <= fiyat <= boyun * 1.008
            ):
                yukseklik = max(v_bas - boyun, fiyat * 0.055)
                hedef = round(boyun - yukseklik, 2)
                stop = round(min(max(v_s1, v_s2) * 1.02, fiyat * (1.0 + max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)],
                        [(idx_str[k1], float(low[k1])), (idx_str[k2], float(low[k2]))],
                    ]
                    return ("OBO", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 5. Fincan Kulp (YUKARI)
    if n >= 70:
        pencere = min(n, 110)
        sub_h, sub_l = high[-pencere:], low[-pencere:]
        kulp_bar = min(18, max(5, pencere // 7))
        govde_h, govde_l = sub_h[:-kulp_bar], sub_l[:-kulp_bar]
        kulp_h, kulp_l = sub_h[-kulp_bar:], sub_l[-kulp_bar:]
        if len(govde_h) >= 40:
            sol_idx = int(np.argmax(govde_h[: len(govde_h) // 2]))
            sag_offset = len(govde_h) // 2
            sag_idx = int(np.argmax(govde_h[sag_offset:])) + sag_offset
            sol_dudak, sag_dudak = float(govde_h[sol_idx]), float(govde_h[sag_idx])
            boyun = (sol_dudak + sag_dudak) / 2.0
            dip_bas, dip_son = min(sol_idx, sag_idx), max(sol_idx, sag_idx)
            if dip_son - dip_bas >= 15:
                fincan_dip = float(np.min(govde_l[dip_bas : dip_son + 1]))
                kulp_dip, kulp_tepe = float(np.min(kulp_l)), float(np.max(kulp_h))
                dudak_fark = abs(sol_dudak - sag_dudak) / max(boyun, 1e-9)
                derinlik = (boyun - fincan_dip) / max(boyun, 1e-9)
                kulp_derinlik = (kulp_tepe - kulp_dip) / max(boyun, 1e-9)
                if (
                    dudak_fark <= 0.05
                    and 0.10 <= derinlik <= 0.45
                    and 0.02 <= kulp_derinlik <= min(derinlik * 0.55, 0.15)
                    and kulp_dip > fincan_dip * 1.03
                    and boyun * 0.994 <= fiyat <= boyun * 1.012
                ):
                    yukseklik = max(boyun - fincan_dip, fiyat * 0.055)
                    hedef = round(boyun + yukseklik, 2)
                    stop = round(max(kulp_dip * 0.98, fiyat * (1.0 - max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        abs_sol = n - pencere + sol_idx
                        abs_dip = n - pencere + dip_bas + int(np.argmin(govde_l[dip_bas : dip_son + 1]))
                        abs_sag = n - pencere + sag_idx
                        cizgiler = [
                            [(idx_str[abs_sol], sol_dudak), (idx_str[abs_dip], fincan_dip), (idx_str[abs_sag], sag_dudak)],
                            [(idx_str[abs_sol], boyun), (idx_str[-1], boyun)],
                        ]
                        return ("Fincan Kulp", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 6. Ters Fincan Kulp (ASAGI)
    if n >= 70:
        pencere = min(n, 110)
        sub_h, sub_l = high[-pencere:], low[-pencere:]
        kulp_bar = min(18, max(5, pencere // 7))
        govde_h, govde_l = sub_h[:-kulp_bar], sub_l[:-kulp_bar]
        kulp_h, kulp_l = sub_h[-kulp_bar:], sub_l[-kulp_bar:]
        if len(govde_l) >= 40:
            sol_idx = int(np.argmin(govde_l[: len(govde_l) // 2]))
            sag_offset = len(govde_l) // 2
            sag_idx = int(np.argmin(govde_l[sag_offset:])) + sag_offset
            sol_taban, sag_taban = float(govde_l[sol_idx]), float(govde_l[sag_idx])
            boyun = (sol_taban + sag_taban) / 2.0
            tepe_bas, tepe_son = min(sol_idx, sag_idx), max(sol_idx, sag_idx)
            if tepe_son - tepe_bas >= 15:
                fincan_tepe = float(np.max(govde_h[tepe_bas : tepe_son + 1]))
                kulp_tepe, kulp_dip = float(np.max(kulp_h)), float(np.min(kulp_l))
                taban_fark = abs(sol_taban - sag_taban) / max(boyun, 1e-9)
                yukseklik_pct = (fincan_tepe - boyun) / max(boyun, 1e-9)
                kulp_yukseklik_pct = (kulp_tepe - kulp_dip) / max(boyun, 1e-9)
                if (
                    taban_fark <= 0.05
                    and 0.10 <= yukseklik_pct <= 0.45
                    and 0.02 <= kulp_yukseklik_pct <= min(yukseklik_pct * 0.55, 0.15)
                    and kulp_tepe < fincan_tepe * 0.97
                    and boyun * 0.988 <= fiyat <= boyun * 1.006
                ):
                    yukseklik = max(fincan_tepe - boyun, fiyat * 0.055)
                    hedef = round(boyun - yukseklik, 2)
                    stop = round(min(kulp_tepe * 1.02, fiyat * (1.0 + max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        abs_sol = n - pencere + sol_idx
                        abs_tepe = n - pencere + tepe_bas + int(np.argmax(govde_h[tepe_bas : tepe_son + 1]))
                        abs_sag = n - pencere + sag_idx
                        cizgiler = [
                            [(idx_str[abs_sol], sol_taban), (idx_str[abs_tepe], fincan_tepe), (idx_str[abs_sag], sag_taban)],
                            [(idx_str[abs_sol], boyun), (idx_str[-1], boyun)],
                        ]
                        return ("Ters Fincan Kulp", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 7. Üçgen ve Kama Formasyonları
    if len(tepe_idx) >= 2 and len(dip_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
        if (t2 - t1) >= 6 and (d2 - d1) >= 6 and min(t1, d1) >= n - 95:
            ht1, ht2 = float(high[t1]), float(high[t2])
            ld1, ld2 = float(low[d1]), float(low[d2])
            ust_egim = (ht2 - ht1) / max(t2 - t1, 1)
            alt_egim = (ld2 - ld1) / max(d2 - d1, 1)
            ust_guncel = ht2 + ust_egim * ((n - 1) - t2)
            alt_guncel = ld2 + alt_egim * ((n - 1) - d2)
            genislik_bas = abs(max(ht1, ht2) - min(ld1, ld2))
            genislik_son = ust_guncel - alt_guncel
            if genislik_son > 0 and genislik_son < genislik_bas * 0.78:
                ust_yatay = abs(ht2 - ht1) / max(ht1, 1e-9) <= 0.018
                alt_yatay = abs(ld2 - ld1) / max(ld1, 1e-9) <= 0.018
                form_ad, boyun_seviye, yon_aday = None, None, None
                if ust_yatay and alt_egim > 0 and ust_guncel * 0.994 <= fiyat <= ust_guncel * 1.012:
                    form_ad, boyun_seviye, yon_aday = "Yükselen Üçgen", ust_guncel, "YUKARI"
                elif alt_yatay and ust_egim < 0 and alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                    form_ad, boyun_seviye, yon_aday = "Alçalan Üçgen", alt_guncel, "ASAGI"
                elif ust_egim < 0 and alt_egim > 0:
                    if ust_guncel * 0.994 <= fiyat <= ust_guncel * 1.012:
                        form_ad, boyun_seviye, yon_aday = "Simetrik Üçgen", ust_guncel, "YUKARI"
                    elif alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                        form_ad, boyun_seviye, yon_aday = "Simetrik Üçgen", alt_guncel, "ASAGI"
                elif ust_egim < 0 and alt_egim < 0 and abs(ust_egim) > abs(alt_egim) * 1.15:
                    if ust_guncel * 0.994 <= fiyat <= ust_guncel * 1.012:
                        form_ad, boyun_seviye, yon_aday = "Alçalan Kama", ust_guncel, "YUKARI"
                elif ust_egim > 0 and alt_egim > 0 and alt_egim > ust_egim * 1.15:
                    if alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                        form_ad, boyun_seviye, yon_aday = "Yükselen Kama", alt_guncel, "ASAGI"
                if form_ad and boyun_seviye:
                    yukseklik = max(genislik_bas * 0.85, fiyat * 0.055)
                    if yon_aday == "YUKARI":
                        hedef = round(boyun_seviye + yukseklik, 2)
                        stop = round(max(min(ld2, alt_guncel) * 0.985, fiyat * (1.0 - max_stop_pct)), 2)
                    else:
                        hedef = round(boyun_seviye - yukseklik, 2)
                        stop = round(min(max(ht2, ust_guncel) * 1.015, fiyat * (1.0 + max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        cizgiler = [
                            [(idx_str[t1], ht1), (idx_str[-1], round(ust_guncel, 2))],
                            [(idx_str[d1], ld1), (idx_str[-1], round(alt_guncel, 2))],
                        ]
                        return (form_ad, round(boyun_seviye, 2), hedef, stop, cizgiler, yon)

    # 8. Düşen Trend Kırılımı (YUKARI)
    if len(tepe_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        ht1, ht2 = float(high[t1]), float(high[t2])
        if 8 <= (t2 - t1) <= 95 and ht1 > ht2 * 1.03 and t2 < (n - 2):
            egim = (ht2 - ht1) / float(t2 - t1)
            ihlal_var = False
            for k in range(t1 + 1, t2):
                cizgi_k = ht1 + egim * (k - t1)
                if float(close[k]) > cizgi_k * 1.008:
                    ihlal_var = True
                    break
            if not ihlal_var:
                kirilim_seviye = ht1 + egim * ((n - 1) - t1)
                if kirilim_seviye > 0 and kirilim_seviye * 0.994 <= fiyat <= kirilim_seviye * 1.012:
                    ara_dipler = [float(low[d]) for d in dip_idx if t1 <= d < n]
                    son_dip = min(ara_dipler) if ara_dipler else float(np.min(low[t1:]))
                    hedef = round(max(ht1, kirilim_seviye + (ht1 - son_dip) * 0.65), 2)
                    stop = round(max(son_dip * 0.98, fiyat * (1.0 - max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        cizgiler = [
                            [(idx_str[t1], ht1), (idx_str[-1], round(kirilim_seviye, 2))],
                        ]
                        return ("Düşen Trend Kırılımı", round(kirilim_seviye, 2), hedef, stop, cizgiler, yon)
    return None

# ==================== ORİJİNAL FİBONACCİ SİNYAL TESPİTİ ====================
def fib_sinyal_bul(df, pencere=80, periyot="1d"):
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.030)
    if df is None or len(df) < pencere:
        return None
    sub = df.tail(pencere)
    high = sub["High"].to_numpy(dtype=float)
    low = sub["Low"].to_numpy(dtype=float)
    close = sub["Close"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in sub.index]
    i_hi = int(np.argmax(high))
    i_lo = int(np.argmin(low))
    fiyat = float(close[-1])

    # SENARYO A: Düşüş Bacağına Çekilen Fib -> Dip Bölgesi Dönüşü (YUKARI)
    if i_hi < i_lo:
        hi_val = float(high[i_hi])
        lo_val = float(low[i_lo])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        tetik_0214 = lo_val + fark * 0.214
        hedef_0618 = lo_val + fark * 0.618
        hedef_0786 = lo_val + fark * 0.786
        if float(np.min(low[-12:])) <= lo_val * 1.025 and tetik_0214 * 0.994 <= fiyat <= tetik_0214 * 1.012:
            hedef = round(hedef_0618 if hedef_0618 > fiyat * 1.055 else hedef_0786, 2)
            stop = round(max(lo_val * 0.975, fiyat * (1.0 - max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_hi], hi_val), (idx_str[i_lo], lo_val)],
                    [(idx_str[i_lo], tetik_0214), (idx_str[-1], tetik_0214)],
                ]
                return ("Fib Dip Bölgesi AL", round(tetik_0214, 2), hedef, stop, cizgiler, yon)

    # SENARYO B: Yükseliş Bacağına Çekilen Fib -> Golden Zone (0.50-0.618) Desteği veya Tepe Reddi
    if i_lo < i_hi:
        lo_val = float(low[i_lo])
        hi_val = float(high[i_hi])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        fib_0382 = hi_val - fark * 0.382
        fib_0500 = hi_val - fark * 0.500
        fib_0618 = hi_val - fark * 0.618
        fib_0786 = hi_val - fark * 0.786
        hedef_ext_1272 = hi_val + fark * 0.272
        if fib_0618 * 0.985 <= float(np.min(low[-6:])) <= fib_0500 * 1.015 and fib_0500 * 0.994 <= fiyat <= fib_0500 * 1.012:
            hedef = round(hi_val if hi_val > fiyat * 1.055 else hedef_ext_1272, 2)
            stop = round(max(fib_0618 * 0.975, fiyat * (1.0 - max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[i_hi], fib_0500), (idx_str[-1], fib_0500)],
                ]
                return ("Fib Golden Zone AL", round(fib_0500, 2), hedef, stop, cizgiler, yon)
        if float(np.max(high[-12:])) >= hi_val * 0.98 and fib_0382 * 0.988 <= fiyat <= fib_0382 * 1.006:
            hedef = round(fib_0786 if fib_0786 < fiyat * 0.945 else lo_val, 2)
            stop = round(min(hi_val * 1.02, fiyat * (1.0 + max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[i_hi], fib_0382), (idx_str[-1], fib_0382)],
                ]
                return ("Fib Tepe SAT", round(fib_0382, 2), hedef, stop, cizgiler, yon)
    return None

# ==================== ORİJİNAL KOYU TERMİNAL + MSNGR SİNYAL KARTI GRAFİK ====================
def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon, durum_etiket, rr, rsi, hacim_orani, skor=7, fk_str="-", pddd_str="-"):
    dosya = f"grafik_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
    stop_yuzde_bilgi = int(round(PERIYOT_MAX_STOP.get(periyot, 0.030) * 100))
    hacim_var = bool("Volume" in df.columns and float(df["Volume"].fillna(0).sum()) > 0.0)
    fiyat = float(df["Close"].iloc[-1])
    onceki = float(df["Close"].iloc[-2]) if len(df) >= 2 else fiyat
    degisim_pct = ((fiyat - onceki) / onceki * 100.0) if onceki > 0 else 0.0
    bg_ana = "#0b1120"
    bg_kart = "#111827"
    bg_kutu = "#1e293b"
    border_renk = "#334155"
    mc = mpf.make_marketcolors(
        up="#10b981", down="#f43f5e", edge="inherit", wick="inherit",
        volume={"up": "#10b981", "down": "#f43f5e"},
    )
    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        marketcolors=mc,
        facecolor=bg_ana,
        figcolor=bg_ana,
        gridcolor="#1e293b",
        gridstyle=":",
        rc={"axes.edgecolor": border_renk, "xtick.color": "#94a3b8", "ytick.color": "#94a3b8"},
    )
    ema20 = df["Close"].ewm(span=20, adjust=False).mean()
    ema50 = df["Close"].ewm(span=50, adjust=False).mean()
    rsi_ser = rsi_serisi_hesapla(df["Close"], 14)
    addplots = [
        mpf.make_addplot(ema20, panel=0, color="#38bdf8", width=1.3),
        mpf.make_addplot(ema50, panel=0, color="#f59e0b", width=1.3),
        mpf.make_addplot(rsi_ser, panel=2 if hacim_var else 1, color="#818cf8", width=1.2, ylabel="RSI"),
    ]
    hlines_dict = dict(
        hlines=[hedef, boyun, stop],
        colors=["#22c55e", "#f59e0b", "#ef4444"],
        linestyle=["--", "-.", "--"],
        linewidths=[1.4, 1.3, 1.4],
    )
    alines_kwargs = {}
    if cizgiler:
        valid_lines = []
        for c in cizgiler:
            if isinstance(c, list) and len(c) >= 2:
                pts = [(pd.Timestamp(p[0]), float(p[1])) for p in c]
                valid_lines.append(pts)
        if valid_lines:
            alines_kwargs["alines"] = dict(
                alines=valid_lines,
                colors=["#38bdf8"] * len(valid_lines),
                linewidths=[1.8] * len(valid_lines),
                alpha=0.95,
            )
    try:
        panel_oranlari = (5.5, 1.5, 1.4) if hacim_var else (6.0, 1.6)
        fig_mpf, axes = mpf.plot(
            df,
            type="candle",
            style=style,
            volume=hacim_var,
            addplot=addplots,
            hlines=hlines_dict,
            panel_ratios=panel_oranlari,
            xlim=(-1, len(df) + 5),
            figsize=(14.2, 7.4),
            returnfig=True,
            **alines_kwargs,
        )
        fig_mpf.patch.set_facecolor(bg_ana)
        for ax_sub in axes:
            pos = ax_sub.get_position()
            ax_sub.set_position([0.065, pos.y0, 0.625, pos.height])
            ax_sub.set_xlim(-1, len(df) + 7)
        ax_rsi = axes[-2] if hacim_var else axes[-1]
        ax_rsi.axhline(70, color="#ef4444", linestyle=":", linewidth=0.8, alpha=0.7)
        ax_rsi.axhline(30, color="#22c55e", linestyle=":", linewidth=0.8, alpha=0.7)
        ax_rsi.set_ylim(10, 90)
        ax_rsi.text(0.01, 0.82, f"RSI(14): {rsi}", transform=ax_rsi.transAxes, color="#ffffff", fontsize=8, fontweight="bold")
        fig_mpf.text(0.055, 0.945, f"{sembol}  |  {etiket}  |  {formasyon_ad} ({yon}) • {durum_etiket}", color="#ffffff", fontsize=10.5, fontweight="bold")
        fig_mpf.text(0.675, 0.945, "[1 SAAT / 4 SAAT / GÜNLÜK] MSNGR BOT", color="#ffffff", fontsize=9.2, fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor="#38bdf8"))
        fig_mpf.text(0.37, 0.52, "MSNGR", fontsize=95, fontweight="bold", color="#ffffff", alpha=0.055, ha="center", va="center", rotation=22)
        ax_card = fig_mpf.add_axes([0.72, 0.08, 0.255, 0.82])
        ax_card.set_facecolor(bg_kart)
        ax_card.set_xticks([])
        ax_card.set_yticks([])
        for spine in ax_card.spines.values():
            spine.set_edgecolor(border_renk)
            spine.set_linewidth(1.2)
        ax_card.text(0.06, 0.945, "((•)) MSNGR SİNYAL KARTI", color="#ffffff", fontsize=10.5, fontweight="bold", ha="left", va="center")
        skor_bg = "#15803d" if skor >= 8 else ("#b45309" if skor >= 6 else "#475569")
        ax_card.text(0.94, 0.945, f" ★ {skor}/10 ", color="#ffffff", fontsize=9.0, fontweight="bold", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.25", facecolor=skor_bg, edgecolor="none"))
        hero_box = patches.FancyBboxPatch((0.05, 0.81), 0.90, 0.095, boxstyle="round,pad=0.01", facecolor=bg_kutu, edgecolor=border_renk, linewidth=1.0)
        ax_card.add_patch(hero_box)
        ax_card.text(0.09, 0.858, f"{fiyat:.2f} TL", color="#ffffff", fontsize=16, fontweight="bold", ha="left", va="center")
        deg_bg = "#16a34a" if degisim_pct >= 0 else "#dc2626"
        deg_ok = "▲" if degisim_pct >= 0 else "▼"
        ax_card.text(0.91, 0.858, f" %{degisim_pct:+.2f} {deg_ok} ", color="#ffffff", fontsize=9.5, fontweight="bold", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.32", facecolor=deg_bg, edgecolor="none"))
        durum_bg = "#16a34a" if "TAM KIRILIM" in durum_etiket else "#d97706"
        ax_card.text(0.06, 0.755, "Durum:", color="#cbd5e1", fontsize=9.0, ha="left", va="center")
        ax_card.text(0.24, 0.755, f" ● {durum_etiket} ", color="#ffffff", fontsize=7.8, fontweight="bold", ha="left", va="center", bbox=dict(boxstyle="round,pad=0.28", facecolor=durum_bg, edgecolor="none"))
        ax_card.text(0.06, 0.70, "Formasyon:", color="#cbd5e1", fontsize=9.0, ha="left", va="center")
        ax_card.text(0.34, 0.70, f"{formasyon_ad} ({yon})", color="#38bdf8", fontsize=9.0, fontweight="bold", ha="left", va="center")
        bar_y = 0.585
        ax_card.plot([0.07, 0.93], [bar_y, bar_y], color="#334155", linewidth=5.0, solid_capstyle="round")
        aralik = abs(hedef - stop) if abs(hedef - stop) > 1e-6 else 1.0
        oran = np.clip(abs(fiyat - stop) / aralik, 0.05, 0.95)
        fiyat_x = 0.07 + oran * 0.86
        ax_card.plot([0.07, fiyat_x], [bar_y, bar_y], color="#22c55e", linewidth=5.0, solid_capstyle="round")
        ax_card.plot(fiyat_x, bar_y, marker="o", markersize=8, color="#ffffff", markeredgecolor="#22c55e", markeredgewidth=2)
        ax_card.text(fiyat_x, bar_y + 0.035, f"Giriş: {fiyat:.2f}", color="#ffffff", fontsize=8.8, fontweight="bold", ha="center")
        ax_card.text(0.07, bar_y - 0.04, f"Stop: {stop:.2f}", color="#ef4444", fontsize=8.5, fontweight="bold", ha="left")
        ax_card.text(0.93, bar_y - 0.04, f"Hedef: {hedef:.2f}", color="#22c55e", fontsize=8.5, fontweight="bold", ha="right")
        hedef_pct = ((hedef - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
        stop_pct = ((stop - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
        seviyeler = [
            ("Kırılım Eşiği:", f"{boyun:.2f} TL", "#ffffff", 0.475),
            ("1. Hedef (İz Süren):", f"{hedef:.2f} TL (%{hedef_pct:+.2f})", "#22c55e", 0.420),
            (f"Stop (Max %{stop_yuzde_bilgi}):", f"{stop:.2f} TL (%{stop_pct:+.2f})", "#ef4444", 0.365),
        ]
        for lbl, val, clr, yp in seviyeler:
            ax_card.text(0.06, yp, lbl, color="#cbd5e1", fontsize=9.0, ha="left", va="center")
            ax_card.text(0.94, yp, val, color=clr, fontsize=9.0, fontweight="bold", ha="right", va="center")
            ax_card.plot([0.06, 0.94], [yp - 0.025, yp - 0.025], color="#1e293b", linewidth=0.9)
        kutular = [
            ("Risk / Ödül (R/R):", f"{rr}", 0.06, 0.215),
            ("Hacim Oranı:", f"{hacim_orani}x", 0.52, 0.215),
            ("RSI (14):", f"{rsi}", 0.06, 0.105),
            ("F/K | PD/DD:", f"{fk_str} | {pddd_str}", 0.52, 0.105),
        ]
        for k_baslik, k_deger, kx, ky in kutular:
            box = patches.FancyBboxPatch((kx, ky), 0.42, 0.088, boxstyle="round,pad=0.008", facecolor=bg_kutu, edgecolor=border_renk, linewidth=0.9)
            ax_card.add_patch(box)
            ax_card.text(kx + 0.03, ky + 0.062, k_baslik, color="#cbd5e1", fontsize=8.0, ha="left", va="center")
            ax_card.text(kx + 0.03, ky + 0.025, k_deger, color="#ffffff", fontsize=10.8, fontweight="bold", ha="left", va="center")
        ax_card.text(0.06, 0.04, f"MSNGR • {tr_simdi().strftime('%d.%m.%Y %H:%M')}\nYatırım tavsiyesi değildir.", color="#ffffff", fontsize=7.8, ha="left", va="center")
        fig_mpf.savefig(dosya, dpi=150, bbox_inches="tight", facecolor=bg_ana)
        plt.close(fig_mpf)
        return dosya if os.path.exists(dosya) else None
    except Exception as e:
        print(f"[GRAFIK-HATA] {sembol} {periyot}: {e}", flush=True)
        return None
# ==================== SABAH 08:30 BÜLTENİ (2 SAYFA GÖRSEL + DETAYLI METİN) ====================
def sabah_bulteni_olustur_ve_gonder(semboller, tedbirli_sayisi, aktifler, ozet):
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    kuresel = kuresel_ve_kur_bilgisi_al()
    kap_listesi = kap_bildirimleri_al()

    endeks_kartlar = []
    xu100_destek, xu100_direnc, xu100_rsi, xu100_ema_durum = "-", "-", "-", "EMA20 Üstü"
    for kod, ad in [("XU100", "XU100"), ("XU030", "XU030"), ("XBANK", "XBANK"), ("XUSIN", "XUSIN"), ("XULAS", "XULAS")]:
        df_e = veri_cek(kod, "1d", tail_limit=60)
        if df_e is not None and len(df_e) >= 20:
            son_c = float(df_e["Close"].iloc[-1])
            onc_c = float(df_e["Close"].iloc[-2])
            deg = ((son_c - onc_c) / onc_c * 100.0) if onc_c > 0 else 0.0
            renk = "#15803d" if deg >= 0 else "#b91c1c"
            endeks_kartlar.append((ad, f"{son_c:,.2f} (%{deg:+.2f})", renk))
            if kod == "XU100":
                ema20_v = float(df_e["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
                ma50_v = float(df_e["Close"].rolling(50).mean().iloc[-1])
                rsi_v = rsi_hesapla(df_e["Close"], 14)
                d1 = float(df_e["Low"].tail(10).min())
                r1 = float(df_e["High"].tail(10).max())
                xu100_destek = f"{ema20_v:,.0f} / {d1:,.0f}"
                xu100_direnc = f"{r1:,.0f} / {ma50_v:,.0f} (MA50)"
                xu100_rsi = f"{rsi_v:.0f}"
                xu100_ema_durum = "EMA20 Üstü" if son_c >= ema20_v else "EMA20 Altı"

    adaylar = []
    yukselis_sayisi, dusus_sayisi = 0, 0
    kap_sembol_set = {k["sembol"] for k in kap_listesi}

    def _sabah_aday_tara(sembol):
        if sembol in ENDEKSLER:
            return [], 0
        df_1d = veri_cek(sembol, "1d", tail_limit=100)
        if df_1d is None or len(df_1d) < 30:
            return [], 0
        yon_flag = 1 if float(df_1d["Close"].iloc[-1]) >= float(df_1d["Close"].iloc[-2]) else -1
        if spek_veya_sig_mi(df_1d):
            return [], yon_flag
        bulunan = []
        fiyat = float(df_1d["Close"].iloc[-1])
        f_res = formasyon_bul(df_1d, periyot="1d")
        fib_res = fib_sinyal_bul(df_1d, periyot="1d")
        cift_onay = bool(f_res and fib_res)
        for res in (f_res, fib_res):
            if res and res[5] == "YUKARI":
                boyun = res[1]
                fark_p = (fiyat - boyun) / boyun * 100.0
                if -1.0 <= fark_p <= 0.8:
                    bulunan.append({
                        "sembol": sembol,
                        "periyot": "GÜNLÜK",
                        "ad": res[0],
                        "boyun": boyun,
                        "hedef": res[2],
                        "stop": res[3],
                        "fark_pct": round(fark_p, 2),
                        "cift_onay": cift_onay,
                    })
                    break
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

    adaylar.sort(key=lambda x: (not x["cift_onay"], abs(x["fark_pct"])))

    hedefe_yakin, stopa_yakin = [], []
    karda_sayisi = 0
    for _, v in aktifler.items():
        if v.get("durum") != "AKTIF" or v.get("yon") != "YUKARI":
            continue
        giris = float(v.get("giris_fiyat", 0))
        sf = float(v.get("son_fiyat", giris))
        hf = float(v.get("hedef", 0))
        st = float(v.get("stop", 0))
        if sf > giris > 0:
            karda_sayisi += 1
        pa = PERIYOT_KISA.get(v.get("periyot", "1d"), "GÜNLÜK")
        if sf > 0 and hf > sf and ((hf - sf) / sf * 100.0) <= 3.5:
            hedefe_yakin.append((v["sembol"], pa, f"Hedefe %{(hf - sf) / sf * 100:.1f} Kaldı"))
        if sf > 0 and st > 0 and ((sf - st) / sf * 100.0) <= 1.2:
            stopa_yakin.append((v["sembol"], pa, f"Stopa %{(sf - st) / sf * 100:.1f} Kaldı"))

    # --- SAYFA 1/2 ÇİZİMİ ---
    fig = plt.figure(figsize=(16, 9.2), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    fig.text(0.5, 0.48, "MSNGR", fontsize=120, fontweight="bold", color="#ffffff", alpha=0.04, ha="center", va="center", rotation=22)
    ax.text(0.03, 0.945, "MSNGR • SEANS ÖNCESİ PİYASA & İZLEME BÜLTENİ (1/2)", color="#ffffff", fontsize=18.5, fontweight="bold", ha="left", va="center")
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
    for r in adaylar[:7]:
        ikon = "⭐" if r["cift_onay"] else ("🔥" if r["sembol"] in kap_sembol_set else "○")
        renk = "#facc15" if r["cift_onay"] else ("#38bdf8" if r["sembol"] in kap_sembol_set else "#22c55e")
        sutun1_satirlar.append((f"{ikon} {r['sembol']} [{r['periyot']}]", f"{r['ad']} • %{r['fark_pct']:+.2f}", renk))
    if not sutun1_satirlar:
        sutun1_satirlar.append(("○ Yakın Aday Yok", "Seans içi kırılım bekleniyor", "#94a3b8"))

    sutun2_satirlar = []
    for s, pa, acik in hedefe_yakin[:3]:
        sutun2_satirlar.append((f"🎯 {s} [{pa}]", acik, "#22c55e"))
    for s, pa, acik in stopa_yakin[:3]:
        sutun2_satirlar.append((f"🛑 {s} [{pa}]", acik, "#ef4444"))
    aktif_toplam = sum(1 for v in aktifler.values() if v.get("durum") == "AKTIF" and v.get("yon") == "YUKARI")
    sutun2_satirlar.append(("📊 Toplam Takip:", f"{aktif_toplam} Aktif  |  {karda_sayisi} Kârda", "#38bdf8"))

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

    ax.text(0.5, 0.04, "MSNGR PRO • Sayfa 1/2: Piyasa & Teknik Görünüm • KAP Detayları 2. Görselde & Alt Mesajdadır • Yatırım tavsiyesi değildir.",
            color="#94a3b8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    fig.savefig(SABAH_GORSEL_1, dpi=190, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig)
    if os.path.exists(SABAH_GORSEL_1):
        telegram_foto_gonder(SABAH_GORSEL_1, f"🌅 *MSNGR SEANS ÖNCESİ BÜLTENİ (Sayfa 1/2)* — {simdi_str}")
        os.remove(SABAH_GORSEL_1)

    # --- SAYFA 2/2: KAP & YENİ İŞ İLİŞKİLERİ (YILLIK SATIŞA ORANLI) ---
    if kap_listesi:
        fig2 = plt.figure(figsize=(15.5, 8.2), facecolor="#0b1120")
        ax2 = fig2.add_axes([0, 0, 1, 1])
        ax2.set_facecolor("#0b1120")
        ax2.axis("off")
        ax2.text(0.03, 0.935, "MSNGR • ÖNEMLİ KAP BİLDİRİMLERİ & YENİ İŞ İLİŞKİLERİ (2/2)", color="#ffffff", fontsize=18, fontweight="bold", ha="left", va="center")
        ax2.text(0.97, 0.935, simdi_str, color="#facc15", fontsize=13, fontweight="bold", ha="right", va="center")

        yk = 0.83
        aday_set = {a["sembol"] for a in adaylar}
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
        if os.path.exists(SABAH_GORSEL_2):
            telegram_foto_gonder(SABAH_GORSEL_2, f"📰 *MSNGR KAP & YENİ İŞ İLİŞKİLERİ (Sayfa 2/2)* — {simdi_str}")
            os.remove(SABAH_GORSEL_2)

    detay_satirlar = [f"📋 *SEANS ÖNCESİ DETAYLI İZLEME LİSTESİ ({simdi_str})*"]
    if adaylar:
        detay_satirlar.append("\n🎯 *Kırılıma En Yakın Adaylar:*")
        for r in adaylar[:12]:
            yildiz = "⭐ " if r["cift_onay"] else "• "
            detay_satirlar.append(
                f"{yildiz}*{r['sembol']}* [{r['periyot']}] — {r['ad']} | Eşik: *{r['boyun']:.2f}* (%{r['fark_pct']:+.2f}) | Hedef: *{r['hedef']:.2f}* | Stop: *{r['stop']:.2f}*"
            )
    if kap_listesi:
        detay_satirlar.append("\n📰 *Öne Çıkan KAP Bildirimleri:*")
        for k in kap_listesi[:6]:
            oran_ek = f" (*{k['oran']}*)" if k["oran"] else ""
            detay_satirlar.append(f"• *{k['sembol']}* — {k['baslik']}{oran_ek}")

    telegram_mesaj_gonder("\n".join(detay_satirlar))
    ozet["sabah_gonderildi"] = True
    json_kaydet(OZET_DOSYASI, ozet)

# ==================== 2 DOSYALI GÜN SONU RAPORU & ARŞİV ====================
def arsiv_islem_ekle(kayit, sonuc_durum, kapanis_fiyat):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    giris = float(kayit.get("giris_fiyat", 0))
    kz_pct = ((kapanis_fiyat - giris) / giris * 100.0) if giris > 0 else 0.0
    arsiv.append({
        "sembol": kayit.get("sembol"),
        "periyot": kayit.get("periyot", "1d"),
        "periyot_kisa": PERIYOT_KISA.get(kayit.get("periyot", "1d"), "GÜNLÜK"),
        "formasyon": kayit.get("formasyon"),
        "giris_fiyat": round(giris, 2),
        "kapanis_fiyat": round(kapanis_fiyat, 2),
        "kz_pct": round(kz_pct, 2),
        "durum": sonuc_durum,
        "tarih": tr_simdi().strftime("%Y-%m-%d"),
    })
    json_kaydet(ARSIV_DOSYASI, arsiv[-500:])

def periyodik_performans_gorseli_olustur(gun_sayisi=7, baslik="HAFTALIK PERFORMANS KARNESİ"):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    sinir_tarih = (tr_simdi() - timedelta(days=gun_sayisi)).strftime("%Y-%m-%d")
    kayitlar = [x for x in arsiv if x.get("tarih", "") >= sinir_tarih]
    basarili = [x for x in kayitlar if x.get("kz_pct", 0) > 0]
    stop = [x for x in kayitlar if x.get("kz_pct", 0) <= 0]
    net_islem = len(kayitlar)
    basari_orani = (len(basarili) / net_islem * 100.0) if net_islem > 0 else 0.0
    ort_getiri = (sum(x.get("kz_pct", 0) for x in kayitlar) / len(kayitlar)) if kayitlar else 0.0
    sirali = sorted(kayitlar, key=lambda x: x.get("kz_pct", 0), reverse=True)
    satir_sayisi = max(len(sirali), 4)
    fig_h = max(6.0, 2.8 + satir_sayisi * 0.28)
    satir_adimi = 0.58 / max(satir_sayisi, 1)
    fig = plt.figure(figsize=(14.5, fig_h), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")
    simdi_str = tr_simdi().strftime("%d.%m.%Y %H:%M")
    fig.text(0.5, 0.48, "MSNGR", fontsize=110, fontweight="bold", color="#ffffff", alpha=0.045, ha="center", va="center", rotation=22)
    ax.text(0.03, 0.94, f"MSNGR • BIST {baslik}", color="#ffffff", fontsize=16, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.94, f"MSNGR PRO  |  {simdi_str}", color="#ffffff", fontsize=11, fontweight="bold", ha="right", va="center")
    kpi_bilgiler = [
        (f"Toplam Kapanan: {len(kayitlar)}", "#1e3a8a", 0.03),
        (f"Kârlı Kapanan: {len(basarili)}", "#15803d", 0.24),
        (f"Stop / Maliyet: {len(stop)}", "#b91c1c", 0.43),
        (f"Başarı Oranı: %{basari_orani:.1f}", "#0e7490", 0.60),
        (f"Ort. Getiri: %{ort_getiri:+.2f}", "#15803d" if ort_getiri >= 0 else "#b91c1c", 0.78),
    ]
    for metin, bg_renk, x_bas in kpi_bilgiler:
        ax.text(
            x_bas, 0.865, f"  {metin}  ", color="#ffffff", fontsize=10.2, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=bg_renk, edgecolor="#ffffff", linewidth=0.6)
        )
    rect = plt.Rectangle((0.03, 0.10), 0.94, 0.70, facecolor="#111827", edgecolor="#334155", linewidth=1.0, alpha=0.92)
    ax.add_patch(rect)
    ax.text(0.05, 0.765, "HİSSE & FORMASYON", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="left", va="center")
    ax.text(0.45, 0.765, "GİRİŞ -> KAPANIŞ", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.67, 0.765, "DURUM", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.82, 0.765, "TARİH", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.95, 0.765, "NET KÂR / ZARAR", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="right", va="center")
    ax.plot([0.04, 0.96], [0.74, 0.74], color="#334155", linewidth=1.0)
    y_satir = 0.710
    if not sirali:
        ax.text(0.05, y_satir, "Bu dönem içinde kapanan işlem kaydı bulunmuyor.", color="#cbd5e1", fontsize=10.0, ha="left", va="center")
    else:
        for item in sirali:
            kz = float(item.get("kz_pct", 0))
            durum = item.get("durum", "")
            renk = "#22c55e" if kz >= 0 else "#ef4444"
            ikon = "🎯" if kz > 0 else "🛑"
            sol_txt = f"{ikon} {item.get('sembol')} [{item.get('periyot_kisa', 'GÜNLÜK')}] • {item.get('formasyon')}"
            fiyat_txt = f"{item.get('giris_fiyat')} TL -> {item.get('kapanis_fiyat')} TL"
            ax.text(0.05, y_satir, sol_txt[:46], color="#ffffff", fontsize=9.5, fontweight="bold", ha="left", va="center")
            ax.text(0.45, y_satir, fiyat_txt, color="#cbd5e1", fontsize=9.5, ha="center", va="center")
            ax.text(0.67, y_satir, durum, color=renk, fontsize=9.5, fontweight="bold", ha="center", va="center")
            ax.text(0.82, y_satir, item.get("tarih", ""), color="#94a3b8", fontsize=9.2, ha="center", va="center")
            ax.text(0.95, y_satir, f"%{kz:+.2f}", color=renk, fontsize=9.8, fontweight="bold", ha="right", va="center")
            y_satir -= satir_adimi
    ax.text(0.5, 0.045, "MSNGR Otomatik Performans Arşivi • Kârdan Zarara Sıralı • Yatırım tavsiyesi değildir.", color="#ffffff", fontsize=9.5, ha="center", va="center")
    try:
        plt.savefig(PERYODIK_GORSEL_DOSYASI, dpi=160, bbox_inches="tight", facecolor="#0b1120")
        plt.close(fig)
        return PERYODIK_GORSEL_DOSYASI if os.path.exists(PERYODIK_GORSEL_DOSYASI) else None
    except Exception as e:
        plt.close(fig)
        print(f"[PERIYODIK-GORSEL-HATA] {e}", flush=True)
        return None

def gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet, rapor_etiket="GÜN SONU RAPORU"):
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")

    # --- 4 KATEGORİLİ STRATEJİ & PORTFÖY PERFORMANS KARNESİ ---
    kisa_map = {"1h": "1S", "4h": "4S", "1d": "G"}
    aktif_list = []
    kategori_harita = {}

    for _, v in aktifler.items():
        if v.get("durum") != "AKTIF" or v.get("yon") != "YUKARI":
            continue
        sem = v.get("sembol", "")
        per = v.get("periyot", "1d")
        kat = v.get("kategori", "FORMASYON")
        kategori_harita.setdefault((sem, per), set()).add(kat)

        giris = float(v.get("giris_fiyat", 0))
        son = float(v.get("son_fiyat", giris))
        kz = ((son - giris) / giris * 100.0) if giris > 0 else 0.0
        v_copy = dict(v)
        v_copy["kz_pct"] = round(kz, 2)
        aktif_list.append(v_copy)

    cift_onay_set = {k for k, v in kategori_harita.items() if "FORMASYON" in v and "FIBO" in v}
    for item in aktif_list:
        item["cift_onay"] = (item.get("sembol", ""), item.get("periyot", "1d")) in cift_onay_set

    aktif_list.sort(key=lambda x: x["kz_pct"], reverse=True)
    hedef_ustu_list = [x for x in aktif_list if x.get("hedef_gecildi")]
    kapanan_list = ozet.get("stop", []) + ozet.get("basarili", [])
    yeni_list = ozet.get("yeni", [])

    trend_ucgen_list = [x for x in aktif_list if any(k in x.get("formasyon", "") for k in ("Düşen Trend", "Üçgen", "Kama"))]
    klasik_list = [x for x in aktif_list if any(k in x.get("formasyon", "") for k in ("TOBO", "İkili Dip", "Fincan Kulp"))]
    fibo_list = [x for x in aktif_list if "Fib" in x.get("formasyon", "")]

    def _tek_satir_hazirla(kaynak_list):
        rows = []
        for item in kaynak_list:
            pa = kisa_map.get(item.get("periyot", "1d"), "G")
            kp = item["kz_pct"]
            cift_mi = bool(item.get("cift_onay"))
            hedef_mi = bool(item.get("hedef_gecildi"))
            yildiz = "♦ " if cift_mi else ("▲ " if hedef_mi else "")
            satir_renk = "#fbbf24" if cift_mi else ("#86efac" if hedef_mi else "#f8fafc")
            form_kisa = (
                item.get("formasyon", "")
                .replace("Düşen Trend Kırılımı", "Düşen Trend")
                .replace("Fib Dip Bölgesi AL", "Fib Dip AL")
                .replace("Fib Golden Zone AL", "Golden Zone")
            )
            sol = f"{yildiz}{item['sembol']} ({pa}) • {form_kisa}"
            rows.append((sol[:32], f"%{kp:+.2f}", "#16a34a" if kp >= 0 else "#dc2626", satir_renk))
        if not rows:
            rows.append(("Aktif Sinyal Yok", "-", "#64748b", "#94a3b8"))
        return rows

    s4_rows = []
    for item in hedef_ustu_list:
        pa = kisa_map.get(item.get("periyot", "1d"), "G")
        cift_mi = bool(item.get("cift_onay"))
        yildiz = "♦ " if cift_mi else "▲ "
        satir_renk = "#fbbf24" if cift_mi else "#86efac"
        s4_rows.append((f"{yildiz}{item['sembol']} ({pa}) • 1.Hedef"[:32], f"%{item['kz_pct']:+.2f}", "#16a34a", satir_renk))
    for item in kapanan_list:
        raw_p = str(item.get("periyot_kisa", "G"))
        pa = "1S" if "1" in raw_p else ("4S" if "4" in raw_p else "G")
        kp = float(item.get("kz_pct", 0))
        durum_ad = (
            item.get("durum_detay", "STOP")
            .replace("ZARAR-KES STOP", "Stop")
            .replace("KÂR KORUMA STOP", "Kâr Koruma")
            .replace("MALİYET STOP", "Maliyet")
        )
        rozet_k = "#16a34a" if kp >= 1.0 else ("#0284c7" if kp >= -0.3 else "#dc2626")
        s4_rows.append((f"• {item['sembol']} ({pa}) • {durum_ad}"[:32], f"%{kp:+.2f}", rozet_k, "#f8fafc"))
    if not s4_rows:
        s4_rows.append(("Bugün Kapanan İşlem Yok", "-", "#64748b", "#94a3b8"))

    sutun_konfig = [
        (f"1. DÜŞEN TREND & ÜÇGEN ({len(trend_ucgen_list)})", "#38bdf8", 0.02, _tek_satir_hazirla(trend_ucgen_list)),
        (f"2. TOBO, İKİLİ DİP & KULP ({len(klasik_list)})", "#c084fc", 0.264, _tek_satir_hazirla(klasik_list)),
        (f"3. FİBONACCİ BÖLGESİ ({len(fibo_list)})", "#4ade80", 0.508, _tek_satir_hazirla(fibo_list)),
        (f"4. KAPANAN & İZ SÜREN ({len(kapanan_list)})", "#fbbf24", 0.752, s4_rows),
    ]

    max_satir = max(len(x[3]) for x in sutun_konfig)
    fig_h = max(8.0, 3.3 + max_satir * 0.46)
    fig2 = plt.figure(figsize=(20.0, fig_h), facecolor="#060b19")
    ax2 = fig2.add_axes([0, 0, 1, 1])
    ax2.set_facecolor("#060b19")
    ax2.axis("off")

    ax2.add_patch(patches.Rectangle((0.0, 0.93), 1.0, 0.07, facecolor="#0f172a", edgecolor="none"))
    ax2.text(0.02, 0.965, f"MSNGR PRO  •  BIST STRATEJİ & PORTFÖY PERFORMANS KARNESİ ({rapor_etiket})", color="#ffffff", fontsize=20.0, fontweight="bold", ha="left", va="center")
    ax2.text(0.98, 0.965, simdi_str, color="#38bdf8", fontsize=15.0, fontweight="bold", ha="right", va="center")

    kpi_kartlar = [
        (f"Aktif Takip: {len(aktif_list)}", "#1d4ed8", 0.02),
        (f"Yeni Alım: {len(yeni_list)}", "#0284c7", 0.225),
        (f"♦ Çift Onaylı: {len(cift_onay_set)}", "#b45309", 0.415),
        (f"▲ 1.Hedef Üstü: {len(hedef_ustu_list)}", "#15803d", 0.615),
        (f"Kapanan: {len(kapanan_list)}", "#b91c1c", 0.825),
    ]
    for k_txt, k_bg, k_x in kpi_kartlar:
        ax2.text(k_x, 0.892, f"  {k_txt}  ", color="#ffffff", fontsize=13.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.45", facecolor=k_bg, edgecolor="#60a5fa", linewidth=1.1))

    ust_y = 0.845
    alt_y = 0.065
    baslik_yukseklik = 0.052
    satir_adimi = (ust_y - alt_y - baslik_yukseklik - 0.02) / max(max_satir, 1)

    for baslik_p, renk_p, x_p, rows_p in sutun_konfig:
        ax2.add_patch(patches.FancyBboxPatch((x_p, alt_y), 0.228, ust_y - alt_y, boxstyle="round,pad=0.005", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
        ax2.add_patch(plt.Rectangle((x_p, ust_y - baslik_yukseklik), 0.228, baslik_yukseklik, facecolor="#1e293b", edgecolor="none"))
        ax2.add_patch(plt.Rectangle((x_p, ust_y - baslik_yukseklik), 0.006, baslik_yukseklik, facecolor=renk_p, edgecolor="none"))
        ax2.text(x_p + 0.013, ust_y - baslik_yukseklik * 0.5, baslik_p, color="#ffffff", fontsize=13.5, fontweight="bold", ha="left", va="center")

        yp = ust_y - baslik_yukseklik - satir_adimi * 0.55
        for idx_r, (sol, yuzde_str, badge_bg, text_renk) in enumerate(rows_p):
            if idx_r % 2 == 0:
                ax2.add_patch(plt.Rectangle((x_p + 0.005, yp - satir_adimi * 0.46), 0.218, satir_adimi * 0.92, facecolor="#131c31", edgecolor="none"))
            ax2.text(x_p + 0.011, yp, sol, color=text_renk, fontsize=13.0, fontweight="bold", ha="left", va="center")
            if yuzde_str != "-":
                ax2.text(x_p + 0.218, yp, f" {yuzde_str} ", color="#ffffff", fontsize=12.5, fontweight="bold", ha="right", va="center",
                         bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"))
            yp -= satir_adimi

    ax2.text(0.5, 0.028, "♦ Çift Onay (Formasyon+Fib)  •  ▲ 1.Hedef Üstü (İz Süren)  •  1S / 4S / G  •  Yatırım tavsiyesi değildir.",
             color="#cbd5e1", fontsize=12.5, fontweight="bold", ha="center", va="center")
    fig2.savefig(GUNSONU_GORSEL_2, dpi=200, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig2)
    if os.path.exists(GUNSONU_GORSEL_2):
        tg_doc_url = "https://" + "api.telegram.org/bot" + str(TOKEN) + "/sendDocument"
        with open(GUNSONU_GORSEL_2, "rb") as doc_f:
            requests.post(
                tg_doc_url,
                data={
                    "chat_id": CHAT_ID,
                    "message_thread_id": 3,
                    "caption": f"🎯 MSNGR BIST STRATEJİ & PORTFÖY KARNESİ ({rapor_etiket}) — {simdi_str}",
                },
                files={"document": doc_f},
                timeout=35,
            )
        os.remove(GUNSONU_GORSEL_2)



    # BIST'teki tüm hisseleri (sınır olmadan) piyasa genişliği için tara
    semboller, _ = sembol_listesi_al()
    imtiyazli_haric = {"ISATR", "ISBTR", "ISKUR", "KENT", "QNBFB", "TBORG"}
    gunluk_degisimler = []
    yukselis_say, dusus_say, yatay_say = 0, 0, 0

    def _gunluk_deg_cek(s):
        if s in ENDEKSLER or s in imtiyazli_haric:
            return None
        try:
            raw_d = bp.Ticker(s).history(period="10d", interval="1d")
            if raw_d is not None and not raw_d.empty and len(raw_d) >= 2:
                close_col = "Close" if "Close" in raw_d.columns else "close"
                son = float(raw_d[close_col].iloc[-1])
                onc = float(raw_d[close_col].iloc[-2])
                if onc > 0 and son < 50000:
                    return (s, round(son, 2), round((son - onc) / onc * 100.0, 2))
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=6) as ex:
        for fut in as_completed({ex.submit(_gunluk_deg_cek, s): s for s in semboller}):
            res = fut.result()
            if res:
                gunluk_degisimler.append(res)
                if res[2] > 0:
                    yukselis_say += 1
                elif res[2] < 0:
                    dusus_say += 1
                else:
                    yatay_say += 1

    gunluk_degisimler.sort(key=lambda x: x[2], reverse=True)
    en_cok_yukselen = gunluk_degisimler[:5]
    en_cok_dusen = sorted(gunluk_degisimler, key=lambda x: x[2])[:5]

    # --- DOSYA 1: BÜYÜK PUNTOLU BIST GENEL PİYASA ÖZETİ ---
    fig1 = plt.figure(figsize=(17.5, 10.2), facecolor="#060b19")
    ax1 = fig1.add_axes([0, 0, 1, 1])
    ax1.set_facecolor("#060b19")
    ax1.axis("off")

    ax1.add_patch(patches.Rectangle((0.0, 0.915), 1.0, 0.085, facecolor="#0f172a", edgecolor="none"))
    ax1.text(0.025, 0.957, f"MSNGR PRO  •  BIST GENEL PİYASA ÖZETİ ({rapor_etiket} 1/2)", color="#ffffff", fontsize=20, fontweight="bold", ha="left", va="center")
    ax1.text(0.975, 0.957, simdi_str, color="#38bdf8", fontsize=15, fontweight="bold", ha="right", va="center")

    b100_bg = "#15803d" if bist100_deg >= 0 else "#b91c1c"
    b100_ec = "#4ade80" if bist100_deg >= 0 else "#f87171"
    ax1.add_patch(patches.FancyBboxPatch((0.025, 0.825), 0.285, 0.072, boxstyle="round,pad=0.005", facecolor=b100_bg, edgecolor=b100_ec, linewidth=1.3))
    ax1.text(0.036, 0.861, f"BIST 100: {bist100_str}", color="#ffffff", fontsize=13.5, fontweight="bold", ha="left", va="center")

    b30_bg = "#15803d" if bist30_deg >= 0 else "#b91c1c"
    b30_ec = "#4ade80" if bist30_deg >= 0 else "#f87171"
    ax1.add_patch(patches.FancyBboxPatch((0.322, 0.825), 0.285, 0.072, boxstyle="round,pad=0.005", facecolor=b30_bg, edgecolor=b30_ec, linewidth=1.3))
    ax1.text(0.333, 0.861, f"BIST 30: {bist30_str}", color="#ffffff", fontsize=13.5, fontweight="bold", ha="left", va="center")

    ax1.add_patch(patches.FancyBboxPatch((0.619, 0.825), 0.356, 0.072, boxstyle="round,pad=0.005", facecolor="#1e293b", edgecolor="#60a5fa", linewidth=1.3))
    ax1.text(0.630, 0.861, f"BIST HİSSE PERFORMANS: {yukselis_say}▲ / {dusus_say}▼ / {yatay_say}▬", color="#ffffff", fontsize=11.8, fontweight="bold", ha="left", va="center")

    gram_v, gram_d = kuresel.get("GRAM ALTIN", ("-", 0.0))
    kur_txt = (
        f"USD/TRY: {kuresel['USD/TRY'][0]} TL (%{kuresel['USD/TRY'][1]:+.2f})   |   "
        f"EUR/TRY: {kuresel['EUR/TRY'][0]} TL (%{kuresel['EUR/TRY'][1]:+.2f})   |   "
        f"GRAM ALTIN: {gram_v} TL (%{gram_d:+.2f})   |   "
        f"ONS: {kuresel['ONS ALTIN'][0]} $"
    )
    ax1.add_patch(patches.FancyBboxPatch((0.025, 0.752), 0.95, 0.052, boxstyle="round,pad=0.005", facecolor="#1e293b", edgecolor="#475569", linewidth=1.1))
    ax1.text(0.04, 0.778, kur_txt, color="#f8fafc", fontsize=12.8, fontweight="bold", ha="left", va="center")

    for baslik_yd, liste_yd, renk_yd, rozet_yd, x_yd in [
        ("BIST EN ÇOK YÜKSELENLER (İLK 5)", en_cok_yukselen, "#4ade80", "#16a34a", 0.025),
        ("BIST EN ÇOK DÜŞENLER (İLK 5)", en_cok_dusen, "#f87171", "#dc2626", 0.51),
    ]:
        ax1.add_patch(patches.FancyBboxPatch((x_yd, 0.405), 0.465, 0.325, boxstyle="round,pad=0.006", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
        ax1.add_patch(plt.Rectangle((x_yd, 0.675), 0.465, 0.055, facecolor="#1e293b", edgecolor="none"))
        ax1.add_patch(plt.Rectangle((x_yd, 0.675), 0.007, 0.055, facecolor=renk_yd, edgecolor="none"))
        ax1.text(x_yd + 0.018, 0.702, baslik_yd, color="#ffffff", fontsize=14.0, fontweight="bold", ha="left", va="center")
        y_row = 0.640
        for idx_y, (kod_h, fyt_h, deg_h) in enumerate(liste_yd):
            if idx_y % 2 == 0:
                ax1.add_patch(plt.Rectangle((x_yd + 0.008, y_row - 0.023), 0.449, 0.046, facecolor="#131c31", edgecolor="none"))
            ax1.text(x_yd + 0.018, y_row, kod_h, color="#ffffff", fontsize=13.5, fontweight="bold", ha="left", va="center")
            ax1.text(x_yd + 0.25, y_row, f"{fyt_h:.2f} TL", color="#e2e8f0", fontsize=13.0, fontweight="bold", ha="center", va="center")
            ax1.text(x_yd + 0.448, y_row, f" %{deg_h:+.2f} ", color="#ffffff", fontsize=13.0, fontweight="bold", ha="right", va="center",
                     bbox=dict(boxstyle="round,pad=0.22", facecolor=rozet_yd, edgecolor="none"))
            y_row -= 0.052

    ax1.add_patch(patches.FancyBboxPatch((0.025, 0.065), 0.95, 0.320, boxstyle="round,pad=0.006", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
    ax1.add_patch(plt.Rectangle((0.025, 0.330), 0.95, 0.055, facecolor="#1e293b", edgecolor="none"))
    ax1.text(0.042, 0.357, "SEKTÖR ENDEKSLERİ GÜNLÜK PERFORMANSI", color="#38bdf8", fontsize=14.0, fontweight="bold", ha="left", va="center")
    max_abs = max([abs(x[1]) for x in sektor_sonuclari] + [1.0])
    for idx_s, (s_ad, s_deg) in enumerate(sektor_sonuclari[:10]):
        col_i = idx_s // 5
        row_i = idx_s % 5
        bx = 0.042 + col_i * 0.470
        by = 0.295 - row_i * 0.048
        bar_renk = "#16a34a" if s_deg >= 0 else "#dc2626"
        txt_renk = "#4ade80" if s_deg >= 0 else "#f87171"
        ax1.text(bx, by, s_ad, color="#f8fafc", fontsize=12.0, fontweight="bold", ha="left", va="center")
        bar_w = (abs(s_deg) / max_abs) * 0.11
        ax1.add_patch(plt.Rectangle((bx + 0.235, by - 0.011), max(bar_w, 0.006), 0.022, facecolor=bar_renk, edgecolor="none"))
        ax1.text(bx + 0.435, by, f"%{s_deg:+.2f}", color=txt_renk, fontsize=12.2, fontweight="bold", ha="right", va="center")


    ax1.text(0.5, 0.028, "MSNGR PRO  •  Borsa İstanbul Genel Piyasa Karnesi  •  Yatırım tavsiyesi değildir.", color="#cbd5e1", fontsize=12.0, fontweight="bold", ha="center", va="center")
    fig1.savefig(GUNSONU_GORSEL_1, dpi=200, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig1)
    if os.path.exists(GUNSONU_GORSEL_1):
        telegram_foto_gonder(GUNSONU_GORSEL_1, f"📊 *BIST GENEL PİYASA ÖZETİ ({rapor_etiket} 1/2)* — {simdi_str}")
        os.remove(GUNSONU_GORSEL_1)

    # --- DOSYA 2: PC'DE TAM NETLİKTE + ALTIN VURGULU 4 KATEGORİLİ STRATEJİ KARNESİ ---
    kisa_map = {"1h": "1S", "4h": "4S", "1d": "G"}
    aktif_list = []
    kategori_harita = {}

    for _, v in aktifler.items():
        if v.get("durum") != "AKTIF" or v.get("yon") != "YUKARI":
            continue
        sem = v.get("sembol", "")
        per = v.get("periyot", "1d")
        kat = v.get("kategori", "FORMASYON")
        kategori_harita.setdefault((sem, per), set()).add(kat)

        giris = float(v.get("giris_fiyat", 0))
        son = float(v.get("son_fiyat", giris))
        kz = ((son - giris) / giris * 100.0) if giris > 0 else 0.0
        v_copy = dict(v)
        v_copy["kz_pct"] = round(kz, 2)
        aktif_list.append(v_copy)

    cift_onay_set = {k for k, v in kategori_harita.items() if "FORMASYON" in v and "FIBO" in v}
    for item in aktif_list:
        item["cift_onay"] = (item.get("sembol", ""), item.get("periyot", "1d")) in cift_onay_set

    aktif_list.sort(key=lambda x: x["kz_pct"], reverse=True)
    hedef_ustu_list = [x for x in aktif_list if x.get("hedef_gecildi")]
    kapanan_list = ozet.get("stop", []) + ozet.get("basarili", [])
    yeni_list = ozet.get("yeni", [])

    trend_ucgen_list = [x for x in aktif_list if any(k in x.get("formasyon", "") for k in ("Düşen Trend", "Üçgen", "Kama"))]
    klasik_list = [x for x in aktif_list if any(k in x.get("formasyon", "") for k in ("TOBO", "İkili Dip", "Fincan Kulp"))]
    fibo_list = [x for x in aktif_list if "Fib" in x.get("formasyon", "")]

    def _tek_satir_hazirla(kaynak_list):
        rows = []
        for item in kaynak_list:
            pa = kisa_map.get(item.get("periyot", "1d"), "G")
            kp = item["kz_pct"]
            cift_mi = bool(item.get("cift_onay"))
            hedef_mi = bool(item.get("hedef_gecildi"))
            yildiz = "♦ " if cift_mi else ("▲ " if hedef_mi else "")
            satir_renk = "#fbbf24" if cift_mi else ("#86efac" if hedef_mi else "#f8fafc")
            form_kisa = (
                item.get("formasyon", "")
                .replace("Düşen Trend Kırılımı", "Düşen Trend")
                .replace("Fib Dip Bölgesi AL", "Fib Dip AL")
                .replace("Fib Golden Zone AL", "Golden Zone")
            )
            sol = f"{yildiz}{item['sembol']} ({pa}) • {form_kisa}"
            rows.append((sol[:32], f"%{kp:+.2f}", "#16a34a" if kp >= 0 else "#dc2626", satir_renk))
        if not rows:
            rows.append(("Aktif Sinyal Yok", "-", "#64748b", "#94a3b8"))
        return rows

    s4_rows = []
    for item in hedef_ustu_list:
        pa = kisa_map.get(item.get("periyot", "1d"), "G")
        cift_mi = bool(item.get("cift_onay"))
        yildiz = "♦ " if cift_mi else "▲ "
        satir_renk = "#fbbf24" if cift_mi else "#86efac"
        s4_rows.append((f"{yildiz}{item['sembol']} ({pa}) • 1.Hedef"[:32], f"%{item['kz_pct']:+.2f}", "#16a34a", satir_renk))
    for item in kapanan_list:
        raw_p = str(item.get("periyot_kisa", "G"))
        pa = "1S" if "1" in raw_p else ("4S" if "4" in raw_p else "G")
        kp = float(item.get("kz_pct", 0))
        durum_ad = (
            item.get("durum_detay", "STOP")
            .replace("ZARAR-KES STOP", "Stop")
            .replace("KÂR KORUMA STOP", "Kâr Koruma")
            .replace("MALİYET STOP", "Maliyet")
        )
        rozet_k = "#16a34a" if kp >= 1.0 else ("#0284c7" if kp >= -0.3 else "#dc2626")
        s4_rows.append((f"• {item['sembol']} ({pa}) • {durum_ad}"[:32], f"%{kp:+.2f}", rozet_k, "#f8fafc"))
    if not s4_rows:
        s4_rows.append(("Bugün Kapanan İşlem Yok", "-", "#64748b", "#94a3b8"))

    sutun_konfig = [
        (f"1. DÜŞEN TREND & ÜÇGEN ({len(trend_ucgen_list)})", "#38bdf8", 0.02, _tek_satir_hazirla(trend_ucgen_list)),
        (f"2. TOBO, İKİLİ DİP & KULP ({len(klasik_list)})", "#c084fc", 0.264, _tek_satir_hazirla(klasik_list)),
        (f"3. FİBONACCİ BÖLGESİ ({len(fibo_list)})", "#4ade80", 0.508, _tek_satir_hazirla(fibo_list)),
        (f"4. KAPANAN & İZ SÜREN ({len(kapanan_list)})", "#fbbf24", 0.752, s4_rows),
    ]

    max_satir = max(len(x[3]) for x in sutun_konfig)
    fig_h = max(8.0, 3.3 + max_satir * 0.46)
    fig2 = plt.figure(figsize=(20.0, fig_h), facecolor="#060b19")
    ax2 = fig2.add_axes([0, 0, 1, 1])
    ax2.set_facecolor("#060b19")
    ax2.axis("off")

    ax2.add_patch(patches.Rectangle((0.0, 0.93), 1.0, 0.07, facecolor="#0f172a", edgecolor="none"))
    ax2.text(0.02, 0.965, f"MSNGR PRO  •  STRATEJİ & PORTFÖY PERFORMANS KARNESİ ({rapor_etiket} 2/2)", color="#ffffff", fontsize=20.0, fontweight="bold", ha="left", va="center")
    ax2.text(0.98, 0.965, simdi_str, color="#38bdf8", fontsize=15.0, fontweight="bold", ha="right", va="center")

    kpi_kartlar = [
        (f"Aktif Takip: {len(aktif_list)}", "#1d4ed8", 0.02),
        (f"Yeni Alım: {len(yeni_list)}", "#0284c7", 0.225),
        (f"♦ Çift Onaylı: {len(cift_onay_set)}", "#b45309", 0.415),
        (f"▲ 1.Hedef Üstü: {len(hedef_ustu_list)}", "#15803d", 0.615),
        (f"Kapanan: {len(kapanan_list)}", "#b91c1c", 0.825),
    ]
    for k_txt, k_bg, k_x in kpi_kartlar:
        ax2.text(k_x, 0.892, f"  {k_txt}  ", color="#ffffff", fontsize=13.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.45", facecolor=k_bg, edgecolor="#60a5fa", linewidth=1.1))

    ust_y = 0.845
    alt_y = 0.065
    baslik_yukseklik = 0.052
    satir_adimi = (ust_y - alt_y - baslik_yukseklik - 0.02) / max(max_satir, 1)

    for baslik_p, renk_p, x_p, rows_p in sutun_konfig:
        ax2.add_patch(patches.FancyBboxPatch((x_p, alt_y), 0.228, ust_y - alt_y, boxstyle="round,pad=0.005", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
        ax2.add_patch(plt.Rectangle((x_p, ust_y - baslik_yukseklik), 0.228, baslik_yukseklik, facecolor="#1e293b", edgecolor="none"))
        ax2.add_patch(plt.Rectangle((x_p, ust_y - baslik_yukseklik), 0.006, baslik_yukseklik, facecolor=renk_p, edgecolor="none"))
        ax2.text(x_p + 0.013, ust_y - baslik_yukseklik * 0.5, baslik_p, color="#ffffff", fontsize=13.5, fontweight="bold", ha="left", va="center")

        yp = ust_y - baslik_yukseklik - satir_adimi * 0.55
        for idx_r, (sol, yuzde_str, badge_bg, text_renk) in enumerate(rows_p):
            if idx_r % 2 == 0:
                ax2.add_patch(plt.Rectangle((x_p + 0.005, yp - satir_adimi * 0.46), 0.218, satir_adimi * 0.92, facecolor="#131c31", edgecolor="none"))
            ax2.text(x_p + 0.011, yp, sol, color=text_renk, fontsize=13.0, fontweight="bold", ha="left", va="center")
            if yuzde_str != "-":
                ax2.text(x_p + 0.218, yp, f" {yuzde_str} ", color="#ffffff", fontsize=12.5, fontweight="bold", ha="right", va="center",
                         bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"))
            yp -= satir_adimi

    ax2.text(0.5, 0.028, "♦ Çift Onay (Formasyon+Fib)  •  ▲ 1.Hedef Üstü (İz Süren)  •  1S / 4S / G  •  Yatırım tavsiyesi değildir.",
             color="#cbd5e1", fontsize=12.5, fontweight="bold", ha="center", va="center")
    fig2.savefig(GUNSONU_GORSEL_2, dpi=200, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig2)
    if os.path.exists(GUNSONU_GORSEL_2):
        tg_doc_url = "https://" + "api.telegram.org/bot" + str(TOKEN) + "/sendDocument"
        with open(GUNSONU_GORSEL_2, "rb") as doc_f:
            requests.post(
                tg_doc_url,
                data={
                    "chat_id": CHAT_ID,
                    "message_thread_id": 3,
                    "caption": f"🎯 MSNGR STRATEJİ & PORTFÖY KARNESİ ({rapor_etiket} 2/2) — {simdi_str}",
                },

                files={"document": doc_f},
                timeout=35,
            )
        os.remove(GUNSONU_GORSEL_2)




# ==================== TELEGRAM & HİBRİT İZ SÜREN STOP TAKİBİ ====================
def _tg_istek_retry(url, data=None, files=None, deneme=3):
    if isinstance(data, dict):
        data = dict(data)
        data.setdefault("message_thread_id", 3)
    for i in range(1, deneme + 1):

        try:
            if files:
                with open(files["photo"], "rb") as foto:
                    yanit = requests.post(url, data=data, files={"photo": foto}, timeout=35)
            else:
                yanit = requests.post(url, data=data, timeout=30)
            if yanit.status_code == 200 and yanit.json().get("ok"):
                return yanit.json()["result"]["message_id"]
            if yanit.status_code == 429:
                bekle = int(yanit.json().get("parameters", {}).get("retry_after", 3)) + 1
                time.sleep(min(bekle, 15))
                continue
            print(f"[TG-YANIT-HATA] deneme={i} {yanit.text}", flush=True)
        except Exception as e:
            print(f"[TG-BAGLANTI-HATA] deneme={i}: {e}", flush=True)
        time.sleep(1.5 * i)
    return None

def telegram_foto_gonder(resim_yolu, mesaj):
    if not TOKEN or not CHAT_ID or not resim_yolu or not os.path.exists(resim_yolu):
        return None
    url = "https://" + "api.telegram.org/bot" + TOKEN + "/sendPhoto"
    data = {"chat_id": CHAT_ID, "caption": mesaj[:1024], "parse_mode": "Markdown"}
    return _tg_istek_retry(url, data=data, files={"photo": resim_yolu})

def telegram_mesaj_gonder(mesaj, reply_to_message_id=None):
    if not TOKEN or not CHAT_ID or not mesaj:
        return None
    url = "https://" + "api.telegram.org/bot" + TOKEN + "/sendMessage"
    son_id = None
    parcalar = [mesaj[i:i + 4000] for i in range(0, len(mesaj), 4000)]
    for p in parcalar:
        payload = {"chat_id": CHAT_ID, "text": p, "parse_mode": "Markdown"}
        if reply_to_message_id:
            payload["reply_to_message_id"] = int(reply_to_message_id)
            payload["allow_sending_without_reply"] = True
        son_id = _tg_istek_retry(url, data=payload)
        time.sleep(0.3)
    return son_id

def aktif_formasyonlari_kontrol_et(aktifler, ozet):
    degisen_anahtarlar = []
    for anahtar, kayit in list(aktifler.items()):
        if kayit.get("durum") != "AKTIF" or kayit.get("yon") != "YUKARI":
            degisen_anahtarlar.append(anahtar)
            continue
        sembol = kayit.get("sembol")
        periyot = kayit.get("periyot")
        if periyot not in PERIYOTLAR:
            continue
        if periyot == "4h":
            df = saatlikten_4s_uret(veri_cek(sembol, "1h", tail_limit=150))
        else:
            df = veri_cek(sembol, periyot, tail_limit=40)
        if df is None or len(df) < 2:
            continue

        son_fiyat = float(df["Close"].iloc[-1])
        giris = float(kayit.get("giris_fiyat", son_fiyat))
        zirve = max(float(kayit.get("zirve", giris)), son_fiyat)
        kayit["son_fiyat"] = round(son_fiyat, 2)
        kayit["zirve"] = round(zirve, 2)
        kar_pct = ((son_fiyat - giris) / giris * 100.0) if giris > 0 else 0.0

        yon = kayit.get("yon")
        hedef = float(kayit.get("hedef", 0))
        stop = float(kayit.get("stop", 0))
        boyun = float(kayit.get("boyun", 0))
        msg_id = kayit.get("message_id")
        etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)
        kisa_tf = PERIYOT_KISA.get(periyot, "GÜNLÜK")
        form_ad = kayit.get("formasyon", "")

        # 1. Ön Uyarı -> Teyitli Kırılım
        if kayit.get("asama") == "ON_UYARI" and boyun > 0:
            if son_fiyat >= boyun:
                kayit["asama"] = "TEYITLI"
                teyit_msg = (
                    f"🟢 *{sembol}* [{etiket_tf}] • *TEYİTLİ KIRILIM ONAYI*\n"
                    f"• Sinyal: *{form_ad}* ({yon})\n"
                    f"• Fiyat: *{son_fiyat:.2f}* | Kırılım: *{boyun:.2f}*\n"
                    f"• 1. Hedef: *{hedef:.2f}* | Stop: *{stop:.2f}*"
                )


                telegram_mesaj_gonder(teyit_msg, reply_to_message_id=msg_id)
                time.sleep(0.4)

        # 2. STOP KONTROLÜ (Zarar-Kes, Maliyet veya İz Süren Kâr Koruma)
        if stop > 0 and son_fiyat <= stop:
            gercek_kz = ((stop - giris) / giris * 100.0) if giris > 0 else kar_pct
            if gercek_kz >= 1.0:
                durum_detay = "KÂR KORUMA STOP"
                baslik = f"🎯 *KÂR KORUMA İLE KAPANDI (%{gercek_kz:+.2f})*"
            elif gercek_kz >= -0.3:
                durum_detay = "MALİYET STOP"
                baslik = f"🛡️ *MALİYET STOP İLE KAPANDI (%{gercek_kz:+.2f})*"
            else:
                durum_detay = "ZARAR-KES STOP"
                baslik = f"🛑 *SİNYAL STOP OLDU (%{gercek_kz:+.2f})*"

            kayit["durum"] = "STOP"
            kayit["kapanis_fiyat"] = round(stop, 2)
            kayit["kapanis_zamani"] = tr_simdi().strftime("%Y-%m-%d %H:%M")
            degisen_anahtarlar.append(anahtar)
            arsiv_islem_ekle(kayit, durum_detay, stop)
            ozet["stop"].append({
                "sembol": sembol,
                "periyot": etiket_tf,
                "periyot_kisa": kisa_tf,
                "formasyon": form_ad,
                "durum_detay": durum_detay,
                "kz_pct": round(gercek_kz, 2),
                "fiyat": round(stop, 2),
            })
            reply_msg = (
                f"{baslik}\n"
                f"• Sembol: *{sembol}* [{etiket_tf}]\n"
                f"• Sinyal: *{form_ad}* | Çıkış: *{stop:.2f} TL* | Net: *%{gercek_kz:+.2f}*"
            )
            telegram_mesaj_gonder(reply_msg, reply_to_message_id=msg_id)
            time.sleep(0.4)
            continue

        # 3. HİBRİT 1. HEDEF ONAYI + İZ SÜREN STOP (Kapatmaz, kârı kilitleyip trendi sürer)
        if hedef > 0 and son_fiyat >= hedef and not kayit.get("hedef_gecildi"):
            kayit["hedef_gecildi"] = True
            yeni_stop = round(max(stop, hedef * 0.985, zirve * 0.975), 2)
            kayit["stop"] = yeni_stop
            kayit["maliyete_cekildi"] = True
            stop = yeni_stop
            telegram_mesaj_gonder(
                f"🚀 *{sembol}* [{etiket_tf}] • *1. HEDEF GEÇİLDİ — İZ SÜREN STOP AKTİF*\n"
                f"• 1. hedefini ({hedef:.2f}) aştı (Kâr: *%{kar_pct:+.2f}*).\n"
                f"• İşlem trend takibiyle sürüyor • Yeni Stop: *{stop:.2f} TL*",
                reply_to_message_id=msg_id,
            )

            time.sleep(0.4)

        # 4. KADEMELİ KÂR KİLİTLEME & ZİRVE TAKİBİ
        if kayit.get("hedef_gecildi") or kar_pct >= 10.0:
            iz_stop = round(zirve * 0.972, 2)
            if iz_stop > stop:
                kayit["stop"] = iz_stop
        elif kar_pct >= 7.0:
            kilit_stop = round(giris * 1.035, 2)
            if kilit_stop > stop:
                kayit["stop"] = kilit_stop
                kayit["maliyete_cekildi"] = True
        elif kar_pct >= 3.5 and not kayit.get("maliyete_cekildi") and giris > stop:
            kayit["stop"] = round(giris, 2)
            kayit["maliyete_cekildi"] = True
            telegram_mesaj_gonder(
                f"🛡️ *{sembol}* [{etiket_tf}] • *STOP MALİYETİNE ÇEKİLDİ*\n"
                f"• Fiyat +%3.5 kâra ulaştı • Yeni Stop: *{giris:.2f} TL*",
                reply_to_message_id=msg_id,
            )
            time.sleep(0.3)

    for k in degisen_anahtarlar:
        aktifler.pop(k, None)

def gun_sonu_raporu_gonder(aktifler, ozet):
    simdi = tr_simdi()
    if simdi.weekday() >= 5:
        return
    if (13, 0) <= (simdi.hour, simdi.minute) <= (14, 30) and not ozet.get("ogle_gonderildi"):
        gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet, rapor_etiket="ÖĞLE SEANSI")
        ozet["ogle_gonderildi"] = True
        json_kaydet(OZET_DOSYASI, ozet)
    if (simdi.hour, simdi.minute) >= (18, 12) and not ozet.get("rapor_gonderildi"):
        gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet, rapor_etiket="GÜN SONU")
        ozet["rapor_gonderildi"] = True
        json_kaydet(OZET_DOSYASI, ozet)
    if simdi.weekday() == 4 and (simdi.hour, simdi.minute) >= (18, 12) and not ozet.get("haftalik_gonderildi"):
        h_gorsel = periyodik_performans_gorseli_olustur(gun_sayisi=7, baslik="HAFTALIK PERFORMANS KARNESİ")
        if h_gorsel:
            mid = telegram_foto_gonder(h_gorsel, f"📅 *MSNGR Haftalık Performans Karnesi* ({ozet.get('tarih')})")
            if mid:
                ozet["haftalik_gonderildi"] = True
                json_kaydet(OZET_DOSYASI, ozet)
            if os.path.exists(h_gorsel):
                os.remove(h_gorsel)
    yarin = simdi + timedelta(days=1)
    if yarin.day == 1 and (simdi.hour, simdi.minute) >= (18, 12) and not ozet.get("aylik_gonderildi"):
        a_gorsel = periyodik_performans_gorseli_olustur(gun_sayisi=31, baslik="AYLIK PERFORMANS KARNESİ")
        if a_gorsel:
            mid = telegram_foto_gonder(a_gorsel, f"🗓️ *MSNGR Aylık Performans Karnesi* ({simdi.strftime('%m/%Y')})")
            if mid:
                ozet["aylik_gonderildi"] = True
                json_kaydet(OZET_DOSYASI, ozet)
            if os.path.exists(a_gorsel):
                os.remove(a_gorsel)

def _sinyal_isle(df, sembol, periyot, sonuc, kategori, aktifler, ozet, xu100_guclu=True, gunluk_ema20_ustu=True):
    formasyon_ad, boyun, hedef, stop, cizgiler, yon = sonuc
    fiyat = float(df["Close"].iloc[-1])
    if yon == "YUKARI" and not xu100_guclu:
        return
    if yon == "YUKARI" and periyot in ("1h", "4h") and not gunluk_ema20_ustu:
        return

    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.030)
    if yon == "YUKARI":
        min_izinli_stop = round(fiyat * (1.0 - max_stop_pct), 2)
        if stop < min_izinli_stop:
            stop = min_izinli_stop
    elif yon == "ASAGI":
        max_izinli_stop = round(fiyat * (1.0 + max_stop_pct), 2)
        if stop > max_izinli_stop:
            stop = max_izinli_stop

    rr_ok, _, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
    if not rr_ok:
        return
    anahtar = f"{sembol}_{periyot}_{kategori}_{formasyon_ad}_{yon}"
    uyari_listesi = ozet.setdefault("uyarilar", [])
    if anahtar in uyari_listesi:
        return
    mevcut = aktifler.get(anahtar)
    if mevcut and mevcut.get("durum") == "AKTIF":
        return

    etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)
    kisa_tf = PERIYOT_KISA.get(periyot, "GÜNLÜK")
    bugun_kayitli = any(
        x.get("sembol") == sembol and x.get("periyot_kisa") == kisa_tf and x.get("formasyon") == formasyon_ad
        for x in ozet.get("yeni", [])
    )
    if bugun_kayitli:
        return

    hacim_orani = hacim_orani_hesapla(df)
    filtre_ok, kirilim_etiket = sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani, sembol=sembol)
    if not filtre_ok:
        return

    fk_str, pddd_str, pddd_val, _ = temel_veri_al(sembol)
    if sembol not in ENDEKSLER and pddd_val is not None:
        if pddd_val <= 0 or pddd_val > MAX_PDDD:
            return

    rsi = rsi_hesapla(df["Close"])
    skor = 4
    if hacim_orani >= 2.0:
        skor += 2
    elif hacim_orani >= 1.5:
        skor += 1
    if xu100_guclu:
        skor += 1
    if gunluk_ema20_ustu:
        skor += 1
    if 48 <= rsi <= 66:
        skor += 1
    if rr >= 2.0:
        skor += 1
    skor = min(skor, 10)

    asama = "TEYITLI" if "TAM KIRILIM" in kirilim_etiket else "ON_UYARI"
    durum_ikon = "🟢" if asama == "TEYITLI" else "🟡"
    pano_ikon = "●" if asama == "TEYITLI" else "○"
    fark_pct = ((fiyat - boyun) / boyun * 100.0) if boyun > 0 else 0.0
    grafik_yolu = grafik_ciz(
        df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon,
        kirilim_etiket, rr, rsi, hacim_orani, skor=skor, fk_str=fk_str, pddd_str=pddd_str
    )

    if yon == "ASAGI":
        uyari_mesaj = (
            f"⚠️ *{sembol}* [{etiket_tf}] • *DÜŞÜŞ / SATIŞ BASKISI UYARISI* | ★ *{skor}/10*\n"
            f"• Durum: *{kirilim_etiket}*\n"
            f"• {kategori}: *{formasyon_ad}* (Aşağı Kırılım)\n"
            f"• Fiyat: *{fiyat:.2f}* | Destek/Boyun: *{boyun:.2f}* (%{fark_pct:+.2f})\n"
            f"• Olası Düşüş Hedefi: *{hedef:.2f}* | Stop: *{stop:.2f}*\n"
            f"• RSI(14): *{rsi}* | Hacim: *{hacim_orani}x*\n"
            f"📌 _Portföyde varsa koruma/satış değerlendirilebilir._"
        )

        mid = telegram_foto_gonder(grafik_yolu, uyari_mesaj) if grafik_yolu else telegram_mesaj_gonder(uyari_mesaj)
        if grafik_yolu and os.path.exists(grafik_yolu):
            os.remove(grafik_yolu)
        if mid:
            uyari_listesi.append(anahtar)
            json_kaydet(OZET_DOSYASI, ozet)
            time.sleep(1.0)
        return

    stop_yuzde_bilgi = int(round(max_stop_pct * 100))
    mesaj = (
        f"{durum_ikon} *{sembol}* [{etiket_tf}] | *{kirilim_etiket}* | ★ *{skor}/10*\n"
        f"• {kategori}: *{formasyon_ad}* ({yon})\n"
        f"• Fiyat: *{fiyat:.2f}* | Kırılım Eşiği: *{boyun:.2f}* (%{fark_pct:+.2f})\n"
        f"• 1. Hedef (İz Süren): *{hedef:.2f}* | Stop (%{stop_yuzde_bilgi}): *{stop:.2f}* | R/R: *{rr}*\n"
        f"• RSI(14): *{rsi}* | Hacim: *{hacim_orani}x* | PD/DD: *{pddd_str}*"
    )
    msg_id = telegram_foto_gonder(grafik_yolu, mesaj) if grafik_yolu else telegram_mesaj_gonder(mesaj)
    if grafik_yolu and os.path.exists(grafik_yolu):
        os.remove(grafik_yolu)
    if msg_id:
        aktifler[anahtar] = {
            "sembol": sembol,
            "periyot": periyot,
            "kategori": kategori,
            "formasyon": formasyon_ad,
            "yon": yon,
            "asama": asama,
            "boyun": boyun,
            "hedef": hedef,
            "stop": stop,
            "giris_fiyat": round(fiyat, 2),
            "son_fiyat": round(fiyat, 2),
            "zirve": round(fiyat, 2),
            "hedef_gecildi": False,
            "maliyete_cekildi": False,
            "tarih": tr_simdi().strftime("%Y-%m-%d %H:%M"),
            "durum": "AKTIF",
            "message_id": msg_id,
        }
        ozet["yeni"].append({
            "sembol": sembol,
            "periyot": etiket_tf,
            "periyot_kisa": kisa_tf,
            "formasyon": formasyon_ad,
            "yon": yon,
            "ikon": pano_ikon,
            "fark_str": f"%{fark_pct:+.2f}",
            "fiyat": round(fiyat, 2),
        })
        json_kaydet(TAKIP_DOSYASI, aktifler)
        json_kaydet(OZET_DOSYASI, ozet)
        time.sleep(1.0)

# ==================== ANA TARAMA AKIŞI ====================
def xu100_trend_durumu():
    df_xu = veri_cek("XU100", "1d", tail_limit=40)
    if df_xu is None or len(df_xu) < 20:
        return True, "XU100: Veri Bekleniyor", "#38bdf8"
    son = float(df_xu["Close"].iloc[-1])
    onc = float(df_xu["Close"].iloc[-2])
    deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
    ema20 = float(df_xu["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    guclu = (son >= ema20) and (deg > -1.5)
    if guclu:
        return True, f"XU100 Güçlü (EMA20 Üstü • %{deg:+.2f})", "#22c55e"
    return False, f"XU100 Zayıf/Korumada (%{deg:+.2f})", "#ef4444"

def _tek_sembol_tara(sembol):
    bulunanlar = []
    df_1d = veri_cek(sembol, "1d", tail_limit=BAR_SAYISI)
    if df_1d is None:
        return sembol, bulunanlar, True
    if sembol not in ENDEKSLER and spek_veya_sig_mi(df_1d):
        return sembol, bulunanlar, True
    ema20_1d = float(df_1d["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    gunluk_ema20_ustu = float(df_1d["Close"].iloc[-1]) >= ema20_1d
    df_1h_tam = veri_cek(sembol, "1h", tail_limit=220)
    df_1h = df_1h_tam.tail(BAR_SAYISI).copy() if df_1h_tam is not None else None
    veriler = {
        "1h": df_1h,
        "4h": saatlikten_4s_uret(df_1h_tam),
        "1d": df_1d,
    }
    for periyot, df in veriler.items():
        if df is None:
            continue
        form_sonuc = formasyon_bul(df, periyot=periyot)
        if form_sonuc:
            bulunanlar.append((df, periyot, form_sonuc, "FORMASYON"))
        fib_sonuc = fib_sinyal_bul(df, periyot=periyot)
        if fib_sonuc:
            bulunanlar.append((df, periyot, fib_sonuc, "FIBO"))
    return sembol, bulunanlar, gunluk_ema20_ustu

def tara():
    simdi = tr_simdi()
    manuel_mi = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    saat_dk = (simdi.hour, simdi.minute)

    sabah_penceresi = (simdi.weekday() < 5) and ((6, 55) <= saat_dk <= (8, 30))
    seans_tarama_penceresi = (simdi.weekday() < 5) and ((10, 0) < saat_dk <= (17, 50))
    rapor_penceresi = (simdi.weekday() < 5) and ((18, 12) <= saat_dk <= (19, 30))

    print(f"[BASLANGIC] {simdi.strftime('%Y-%m-%d %H:%M:%S')} TSİ | Manuel={manuel_mi}", flush=True)
    if not TOKEN or not CHAT_ID:
        print("[HATA] TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID eksik.", flush=True)
        return
    if not manuel_mi and not (sabah_penceresi or seans_tarama_penceresi or rapor_penceresi):
        print("[BILGI] Tarama veya rapor penceresi dışında, otomatik çalışma atlandı.", flush=True)
        return

    aktifler = json_yukle(TAKIP_DOSYASI, {})
    aktifler = {
        k: v for k, v in aktifler.items()
        if str(v.get("tarih", "")) >= "2026-12-21"
    }
    ozet = ozet_yukle()


    # 1. SABAH 08:30 BÜLTENİ (2 Sayfa Görsel + Detaylı Metin)
    if not manuel_mi and sabah_penceresi:
        if not ozet.get("sabah_gonderildi"):
            semboller, tedbirli_sayisi = sembol_listesi_al()
            sabah_bulteni_olustur_ve_gonder(semboller, tedbirli_sayisi, aktifler, ozet)
        print("[BITIS] Sabah bülteni kontrolü tamamlandı.", flush=True)
        return

    # Açık pozisyonların güncel fiyat & hibrit iz süren stop kontrolü
    aktif_formasyonlari_kontrol_et(aktifler, ozet)

    # 2. GÜN SONU RAPORU MODU (18:12 - 19:30 Arası - Yeni tarama yapmaz, 2 Dosya Karne gönderir)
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
                for df, periyot, sonuc, kategori in bulunanlar:
                    _sinyal_isle(
                        df, sembol, periyot, sonuc, kategori, aktifler, ozet,
                        xu100_guclu=xu100_guclu, gunluk_ema20_ustu=gunluk_ema20_ustu
                    )
            except Exception as e:
                print(f"[PARALEL-HATA] {e}", flush=True)

    json_kaydet(TAKIP_DOSYASI, aktifler)
    json_kaydet(OZET_DOSYASI, ozet)
    if manuel_mi:
        gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet, rapor_etiket="MANUEL TEST")
    else:
        gun_sonu_raporu_gonder(aktifler, ozet)
    print("[BITIS] Tarama tamamlandı.", flush=True)

if __name__ == "__main__":
    tara()
