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
BIST_KONU_ID = 3         # Telegram grubundaki "BIST Formasyon..." sekmesinin Topic ID'si
TARAMALAR_KONU_ID = 298  # Telegram grubundaki yeni "Taramalar" sekmesinin Topic ID'si

TAKIP_DOSYASI = "aktif_formasyonlar.json"
OZET_DOSYASI = "gunluk_ozet.json"
TARAMA_TAKIP_DOSYASI = "tarama_takip.json"
TARAMA_ARSIV_DOSYASI = "tarama_arsiv.json"
TARAMA_SURUM_KODU = "v3_top5_final"

SABAH_GORSEL_1 = "sabah_bulteni_1.png"
SABAH_GORSEL_2 = "sabah_bulteni_2_kap.png"
ACILIS_GORSEL = "acilis_yol_haritasi.png"
ARSIV_DOSYASI = "islem_arsivi.json"
PERYODIK_GORSEL_DOSYASI = "periyodik_performans.png"

ENDEKSLER = ["XU030", "XU100"]

MIN_RR_ORANI = 2.50
MIN_HACIM_ORANI = 1.35
KIRILIM_ALT_YAKINLIK_PCT = 0.006
KIRILIM_UST_TOLERANS_PCT = 0.012
PERIYOT_MAX_STOP = {"1h": 0.020, "4h": 0.030, "1d": 0.040}
PERIYOT_MIN_HEDEF_PCT = {"1h": 0.040, "4h": 0.060, "1d": 0.080}

MIN_GUNLUK_TL_HACIM = 30_000_000
MAX_PDDD = 20.0
BAR_SAYISI = 120

PERIYOTLAR = ["1h", "4h", "1d"]
PERIYOT_GECMIS = {"1h": "3mo", "4h": "3mo", "1d": "1y"}
PERIYOT_ETIKET = {"1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}
PERIYOT_KISA = {"1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}

# Sabit ve Dini Resmi Tatil Gunleri (GG-AA ve YYYY-AA-GG)
SABIT_RESMI_TATILLER = {"01-01", "23-04", "01-05", "19-05", "15-07", "30-08", "29-10"}
OZEL_TATIL_TARIHLERI = {
    "2026-03-20", "2026-03-21", "2026-03-22",
    "2026-05-27", "2026-05-28", "2026-05-29", "2026-05-30",
    "2027-03-09", "2027-03-10", "2027-03-11",
    "2027-05-16", "2027-05-17", "2027-05-18", "2027-05-19",
}

def resmi_tatil_mi(dt_obj=None) -> bool:
    simdi = dt_obj or tr_simdi()
    if simdi.weekday() >= 5:
        return True
    if simdi.strftime("%d-%m") in SABIT_RESMI_TATILLER:
        return True
    if simdi.strftime("%Y-%m-%d") in OZEL_TATIL_TARIHLERI:
        return True
    return False

def bist_bugun_kapali_mi(df_xu100_1d, dt_obj=None) -> bool:
    simdi = dt_obj or tr_simdi()
    if resmi_tatil_mi(simdi):
        return True
    dk = simdi.hour * 60 + simdi.minute
    if dk >= 615 and df_xu100_1d is not None and not df_xu100_1d.empty:
        son_mum_tarih = pd.Timestamp(df_xu100_1d.index[-1]).strftime("%Y-%m-%d")
        if son_mum_tarih != simdi.strftime("%Y-%m-%d"):
            return True
    return False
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
        "acilis_gonderildi": False,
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
    return s.isalpha() and 4 <= len(s) <= 5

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
        fn = getattr(bp, "vbts", None) or getattr(bp, "tedbirli_hisseler", None)
        if callable(fn):
            _kodlari_topla(fn(), tedbirliler)
    except Exception:
        pass
    print(f"[INFO] Taramadan hariç tutulan tedbirli hisse sayısı: {len(tedbirliler)}", flush=True)
    return tedbirliler

def sembol_listesi_al():
    kodlar = set()
    # 1. Oncelik: XUTUM (BIST Tum Endeksi - tam 575-587 gercek BIST hissesi)
    if hasattr(bp, "Index"):
        try:
            idx_obj = bp.Index("XUTUM")
            for attr in ("components", "constituents", "symbols", "tickers"):
                if hasattr(idx_obj, attr):
                    val = getattr(idx_obj, attr)
                    _kodlari_topla(val() if callable(val) else val, kodlar)
                    break
        except Exception:
            pass

    # 2. Yedek: XUTUM bos donerse genel hisse listesinden tamamla
    if len(kodlar) < 400:
        for fn_name in ("companies", "all_stocks", "bist_tickers", "tickers", "symbols"):
            fn = getattr(bp, fn_name, None)
            if callable(fn):
                try:
                    raw = fn()
                    if raw is not None:
                        _kodlari_topla(raw, kodlar)
                    if len(kodlar) >= 400:
                        break
                except Exception:
                    pass

    tedbirli_set = tedbirli_hisseleri_al()
    hisseler = sorted(k for k in kodlar if k not in ENDEKSLER and k not in tedbirli_set)
    semboller = list(ENDEKSLER) + hisseler
    print(f"[INFO] Taranacak sembol sayısı (Tüm BIST): {len(semboller)} (Tedbirli elenen: {len(tedbirli_set)})", flush=True)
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

def veri_cek(sembol, periyot, deneme=3, tail_limit=BAR_SAYISI):
    gecmis = PERIYOT_GECMIS.get(periyot, "1y")
    for i in range(deneme):
        try:
            time.sleep(0.01)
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
                time.sleep(1.0 * (i + 1))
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
    import xml.etree.ElementTree as ET
    sonuc = {
        "USD/TRY": ("-", 0.0),
        "EUR/TRY": ("-", 0.0),
        "GRAM ALTIN": ("-", 0.0),
        "ONS ALTIN": ("-", 0.0),
        "BRENT": ("-", 0.0),
        "S&P 500": ("-", 0.0),
        "NASDAQ": ("-", 0.0),
        "VIX": ("-", 0.0),
    }

    # 1. YONTEM: yfinance kutuphanesi (URL gerektirmez, en temiz ve hizli yontem)
    try:
        import yfinance as yf
        yf_map = [
            ("USD/TRY", "TRY=X"),
            ("EUR/TRY", "EURTRY=X"),
            ("ONS ALTIN", "GC=F"),
            ("BRENT", "BZ=F"),
            ("S&P 500", "^GSPC"),
            ("NASDAQ", "^IXIC"),
            ("VIX", "^VIX"),
        ]
        for etiket, ticker in yf_map:
            try:
                hist = yf.Ticker(ticker).history(period="5d", interval="1d")
                if hist is not None and not hist.empty:
                    closes = hist["Close"].dropna()
                    if len(closes) >= 1:
                        son = float(closes.iloc[-1])
                        onc = float(closes.iloc[-2]) if len(closes) >= 2 else son
                        deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
                        if son > 0:
                            sonuc[etiket] = (f"{son:,.2f}", round(deg, 2))
            except Exception:
                continue
    except Exception:
        pass

    # 2. YONTEM (Yedek): TCMB Resmi Kur XML (Parcali URL ile kisaltma korumali)
    if sonuc["USD/TRY"][0] == "-":
        headers = {"User-Agent": "Mozilla/5.0"}
        tcmb_host = "https://tcmb.gov.tr"
        tcmb_yollar = ["/kurlar/today.xml"]
        simdi_dt = tr_simdi()
        for geri_gun in range(1, 8):
            g_dt = simdi_dt - timedelta(days=geri_gun)
            if g_dt.weekday() < 5:
                tcmb_yollar.append(f"/kurlar/{g_dt.strftime('%Y%m')}/{g_dt.strftime('%d%m%Y')}.xml")

        for yol in tcmb_yollar:
            try:
                r_tcmb = requests.get(tcmb_host + yol, headers=headers, timeout=10)
                if r_tcmb.ok and b"<Tarih_Date" in r_tcmb.content:
                    root = ET.fromstring(r_tcmb.content)
                    for cur in root.findall("Currency"):
                        kod = cur.attrib.get("CurrencyCode", "")
                        alis = cur.findtext("ForexBuying") or cur.findtext("BanknoteBuying")
                        satis = cur.findtext("ForexSelling") or alis
                        if alis and satis:
                            ort_kur = (float(alis) + float(satis)) / 2.0
                            if kod == "USD" and sonuc["USD/TRY"][0] == "-":
                                sonuc["USD/TRY"] = (f"{ort_kur:,.2f}", 0.0)
                            elif kod == "EUR" and sonuc["EUR/TRY"][0] == "-":
                                sonuc["EUR/TRY"] = (f"{ort_kur:,.2f}", 0.0)
                    if sonuc["USD/TRY"][0] != "-":
                        break
            except Exception:
                continue
    if sonuc["ONS ALTIN"][0] == "-":
        try:
            import yfinance as yf
            for alt_ons in ("XAUUSD=X", "XAU=X", "MGC=F"):
                try:
                    hist_o = yf.Ticker(alt_ons).history(period="5d", interval="1d")
                    if hist_o is not None and not hist_o.empty:
                        c_o = hist_o["Close"].dropna()
                        if len(c_o) >= 1 and float(c_o.iloc[-1]) > 0:
                            son_o = float(c_o.iloc[-1])
                            onc_o = float(c_o.iloc[-2]) if len(c_o) >= 2 else son_o
                            deg_o = ((son_o - onc_o) / onc_o * 100.0) if onc_o > 0 else 0.0
                            sonuc["ONS ALTIN"] = (f"{son_o:,.2f}", round(deg_o, 2))
                            break
                except Exception:
                    continue
        except Exception:
            pass

    # 3. GRAM ALTIN HESABI: (Ons Altin * USD/TRY) / 31.1034768
    try:
        if sonuc["ONS ALTIN"][0] != "-" and sonuc["USD/TRY"][0] != "-":
            ons_v = float(sonuc["ONS ALTIN"][0].replace(",", ""))
            usd_v = float(sonuc["USD/TRY"][0].replace(",", ""))
            gram_hesap = (ons_v * usd_v) / 31.1034768
            sonuc["GRAM ALTIN"] = (f"{gram_hesap:,.2f}", sonuc["ONS ALTIN"][1])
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
# ==================== TEKNİK İNDİKATÖRLER & KOMPOZİT TEYİT ====================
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

def tl_hacim_formatla(tl_tutar: float) -> str:
    if tl_tutar >= 1_000_000_000:
        return f"{tl_tutar / 1_000_000_000:.2f} Milyar TL"
    if tl_tutar >= 1_000_000:
        return f"{tl_tutar / 1_000_000:.1f} Milyon TL"
    return f"{tl_tutar:,.0f} TL"

# ==================== 11 STRATEJİ TARAMA MOTORU (%6 PRİM SINIRLI) ====================
def _ema(ser, span):
    return ser.ewm(span=span, adjust=False).mean()

def _hma(ser, length):
    half = max(1, int(length // 2))
    sqrt_l = max(1, int(round(np.sqrt(length))))
    wma_half = ser.rolling(half).apply(lambda x: np.dot(x, np.arange(1, len(x)+1)) / np.arange(1, len(x)+1).sum(), raw=True)
    wma_full = ser.rolling(length).apply(lambda x: np.dot(x, np.arange(1, len(x)+1)) / np.arange(1, len(x)+1).sum(), raw=True)
    diff = 2.0 * wma_half - wma_full
    return diff.rolling(sqrt_l).apply(lambda x: np.dot(x, np.arange(1, len(x)+1)) / np.arange(1, len(x)+1).sum(), raw=True)

def _toma(close, period=2, pct=2.0):
    ema_v = _ema(close, period).to_numpy()
    n = len(ema_v)
    toma = np.copy(ema_v)
    dir_arr = np.ones(n, dtype=int)
    for i in range(1, n):
        fark = ema_v[i] * (pct / 100.0)
        alt = ema_v[i] - fark
        ust = ema_v[i] + fark
        if dir_arr[i-1] == 1:
            if ema_v[i] < toma[i-1]:
                dir_arr[i] = -1
                toma[i] = ust
            else:
                toma[i] = max(alt, toma[i-1])
        else:
            if ema_v[i] > toma[i-1]:
                dir_arr[i] = 1
                toma[i] = alt
            else:
                toma[i] = min(ust, toma[i-1])
    return pd.Series(toma, index=close.index)

def strateji_taramalarini_calistir(df, periyot, df_1d=None):
    bulunanlar = []
    if df is None or len(df) < 55:
        return bulunanlar
    try:
        high = df["High"].astype(float)
        low = df["Low"].astype(float)
        close = df["Close"].astype(float)
        open_p = df["Open"].astype(float)
        vol = df["Volume"].astype(float)

        if float(vol.iloc[-1]) <= 0.0:
            return bulunanlar
        if float(vol.iloc[-1]) <= 0.0:
            return bulunanlar

        fiyat = float(close.iloc[-1])
        onceki = float(close.iloc[-2]) if len(close) >= 2 else fiyat

        if df_1d is not None and len(df_1d) >= 2:
            gun_onceki = float(df_1d["Close"].iloc[-2])
            gun_fiyat = float(df_1d["Close"].iloc[-1])

        if df_1d is not None and len(df_1d) >= 2:
            gun_onceki = float(df_1d["Close"].iloc[-2])
            gun_fiyat = float(df_1d["Close"].iloc[-1])
            degisim = ((gun_fiyat - gun_onceki) / gun_onceki * 100.0) if gun_onceki > 0 else 0.0
        else:
            degisim = ((fiyat - onceki) / onceki * 100.0) if onceki > 0 else 0.0


        if fiyat <= float(open_p.iloc[-1]) or not (0.5 <= degisim <= 6.0):
            return bulunanlar

        ort20_v = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else 0.0
        ort100_v = float(vol.iloc[-101:-1].mean()) if len(vol) >= 101 else ort20_v
        hacim_kat = (float(vol.iloc[-1]) / ort20_v) if ort20_v > 0 else 1.0
        tl_hacim = fiyat * float(vol.iloc[-1])

        ema9 = _ema(close, 9)
        ema20 = _ema(close, 20)
        ema21 = _ema(close, 21)
        ema50 = _ema(close, 50)
        ema100 = _ema(close, 100)
        ema200 = _ema(close, 200)

        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        rsi_ser = (100.0 - (100.0 / (1.0 + (gain / loss.replace(0, np.nan))))).fillna(50.0)
        rsi_0, rsi_1 = float(rsi_ser.iloc[-1]), float(rsi_ser.iloc[-2])

        tp = (high + low + close) / 3.0
        rmf = tp * vol
        pos_mf = rmf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
        neg_mf = rmf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
        mfi_ser = (100.0 - (100.0 / (1.0 + (pos_mf / neg_mf.replace(0, np.nan))))).fillna(50.0)
        mfi_0, mfi_1 = float(mfi_ser.iloc[-1]), float(mfi_ser.iloc[-2])

        macd_line = _ema(close, 12) - _ema(close, 26)
        macd_sig = _ema(macd_line, 9)
        macd_ok = float(macd_line.iloc[-1]) > float(macd_sig.iloc[-1])

        mf_mult = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
        cmf_val = float((mf_mult.fillna(0.0) * vol).rolling(20).sum().iloc[-1] / vol.rolling(20).sum().replace(0, np.nan).iloc[-1])

        tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
        up_m, dn_m = high.diff(), -low.diff()
        p_dm = up_m.where((up_m > dn_m) & (up_m > 0), 0.0)
        m_dm = dn_m.where((dn_m > up_m) & (dn_m > 0), 0.0)
        p_di = 100.0 * (p_dm.ewm(alpha=1/14, adjust=False).mean() / atr14.replace(0, np.nan))
        m_di = 100.0 * (m_dm.ewm(alpha=1/14, adjust=False).mean() / atr14.replace(0, np.nan))
        dx = 100.0 * ((p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan))
        adx_val = float(dx.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
        di_0 = float(p_di.iloc[-1]) > float(m_di.iloc[-1])
        di_1 = float(p_di.iloc[-2]) > float(m_di.iloc[-2])

        atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
        hl2 = (high + low) / 2.0
        upper = (hl2 + 3.0 * atr10).to_numpy()
        lower = (hl2 - 3.0 * atr10).to_numpy()
        c_arr = close.to_numpy()
        n = len(c_arr)
        f_up, f_lo, st_dir = np.copy(upper), np.copy(lower), np.ones(n, dtype=int)
        for i in range(1, n):
            f_up[i] = upper[i] if (upper[i] < f_up[i-1] or c_arr[i-1] > f_up[i-1]) else f_up[i-1]
            f_lo[i] = lower[i] if (lower[i] > f_lo[i-1] or c_arr[i-1] < f_lo[i-1]) else f_lo[i-1]
            st_dir[i] = (-1 if c_arr[i] < f_lo[i] else 1) if st_dir[i-1] == 1 else (1 if c_arr[i] > f_up[i] else -1)
        st_0, st_1 = (st_dir[-1] == 1), (st_dir[-2] == 1)

        tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2.0
        kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2.0
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2.0).shift(26)
        ich_0 = float(tenkan.iloc[-1]) > float(kijun.iloc[-1])
        ich_1 = float(tenkan.iloc[-2]) > float(kijun.iloc[-2])
        bulut_ustu = fiyat > max(float(senkou_a.iloc[-1] or 0), float(senkou_b.iloc[-1] or 0))

        hma20 = _hma(close, 20)
        toma2 = _toma(close, 2, 2.0)
        hull_toma_ok = (fiyat > float(hma20.iloc[-1])) and (fiyat > float(toma2.iloc[-1]))

        detay = {
            "fiyat": round(fiyat, 2),
            "degisim": round(degisim, 2),
            "hacim": round(hacim_kat, 2),
            "tl_hacim": tl_hacim_formatla(tl_hacim),
            "rsi": round(rsi_0, 1),
        }

        # 1. TREND RADAR
        if st_0 and di_0 and mfi_0 > 55 and ich_0 and rsi_0 > 55 and not (st_1 and di_1 and mfi_1 > 55 and ich_1 and rsi_1 > 55):
            bulunanlar.append(("TREND RADAR", detay))

        # 2. HACİMLİ TREND BAŞLANGICI
        if fiyat > float(ema20.iloc[-1]) and st_0 and (ort100_v > 0 and float(vol.iloc[-1]) > ort100_v) and cmf_val > 0 and float(close.iloc[-2]) <= float(ema20.iloc[-2]):
            bulunanlar.append(("HACİMLİ TREND BAŞLANGICI", detay))

        # 3. DÜŞEN TREND KIRILIMI
        cci = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True))
        son20_max = float(high.iloc[-21:-1].max())
        if fiyat > son20_max and float(close.iloc[-2]) <= son20_max and float(cci.iloc[-1]) > 50 and rsi_0 > 50:
            bulunanlar.append(("DÜŞEN TREND KIRILIMI", detay))

        # 4. DİNAMİK TREND TAKİP
        st_k = ((rsi_ser - rsi_ser.rolling(14).min()) / (rsi_ser.rolling(14).max() - rsi_ser.rolling(14).min()).replace(0, np.nan)) * 100.0
        if float(ema20.iloc[-1]) > float(ema50.iloc[-1]) and (45 <= rsi_0 <= 65) and float(st_k.iloc[-1]) > float(st_k.iloc[-2]) and hull_toma_ok:
            bulunanlar.append(("DİNAMİK TREND TAKİP", detay))

        # 5. SEANS İÇİ MOMENTUM (1h)
        if periyot == "1h" and hacim_kat > 1.4 and float(ema9.iloc[-1]) > float(ema21.iloc[-1]) and (50 <= rsi_0 <= 68) and mfi_0 > 50 and macd_ok:
            bulunanlar.append(("SEANS İÇİ MOMENTUM", detay))

        # 6. YÜKSEK HACİMLİ RALLİ (1h/4h)
        if periyot in ("1h", "4h") and hacim_kat > 1.8 and float(ema50.iloc[-1]) > float(ema100.iloc[-1]) and macd_ok and mfi_0 > 50 and (55 <= rsi_0 <= 68):
            bulunanlar.append(("YÜKSEK HACİMLİ RALLİ", detay))

        # 7. AŞIRI SATIM DİP TEPKİSİ (1d)
        if periyot == "1d" and (30 <= rsi_0 <= 42) and rsi_0 > rsi_1 and hacim_kat >= 0.9 and adx_val > 14:
            bulunanlar.append(("AŞIRI SATIM DİP TEPKİSİ", detay))

        # 8. RSI POZİTİF UYUMSUZLUK (4h/1d)
        if periyot in ("4h", "1d") and float(low.iloc[-1]) <= float(low.iloc[-15:-2].min()) * 1.01 and rsi_0 > float(rsi_ser.iloc[-15:-2].min()) + 3.0:
            bulunanlar.append(("RSI POZİTİF UYUMSUZLUK", detay))

        # 9. ZİRVE KIRILIM ADAYI 52H (1d)
        if periyot == "1d" and len(high) >= 200:
            zirve_52h = float(high.iloc[-252:].max())
            if zirve_52h * 0.95 <= fiyat <= zirve_52h:
                bulunanlar.append(("ZİRVE KIRILIM ADAYI (52H)", detay))

        # 10. ALTIN KESİŞİM & EMA21
        if float(ema50.iloc[-1]) > float(ema200.iloc[-1]) and fiyat > float(ema21.iloc[-1]) and float(close.iloc[-2]) <= float(ema21.iloc[-2]) and macd_ok and rsi_0 > 50:
            bulunanlar.append(("ALTIN KESİŞİM & EMA21", detay))

        # 11. ULTRA KOMPOZİT SKOR
        if hacim_kat > 1.8 and float(ema9.iloc[-1]) > float(ema21.iloc[-1]) > float(ema50.iloc[-1]) and hull_toma_ok and adx_val > 20 and cmf_val > 0.1 and rsi_0 > 55 and mfi_0 > 55 and macd_ok and bulut_ustu:
            bulunanlar.append(("ULTRA KOMPOZİT SKOR", detay))

    except Exception:
        pass
    return bulunanlar

def xu100_kompozit_kontrol(df, periyot="1d", df_xu100=None):
    try:
        if df is None or len(df) < 35:
            return False, ""
        pozitif_uyumsuzluk = False
        sub = df.tail(35)
        lows = sub["Low"].to_numpy(dtype=float)
        rsi_vals = rsi_serisi_hesapla(sub["Close"], 14).to_numpy(dtype=float)
        dip_noktalar = argrelextrema(lows, np.less_equal, order=3)[0]
        if len(dip_noktalar) >= 2:
            d1, d2 = int(dip_noktalar[-2]), int(dip_noktalar[-1])
            if (d2 - d1) >= 5 and d2 >= len(sub) - 8:
                if lows[d2] <= lows[d1] * 1.005 and rsi_vals[d2] > rsi_vals[d1] + 2.5:
                    pozitif_uyumsuzluk = True

        kompozit_guclu = False
        if df_xu100 is not None and len(df_xu100) >= 25:
            ortak = pd.DataFrame({
                "hisse": df["Close"],
                "xu": df_xu100["Close"]
            }).dropna()
            if len(ortak) >= 25:
                rs_seri = ortak["hisse"] / ortak["xu"]
                rs_ema21 = rs_seri.ewm(span=21, adjust=False).mean()
                if float(rs_seri.iloc[-1]) > float(rs_ema21.iloc[-1]) and float(rs_seri.iloc[-1]) > float(rs_seri.iloc[-5]):
                    kompozit_guclu = True

        notlar = []
        if kompozit_guclu:
            notlar.append("XU100 Kompozit Güçlü")
        if pozitif_uyumsuzluk:
            notlar.append("Pozitif Uyumsuzluk")

        if notlar:
            return True, " + ".join(notlar)
        return False, ""
    except Exception:
        return False, ""

def yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot="1d"):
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

    hedef_pct = odul / fiyat
    min_hedef = PERIYOT_MIN_HEDEF_PCT.get(periyot, 0.060)
    if hedef_pct < min_hedef:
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
    fiyat = float(close[-1])
    onceki_fiyat = float(close[-2])

    # SENARYO 0: FİBO AYNA (-21.4 / -38.2) DİP DÖNÜŞÜ
    if len(sub) >= 35:
        ana_sub = sub.iloc[:-12]
        a_high = ana_sub["High"].to_numpy(dtype=float)
        a_low = ana_sub["Low"].to_numpy(dtype=float)
        i_tepe = int(np.argmax(a_high))
        i_dip0 = int(np.argmin(a_low))
        if i_tepe < i_dip0:
            seviye_100 = float(a_high[i_tepe])
            seviye_0 = float(a_low[i_dip0])
            dalga_boyu = seviye_100 - seviye_0
            if dalga_boyu > 0:
                ayna_214 = seviye_0 - dalga_boyu * 0.214
                ayna_382 = seviye_0 - dalga_boyu * 0.382
                hedef_382 = seviye_0 + dalga_boyu * 0.382
                hedef_618 = seviye_0 + dalga_boyu * 0.618
                son_dip = float(np.min(low[-12:]))
                if ayna_382 * 0.985 <= son_dip <= ayna_214 * 1.015:
                    tetik_seviye = ayna_214 if fiyat < seviye_0 else seviye_0
                    if tetik_seviye * 0.992 <= fiyat <= tetik_seviye * 1.020 and fiyat > onceki_fiyat:
                        hedef = round(hedef_382 if hedef_382 > fiyat * 1.055 else hedef_618, 2)
                        stop = round(max(son_dip * 0.985, fiyat * (1.0 - max_stop_pct)), 2)
                        ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
                        if ok:
                            cizgiler = [
                                [(idx_str[i_tepe], seviye_100), (idx_str[i_dip0], seviye_0)],
                                [(idx_str[i_dip0], seviye_0), (idx_str[-1], seviye_0)],
                                [(idx_str[-6], ayna_214), (idx_str[-1], ayna_214)],
                            ]
                            return ("Fib Ayna (-21.4) AL", round(tetik_seviye, 2), hedef, stop, cizgiler, yon)

    i_hi = int(np.argmax(high))
    i_lo = int(np.argmin(low))

    # SENARYO A: Düşüş Bacağına Çekilen Fib -> Dip Bölgesi Dönüşü (+21.4 -> 38.2 / 61.8)
    if i_hi < i_lo:
        hi_val = float(high[i_hi])
        lo_val = float(low[i_lo])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        tetik_0214 = lo_val + fark * 0.214
        hedef_0382 = lo_val + fark * 0.382
        hedef_0618 = lo_val + fark * 0.618
        if float(np.min(low[-12:])) <= lo_val * 1.025 and tetik_0214 * 0.994 <= fiyat <= tetik_0214 * 1.012:
            hedef = round(hedef_0382 if hedef_0382 > fiyat * 1.055 else hedef_0618, 2)
            stop = round(max(lo_val * 0.975, fiyat * (1.0 - max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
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

        if fib_0618 * 0.985 <= float(np.min(low[-6:])) <= fib_0500 * 1.015 and fib_0500 * 0.994 <= fiyat <= fib_0500 * 1.012:
            hedef = round(hi_val, 2)
            stop = round(max(fib_0618 * 0.975, fiyat * (1.0 - max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[-6], fib_0500), (idx_str[-1], fib_0500)],
                ]
                return ("Fib Golden Zone AL", round(fib_0500, 2), hedef, stop, cizgiler, yon)

        if float(np.max(high[-12:])) >= hi_val * 0.98 and fib_0382 * 0.988 <= fiyat <= fib_0382 * 1.006:
            hedef = round(hi_val - fark * 0.786, 2)
            stop = round(min(hi_val * 1.02, fiyat * (1.0 + max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[-6], fib_0382), (idx_str[-1], fib_0382)],
                ]
                return ("Fib Tepe Reddi SAT", round(fib_0382, 2), hedef, stop, cizgiler, yon)

    return None

# ==================== TAM HİZALAMALI SİNYAL KARTI GRAFİĞİ ====================
def grafik_ciz(
    df, sembol, baslik, periyot, hedef, stop,
    cizgiler=None, boyun=None, dosya="sinyal.png",
    rsi_deger=None, hacim_orani=None, fk_str="-", pddd_str="-", durum_etiket="",
    kompozit_not="",
):
    cizim_df = df.tail(100).copy()
    fig = None
    ax_card = None
    try:
        close_s = cizim_df["Close"].astype(float)
        ema20_s = close_s.ewm(span=20, adjust=False).mean()
        ema50_s = close_s.ewm(span=50, adjust=False).mean()
        rsi_s = rsi_serisi_hesapla(close_s, 14)

        fiyat_son = float(close_s.iloc[-1])
        onceki_son = float(close_s.iloc[-2]) if len(close_s) >= 2 else fiyat_son
        gun_degisim = ((fiyat_son - onceki_son) / onceki_son * 100.0) if onceki_son > 0 else 0.0

        hedef_f = float(hedef)
        stop_f = float(stop)
        boyun_f = float(boyun) if (boyun is not None and float(boyun) > 0) else fiyat_son
        yon_metin = "YUKARI" if hedef_f > fiyat_son else "ASAGI"

        hedef_pct = ((hedef_f - fiyat_son) / fiyat_son * 100.0) if fiyat_son > 0 else 0.0
        stop_pct = ((stop_f - fiyat_son) / fiyat_son * 100.0) if fiyat_son > 0 else 0.0
        risk = abs(fiyat_son - stop_f)
        odul = abs(hedef_f - fiyat_son)
        rr_oran = round(odul / risk, 2) if risk > 0 else 0.0

        skor = 7
        if hacim_orani is not None and float(hacim_orani) >= 2.0:
            skor += 1
        if rr_oran >= 2.8:
            skor += 1
        if kompozit_not:
            skor += 1
        skor = min(10, skor)

        mc = mpf.make_marketcolors(
            up="#00e676", down="#ff5252",
            edge={"up": "#00e676", "down": "#ff5252"},
            wick={"up": "#00e676", "down": "#ff5252"},
            volume={"up": "#00e67688", "down": "#ff525288"},
        )
        stil = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            marketcolors=mc,
            facecolor="#0b0f17",
            edgecolor="#1e293b",
            gridcolor="#162032",
            gridstyle="--",
        )

        alines_list, alines_colors = [], []
        if cizgiler:
            renk_paleti = ["#ffeb3b", "#00e5ff", "#ff4081", "#7c4dff"]
            for idx, seg in enumerate(cizgiler):
                if isinstance(seg, list) and len(seg) >= 2:
                    alines_list.append(seg)
                    alines_colors.append(renk_paleti[idx % len(renk_paleti)])

        hlines_vals = [hedef_f, stop_f]
        hlines_colors = ["#00e676", "#ff5252"]
        if boyun is not None and float(boyun) > 0:
            hlines_vals.append(boyun_f)
            hlines_colors.append("#facc15")

        addplots = [
            mpf.make_addplot(ema20_s, color="#38bdf8", width=1.3),
            mpf.make_addplot(ema50_s, color="#f59e0b", width=1.3),
            mpf.make_addplot(rsi_s, panel=2, color="#818cf8", width=1.3, ylabel=""),
            mpf.make_addplot([70] * len(cizim_df), panel=2, color="#ef4444", linestyle="--", width=0.8),
            mpf.make_addplot([50] * len(cizim_df), panel=2, color="#64748b", linestyle=":", width=0.8),
            mpf.make_addplot([30] * len(cizim_df), panel=2, color="#22c55e", linestyle="--", width=0.8),
        ]

        plot_kwargs = dict(
            type="candle",
            style=stil,
            volume=True,
            addplot=addplots,
            panel_ratios=(4.5, 1.4, 1.6),
            figsize=(15.5, 8.2),
            scale_padding=dict(left=0.05, right=2.95, top=0.35, bottom=0.45),
            datetime_format="%b %d" if periyot == "1d" else "%d.%m %H:%M",
            ylabel="",
            ylabel_lower="",
            hlines=dict(
                hlines=hlines_vals,
                colors=hlines_colors,
                linestyle=["--", "--", "-."][: len(hlines_vals)],
                linewidths=[1.5, 1.5, 1.3][: len(hlines_vals)],
            ),
            returnfig=True,
            tight_layout=False,
        )
        if alines_list:
            plot_kwargs["alines"] = dict(alines=alines_list, colors=alines_colors, linewidths=2.0)

        fig, axes = mpf.plot(cizim_df, **plot_kwargs)

        # Son mumdan saga dogru 4 mum bosluk birak ve Y ekseni fiyatlarini sag kenarda net goster
        n_bars = len(cizim_df)
        for ax_p in axes:
            ax_p.set_xlim(-1, n_bars + 4)
            ax_p.yaxis.tick_right()
            ax_p.yaxis.set_label_position("right")
            ax_p.tick_params(axis="y", left=False, labelleft=False, right=True, labelright=True, colors="#e2e8f0", labelsize=8.8, pad=4)

        ax_fiyat = axes[0]
        ax_fiyat.text(
            0.48, 0.48, "MSNGR", transform=ax_fiyat.transAxes,
            fontsize=54, color="#ffffff", alpha=0.055, fontweight="bold",
            ha="center", va="center", rotation=18
        )
        if rsi_deger is not None:
            axes[4].text(0.01, 0.82, f"RSI(14): {rsi_deger}", transform=axes[4].transAxes, color="#cbd5e1", fontsize=8.5, fontweight="bold")

        # Fiyat ekseni rakamlarinin hemen sagina ust uste binmeyen renkli etiket kutucuklari
        sag_x = n_bars + 11.5
        ham_etiketler = [
            (hedef_f, f" HEDEF: {hedef_f:.2f} ", "#00e676", "#06210f"),
            (stop_f, f" STOP: {stop_f:.2f} ", "#ff5252", "#2b0909"),
            (fiyat_son, f" FİYAT: {fiyat_son:.2f} ", "#ffffff", "#1e293b"),
        ]
        if boyun is not None and float(boyun) > 0 and abs(boyun_f - fiyat_son) / max(fiyat_son, 1e-9) > 0.008:
            ham_etiketler.append((boyun_f, f" KIRILIM: {boyun_f:.2f} ", "#facc15", "#292105"))

        ham_etiketler.sort(key=lambda x: x[0])
        y_min, y_max = ax_fiyat.get_ylim()
        min_aralik = (y_max - y_min) * 0.052
        yerlesmis_y = []
        for y_val, metin, renk, arka in ham_etiketler:
            cizim_y = y_val
            for prev_y in yerlesmis_y:
                if abs(cizim_y - prev_y) < min_aralik:
                    cizim_y = prev_y + min_aralik
            yerlesmis_y.append(cizim_y)
            ax_fiyat.text(
                sag_x, cizim_y, metin,
                color=renk, fontsize=7.6, fontweight="bold",
                va="center", ha="left", clip_on=False,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=arka, edgecolor=renk, lw=0.9, alpha=0.95),
            )

        # Ust Baslik Cubugu
        fig.text(
            0.010, 0.955,
            f"{sembol}  |  {PERIYOT_ETIKET.get(periyot, periyot)}  |  {baslik} ({yon_metin}) • {durum_etiket or 'AKTİF'}",
            color="#ffffff", fontsize=10.2, fontweight="bold", va="center"
        )
        fig.text(
            0.735, 0.955,
            "[1 SAAT / 4 SAAT / GÜNLÜK] BOT",
            color="#38bdf8", fontsize=8.8, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#131c2e", edgecolor="#38bdf8", lw=1.0)
        )

        # EN SAG PANEL: SADECE "SİNYAL KARTI" BASLIKLI BILGI KARTI
        ax_card = fig.add_axes([0.750, 0.08, 0.240, 0.83])
        ax_card.set_facecolor("#0f172a")
        ax_card.set_xlim(0, 100)
        ax_card.set_ylim(0, 100)
        ax_card.set_xticks([])
        ax_card.set_yticks([])
        for sp in ax_card.spines.values():
            sp.set_edgecolor("#1e293b")
            sp.set_linewidth(1.5)

        ax_card.text(5, 95.5, "[ ~ ] SİNYAL KARTI", color="#e2e8f0", fontsize=10.5, fontweight="bold", va="center")
        ax_card.text(
            95, 95.5, f"★ {skor}/10", color="#00e676", fontsize=9.8, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#06281e", edgecolor="#00e676", lw=1.0)
        )

        ax_card.add_patch(patches.FancyBboxPatch((4, 82), 92, 9.5, boxstyle="round,pad=0.4", facecolor="#1e293b", edgecolor="#334155", lw=1.0))
        ax_card.text(8, 86.8, f"{fiyat_son:.2f} TL", color="#ffffff", fontsize=15.5, fontweight="bold", va="center")
        deg_renk = "#00e676" if gun_degisim >= 0 else "#ff5252"
        deg_arka = "#06281e" if gun_degisim >= 0 else "#3b0d11"
        ax_card.text(
            92, 86.8, f"%{gun_degisim:+.2f}", color=deg_renk, fontsize=9.5, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=deg_arka, edgecolor=deg_renk, lw=0.9)
        )

        ax_card.text(5, 76.5, "Durum:", color="#94a3b8", fontsize=9.2, va="center")
        ax_card.text(
            95, 76.5, f"⚡ {durum_etiket or 'AKTİF'}", color="#00e676", fontsize=8.8, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#06281e", edgecolor="#00e676", lw=0.8)
        )
        ax_card.text(5, 70.5, "Formasyon:", color="#94a3b8", fontsize=9.2, va="center")
        ax_card.text(95, 70.5, f"{baslik} ({yon_metin})", color="#38bdf8", fontsize=9.5, fontweight="bold", ha="right", va="center")

        ax_card.text(50, 61.5, f"Giriş: {fiyat_son:.2f}", color="#e2e8f0", fontsize=8.8, fontweight="bold", ha="center", va="center")
        ax_card.plot([6, 94], [58.0, 58.0], color="#334155", lw=4.5, solid_capstyle="round")
        ax_card.plot([6, 50], [58.0, 58.0], color="#ff5252", lw=4.5, solid_capstyle="round")
        ax_card.plot([50, 94], [58.0, 58.0], color="#00e676", lw=4.5, solid_capstyle="round")
        ax_card.scatter([50], [58.0], color="#ffffff", s=45, zorder=5)
        ax_card.text(6, 53.5, f"Stop: {stop_f:.2f}", color="#ff5252", fontsize=8.5, fontweight="bold", ha="left", va="center")
        ax_card.text(94, 53.5, f"Hedef: {hedef_f:.2f}", color="#00e676", fontsize=8.5, fontweight="bold", ha="right", va="center")

        ax_card.text(5, 44.5, "Kırılım:", color="#94a3b8", fontsize=9.2, va="center")
        ax_card.text(95, 44.5, f"{boyun_f:.2f} TL", color="#ffffff", fontsize=9.8, fontweight="bold", ha="right", va="center")

        ax_card.text(5, 38.0, f"1. Hedef (R/R {rr_oran}):", color="#94a3b8", fontsize=9.2, va="center")
        
        ax_card.text(95, 38.0, f"{hedef_f:.2f} TL (%{hedef_pct:+.2f})", color="#00e676", fontsize=9.6, fontweight="bold", ha="right", va="center")

        ax_card.text(5, 31.5, "Stop-Loss:", color="#94a3b8", fontsize=9.2, va="center")
        ax_card.text(95, 31.5, f"{stop_f:.2f} TL (%{stop_pct:+.2f})", color="#ff5252", fontsize=9.6, fontweight="bold", ha="right", va="center")

        if yon_metin == "ASAGI":
            ax_card.text(50, 26.8, "⚠️ Elinizde varsa pozisyon kapat ", color="#facc15", fontsize=7.5, fontweight="bold", ha="center", va="center")

        mini_kutular = [
            (4, 15, "RİSK / ÖDÜL (R/R)", f"{rr_oran}", "#facc15"),
            (51, 15, "HACİM ARTIŞI", f"{hacim_orani if hacim_orani else '-'}x", "#38bdf8"),
            (4, 4, "RSI (14)", f"{rsi_deger if rsi_deger else '-'}", "#e2e8f0"),
            (51, 4, "F/K  |  PD/DD", f"{fk_str} | {pddd_str}", "#cbd5e1"),
        ]
        for mx, my, m_baslik, m_val, m_renk in mini_kutular:
            ax_card.add_patch(patches.FancyBboxPatch((mx, my), 45, 9.5, boxstyle="round,pad=0.3", facecolor="#131c2e", edgecolor="#263349", lw=0.9))
            ax_card.text(mx + 3, my + 6.8, m_baslik, color="#94a3b8", fontsize=7.6, fontweight="bold", va="center")
            ax_card.text(mx + 3, my + 2.6, m_val, color=m_renk, fontsize=10.2, fontweight="bold", va="center")

        ax_card.text(50, 1.3, f"{tr_simdi().strftime('%d.%m.%Y %H:%M')}", color="#64748b", fontsize=7.8, ha="center", va="center")

        fig.savefig(dosya, dpi=150, facecolor="#0b0f17")
        return os.path.exists(dosya)
    except Exception as e:
        print(f"[GRAFIK-HATA] {sembol}: {e}", flush=True)
        return False
    finally:
            if fig is not None:
                plt.close(fig)

            # ax_card.text(5, 44.5, "Kırılım Eşiği:", color="#94a3b8", fontsize=9.2, va="center")
            # ax_card.text(95, 44.5, f"{boyun_f:.2f} TL", color="#ffffff", fontsize=9.8, fontweight="bold", ha="right", va="center")

            # ax_card.text(5, 38.0, f"1. Hedef (R/R {rr_oran}):", color="#94a3b8", fontsize=9.2, va="center")
            # ax_card.text(95, 38.0, f"{hedef_f:.2f} TL (%{hedef_pct:+.2f})", color="#00e676", fontsize=9.6, fontweight="bold", ha="right", va="center")

        
# ==================== SABAH BÜLTENİ (2 AYRI GÖRSEL) + AÇILIŞ YOL HARİTASI ====================
def sabah_iki_gorsel_olustur(aktifler, kuresel, kap_listesi, tedbirli_sayisi):
    tarih_str = tr_simdi().strftime("%d.%m.%Y")
    fig1 = None
    try:
        fig1, ax = plt.subplots(figsize=(13, 8.2), dpi=160)
        fig1.patch.set_facecolor("#0b0f17")
        ax.set_facecolor("#0b0f17")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

        ax.add_patch(patches.FancyBboxPatch((2, 88), 96, 9.5, boxstyle="round,pad=0.6", facecolor="#131c2e", edgecolor="#00e5ff", lw=1.6))
        ax.text(50, 93.8, f"MSNGR BORSADA GÜNE BAŞLARKEN — KÜRESEL PİYASALAR ({tarih_str})", color="#ffffff", fontsize=14, fontweight="bold", ha="center", va="center")
        ax.text(50, 89.8, "Döviz • Altın • Petrol • ABD Endeksleri • Korku Endeksi (VIX)", color="#7dd3fc", fontsize=9.8, ha="center", va="center")

        kart_sirasi = ["USD/TRY", "EUR/TRY", "GRAM ALTIN", "ONS ALTIN", "BRENT", "S&P 500", "NASDAQ", "VIX"]
        for i, k_ad in enumerate(kart_sirasi):
            col = i % 4
            row = i // 4
            x = 2.5 + col * 24.2
            y = 67.0 - row * 17.5
            fiyat_s, deg_v = kuresel.get(k_ad, ("-", 0.0))
            renk = "#00e676" if deg_v > 0 else ("#ff5252" if deg_v < 0 else "#94a3b8")
            if k_ad == "VIX":
                renk = "#ff5252" if deg_v > 0 else "#00e676"
            ax.add_patch(patches.FancyBboxPatch((x, y), 22.4, 14.5, boxstyle="round,pad=0.5", facecolor="#111827", edgecolor="#2a3548", lw=1.2))
            ax.text(x + 11.2, y + 11.3, k_ad, color="#93c5fd", fontsize=9.8, fontweight="bold", ha="center", va="center")
            ax.text(x + 11.2, y + 6.5, fiyat_s, color="#ffffff", fontsize=12.5, fontweight="bold", ha="center", va="center")
            deg_metin = f"%{deg_v:+.2f}" if fiyat_s != "-" else "Veri Bekleniyor"
            ax.text(x + 11.2, y + 2.3, deg_metin, color=renk, fontsize=9.5, fontweight="bold", ha="center", va="center")

        try:
            vix_val = float(str(kuresel.get("VIX", ("0", 0))[0]).replace(",", ""))
        except Exception:
            vix_val = 0.0
        sp_deg = kuresel.get("S&P 500", ("-", 0.0))[1]
        if vix_val >= 22 or sp_deg <= -1.0:
            yorum = "KÜRESEL RİSK İŞTAHI TEMKİNLİ: ABD endeksleri zayıf / VIX yüksek. Açılışta temkinli olunmalı."
            y_renk = "#ff5252"
        elif sp_deg >= 0.4:
            yorum = "KÜRESEL RİSK İŞTAHI POZİTİF: ABD vadeli/kapanışları alıcılı, BIST açılışı için destekleyici görünüm."
            y_renk = "#00e676"
        else:
            yorum = "KÜRESEL PİYASALAR DENGELİ: Kur ve emtia yatay-kontrollü; hisse bazlı seçici hareket beklenir."
            y_renk = "#facc15"

        ax.add_patch(patches.FancyBboxPatch((2, 33.5), 96, 11.5, boxstyle="round,pad=0.5", facecolor="#131c2e", edgecolor=y_renk, lw=1.3))
        ax.text(50, 41.2, "SABAH MAKRO & PİYASA DEĞERLENDİRMESİ", color="#ffffff", fontsize=10.5, fontweight="bold", ha="center", va="center")
        ax.text(50, 36.5, yorum, color=y_renk, fontsize=9.8, fontweight="bold", ha="center", va="center")

        ax.add_patch(patches.FancyBboxPatch((2, 6), 96, 24.5, boxstyle="round,pad=0.5", facecolor="#111827", edgecolor="#334155", lw=1.2))
        ax.text(4, 27.5, f"AKTİF TAKİP PORTFÖYÜ: {len(aktifler)} Sinyal  |  VBTS/Tedbirli Hariç Tutulan: {tedbirli_sayisi} Hisse", color="#38bdf8", fontsize=10.2, fontweight="bold", va="center")
        if aktifler:
            for idx, (uid, k) in enumerate(list(aktifler.items())[:5]):
                y_s = 23.0 - idx * 3.8
                satir = f"• #{k['sembol']} [{PERIYOT_KISA.get(k['periyot'], k['periyot'])}]  {k['formasyon']}   |   Giriş: {k['giris_fiyat']}   |   Hedef: {k['hedef']}   |   Stop: {k['stop']}"
                ax.text(4.5, y_s, satir, color="#e2e8f0", fontsize=9.2, va="center")
        else:
            ax.text(4.5, 18.0, "• Güncel aktif formasyon sinyali bulunmuyor; yeni seans kırılımları taranacak.", color="#cbd5e1", fontsize=9.8, va="center")

        fig1.savefig(SABAH_GORSEL_1, dpi=160, facecolor="#0b0f17", bbox_inches="tight")
    except Exception as e:
        print(f"[SABAH-GORSEL1-HATA] {e}", flush=True)
    finally:
        if fig1 is not None:
            plt.close(fig1)

    fig2 = None
    try:
        fig2, ax = plt.subplots(figsize=(13, 8.2), dpi=160)
        fig2.patch.set_facecolor("#0b0f17")
        ax.set_facecolor("#0b0f17")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

        ax.add_patch(patches.FancyBboxPatch((2, 88), 96, 9.5, boxstyle="round,pad=0.6", facecolor="#131c2e", edgecolor="#facc15", lw=1.6))
        ax.text(50, 93.8, f"MSNGR KAP HABER AKIŞI & ÖNEMLİ ŞİRKET BİLDİRİMLERİ ({tarih_str})", color="#ffffff", fontsize=14, fontweight="bold", ha="center", va="center")
        ax.text(50, 89.8, "Yeni İş İlişkileri (Yıllık Satışa Oranı) • Sermaye / Temettü • Pay Alım Bildirimleri", color="#fde047", fontsize=9.8, ha="center", va="center")

        if kap_listesi:
            for i, h in enumerate(kap_listesi[:7]):
                y_k = 77.0 - i * 10.2
                ax.add_patch(patches.FancyBboxPatch((2.5, y_k), 95, 8.6, boxstyle="round,pad=0.4", facecolor="#111827", edgecolor="#2a3548", lw=1.1))
                ax.text(4.2, y_k + 5.7, f"#{h['sembol']}  —  {h['tur']}", color="#38bdf8", fontsize=10.2, fontweight="bold", va="center")
                if h.get("oran"):
                    ax.text(95.5, y_k + 5.7, h["oran"], color="#00e676", fontsize=10.0, fontweight="bold", ha="right", va="center")
                ax.text(4.2, y_k + 2.2, h["baslik"], color="#e2e8f0", fontsize=9.0, va="center")
        else:
            ax.add_patch(patches.FancyBboxPatch((4, 42), 92, 22, boxstyle="round,pad=0.6", facecolor="#111827", edgecolor="#334155", lw=1.2))
            ax.text(50, 55, "Seans öncesi öne çıkan yeni iş ilişkisi / sermaye KAP bildirimi bulunmadı.", color="#e2e8f0", fontsize=11.5, fontweight="bold", ha="center", va="center")
            ax.text(50, 48, "Gün içinde düşecek yeni KAP bildirimleri ve teknik kırılımlar anlık takip edilecektir.", color="#94a3b8", fontsize=9.8, ha="center", va="center")

        ax.text(50, 3.0, "MSNGR Analiz PRO  |  Otomatik KAP & Temel/Teknik Tarama Sistemi", color="#64748b", fontsize=8.8, ha="center", va="center")
        fig2.savefig(SABAH_GORSEL_2, dpi=160, facecolor="#0b0f17", bbox_inches="tight")
    except Exception as e:
        print(f"[SABAH-GORSEL2-HATA] {e}", flush=True)
    finally:
        if fig2 is not None:
            plt.close(fig2)

    return os.path.exists(SABAH_GORSEL_1) and os.path.exists(SABAH_GORSEL_2)

def acilis_yol_haritasi_gorsel_olustur(aktifler, veri_onbellek):
    tarih_str = tr_simdi().strftime("%d.%m.%Y")
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(13, 8.0), dpi=160)
        fig.patch.set_facecolor("#0b0f17")
        ax.set_facecolor("#0b0f17")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

        ax.add_patch(patches.FancyBboxPatch((2, 88), 96, 9.5, boxstyle="round,pad=0.6", facecolor="#131c2e", edgecolor="#00e676", lw=1.6))
        ax.text(50, 93.8, f"MSNGR SEANS AÇILIŞ & GÜN İÇİ YOL HARİTASI ({tarih_str})", color="#ffffff", fontsize=14, fontweight="bold", ha="center", va="center")
        ax.text(50, 89.8, "XU100 & XU030 Kritik Destek/Direnç Eşikleri  •  Aktif Formasyonların Açılış Durumu", color="#86efac", fontsize=9.8, ha="center", va="center")

        for i, endeks in enumerate(["XU100", "XU030"]):
            x = 2.5 + i * 48.5
            df_e = veri_onbellek.get((endeks, "1d"))
            if df_e is not None and len(df_e) >= 20:
                son = float(df_e["Close"].iloc[-1])
                d1 = round(float(df_e["Low"].tail(10).min()), 2)
                r1 = round(float(df_e["High"].tail(10).max()), 2)
                ema20_e = round(float(df_e["Close"].ewm(span=20, adjust=False).mean().iloc[-1]), 2)
            else:
                son, d1, r1, ema20_e = 0.0, 0.0, 0.0, 0.0
            ax.add_patch(patches.FancyBboxPatch((x, 66), 46.5, 19.5, boxstyle="round,pad=0.5", facecolor="#111827", edgecolor="#2a3548", lw=1.2))
            ax.text(x + 2.5, 81.8, f"{endeks} GÜNLÜK YOL HARİTASI", color="#38bdf8", fontsize=11, fontweight="bold", va="center")
            ax.text(x + 2.5, 76.5, f"Son Seviye: {son:,.2f}   |   EMA(20) Pivot: {ema20_e:,.2f}", color="#ffffff", fontsize=9.8, fontweight="bold", va="center")
            ax.text(x + 2.5, 71.0, f"Destek Bölgesi: {d1:,.2f}   |   Direnç Bölgesi: {r1:,.2f}", color="#fde047", fontsize=9.5, fontweight="bold", va="center")

        ax.add_patch(patches.FancyBboxPatch((2, 6), 96, 57, boxstyle="round,pad=0.5", facecolor="#111827", edgecolor="#334155", lw=1.2))
        ax.text(4, 59.5, f"AKTİF TAKİPTE OLAN FORMASYONLARIN SEANS AÇILIŞ KARNESİ ({len(aktifler)} Adet)", color="#38bdf8", fontsize=10.8, fontweight="bold", va="center")

        if aktifler:
            for idx, (uid, k) in enumerate(list(aktifler.items())[:9]):
                y_s = 53.5 - idx * 5.2
                sem = k["sembol"]
                df_g = veri_onbellek.get((sem, k["periyot"]))
                guncel = float(df_g["Close"].iloc[-1]) if (df_g is not None and not df_g.empty) else float(k["giris_fiyat"])
                giris = float(k["giris_fiyat"])
                fark_pct = ((guncel - giris) / giris * 100.0) if giris > 0 else 0.0
                renk_p = "#00e676" if fark_pct >= 0 else "#ff5252"
                satir = (
                    f"• #{sem} [{PERIYOT_KISA.get(k['periyot'], k['periyot'])}]  {k['formasyon']}   |   "
                    f"Giriş: {giris:.2f} -> Güncel: {guncel:.2f} (%{fark_pct:+.2f})   |   "
                    f"Hedef: {k['hedef']}  |  Stop: {k['stop']}"
                )
                ax.text(4.2, y_s, satir, color=renk_p, fontsize=9.2, fontweight="bold", va="center")
        else:
            ax.text(4.2, 36.0, "• Açılışta aktif takip listesinde bekleyen formasyon bulunmuyor; gün içi kırılımlar izlenecek.", color="#cbd5e1", fontsize=10.0, va="center")

        fig.savefig(ACILIS_GORSEL, dpi=160, facecolor="#0b0f17", bbox_inches="tight")
        return os.path.exists(ACILIS_GORSEL)
    except Exception as e:
        print(f"[ACILIS-GORSEL-HATA] {e}", flush=True)
        return False
    finally:
        if fig is not None:
            plt.close(fig)

# ==================== ARŞİV & PERİYODİK PERFORMANS KARNESİ ====================
def arsiv_ekle(sembol, periyot, formasyon, giris_fiyat, cikis_fiyat, durum):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    bugun = tr_simdi().strftime("%Y-%m-%d")
    g = float(giris_fiyat)
    c = float(cikis_fiyat)
    getiri_pct = round(((c - g) / g * 100.0), 2) if g > 0 else 0.0
    arsiv.append({
        "tarih": bugun,
        "sembol": sembol,
        "periyot": periyot,
        "formasyon": formasyon,
        "giris": g,
        "cikis": c,
        "getiri_pct": getiri_pct,
        "durum": durum,
    })
    json_kaydet(ARSIV_DOSYASI, arsiv)

# ==================== TELEGRAM GÖNDERİM FONKSİYONLARI ====================
def telegram_mesaj(metin, topic_id=None):
    if not TOKEN or not CHAT_ID:
        return False
    hedef_topic = BIST_KONU_ID if topic_id is None else topic_id
    try:
        host = "api." + "telegram.org"
        url = f"https://{host}/bot{TOKEN}/sendMessage"
        payload = {"chat_id": CHAT_ID, "text": metin, "parse_mode": "Markdown"}
        if hedef_topic:
            payload["message_thread_id"] = hedef_topic
        r = requests.post(url, json=payload, timeout=20)
        return r.ok
    except Exception as e:
        print(f"[TG-MSG-HATA] {e}", flush=True)
        return False

def taramalar_sekmesine_gonder(metin):
    if len(metin) <= 3900:
        return telegram_mesaj(metin, topic_id=TARAMALAR_KONU_ID)
    parcalar, mevcut = [], ""
    for satir in metin.split("\n"):
        if len(mevcut) + len(satir) + 2 > 3800:
            parcalar.append(mevcut)
            mevcut = satir
        else:
            mevcut = f"{mevcut}\n{satir}" if mevcut else satir
    if mevcut:
        parcalar.append(mevcut)
    ok = True
    for p in parcalar:
        ok = telegram_mesaj(p, topic_id=TARAMALAR_KONU_ID) and ok
    return ok

def telegram_foto(dosya, baslik, topic_id=None):
    if not TOKEN or not CHAT_ID or not os.path.exists(dosya):
        return False
    hedef_topic = BIST_KONU_ID if topic_id is None else topic_id
    try:
        host = "api." + "telegram.org"
        url = f"https://{host}/bot{TOKEN}/sendPhoto"
        data = {"chat_id": CHAT_ID, "caption": baslik, "parse_mode": "Markdown"}
        if hedef_topic:
            data["message_thread_id"] = hedef_topic
        with open(dosya, "rb") as f:
            r = requests.post(url, data=data, files={"photo": f}, timeout=30)
        return r.ok
    except Exception as e:
        print(f"[TG-FOTO-HATA] {e}", flush=True)
        return False

# ==================== GÜN SONU İKİ AYRI KARNE GÖRSELİ (DİNAMİK & EXCEL'SİZ) ====================
FORMASYON_KISALTMA = {
    "Yükselen Üçgen": "Y.Üçgen",
    "Alçalan Üçgen": "A.Üçgen",
    "Simetrik Üçgen": "S.Üçgen",
    "Alçalan Kama": "A.Kama",
    "Yükselen Kama": "Y.Kama",
    "Düşen Trend Kırılımı": "D.Kırılım",
    "İkili Dip": "2'li Dip",
    "İkili Tepe": "2'li Tepe",
    "Fincan Kulp": "F.Kulp",
    "Ters Fincan Kulp": "T.F.Kulp",
    "TOBO": "TOBO",
    "OBO": "OBO",
    "Fib Dip Bölgesi AL": "Fib Dip",
    "Fib Golden Zone AL": "Fib GZ",
    "Fib Ayna AL": "Fib Ayna",
    "Fib Tepe Reddi": "Fib Tepe",
}

STRATEJI_KISALTMA = {
    "TREND RADAR": "T.Radar",
    "HACİMLİ TREND BAŞLANGICI": "H.Trend Başl",
    "DÜŞEN TREND KIRILIMI": "D.Kırılım",
    "DİNAMİK TREND TAKİP": "D.Takip",
    "SEANS İÇİ MOMENTUM": "S.İçi Mom",
    "YÜKSEK HACİMLİ RALLİ": "Y.Hacim",
    "AŞIRI SATIM DİP TEPKİSİ": "Dip Tepki",
    "RSI POZİTİF UYUMSUZLUK": "Poz. Uyum",
    "ZİRVE KIRILIM ADAYI (52H)": "52H Zirve",
    "ALTIN KESİŞİM & EMA21": "A.Kesişim",
    "ULTRA KOMPOZİT SKOR": "U.Kompozit",
}

PERIYOT_KISALTMA = {"1h": "1S", "4h": "4S", "1d": "G"}

def _son_gun_ohlc_getir(sembol):
    try:
        df = veri_cek(sembol, "1d", deneme=1, tail_limit=5)
        if df is not None and not df.empty:
            son = float(df["Close"].iloc[-1])
            onc = float(df["Close"].iloc[-2]) if len(df) >= 2 else son
            yuksek = float(df["High"].iloc[-1])
            dusuk = float(df["Low"].iloc[-1])
            deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
            return son, yuksek, dusuk, round(deg, 2)
    except Exception:
        pass
    return None, None, None, 0.0

def _piyasa_bar_ve_kutu_ciz(ax, fig_h, baslik_metni, piyasa_verileri, ozet_kutular):
    ax.set_facecolor("#0b0f17")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    y_top = fig_h - 0.85
    rect_hdr = patches.FancyBboxPatch((1.5, y_top), 97, 0.65, boxstyle="round,pad=0.05,rounding_size=0.15",
                                      facecolor="#0f172a", edgecolor="#06b6d4", linewidth=1.4)
    ax.add_patch(rect_hdr)
    ax.text(3.0, y_top + 0.32, baslik_metni, color="#38bdf8", fontsize=13.5, fontweight="bold", va="center")
    zaman_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    ax.text(97.0, y_top + 0.32, zaman_str, color="#cbd5e1", fontsize=11.5, fontweight="bold", va="center", ha="right")

    y_mkt = y_top - 0.85
    kutu_w = 23.1
    for i, (etiket, (fiyat_s, deg)) in enumerate(piyasa_verileri):
        x0 = 1.5 + i * (kutu_w + 1.53)
        renk_kenar = "#10b981" if deg >= 0 else "#ef4444"
        renk_yazi = "#34d399" if deg >= 0 else "#f87171"
        isaret = "+" if deg >= 0 else ""
        r_mkt = patches.FancyBboxPatch((x0, y_mkt), kutu_w, 0.62, boxstyle="round,pad=0.04,rounding_size=0.12",
                                       facecolor="#111827", edgecolor=renk_kenar, linewidth=1.2)
        ax.add_patch(r_mkt)
        ax.text(x0 + kutu_w / 2, y_mkt + 0.31, f"{etiket}: {fiyat_s} (%{isaret}{deg:.2f})",
                color=renk_yazi, fontsize=11.0, fontweight="bold", va="center", ha="center")

    y_sum = y_mkt - 0.82
    for i, (metin, bg_c, edge_c) in enumerate(ozet_kutular):
        x0 = 1.5 + i * (kutu_w + 1.53)
        r_sum = patches.FancyBboxPatch((x0, y_sum), kutu_w, 0.60, boxstyle="round,pad=0.04,rounding_size=0.12",
                                       facecolor=bg_c, edgecolor=edge_c, linewidth=1.3)
        ax.add_patch(r_sum)
        ax.text(x0 + kutu_w / 2, y_sum + 0.30, metin, color="#ffffff", fontsize=11.2, fontweight="bold", va="center", ha="center")

    return y_sum - 0.25

def _piyasa_listesi_hazirla():
    kuresel = kuresel_ve_kur_bilgisi_al()
    piyasa_list = []
    for endeks in ("XU100", "XU030"):
        son, _, _, deg = _son_gun_ohlc_getir(endeks)
        piyasa_list.append((endeks, (f"{son:,.2f}" if son else "-", deg)))
    piyasa_list.append(("GRAM ALTIN", kuresel.get("GRAM ALTIN", ("-", 0.0))))
    piyasa_list.append(("USD/TRY", kuresel.get("USD/TRY", ("-", 0.0))))
    return piyasa_list

def _formasyon_aksam_karnesi_ciz(aktifler, piyasa_list, dosya_adi):
    sutun1_map, sutun2_map, sutun3_map, sutun4_map = {}, {}, {}, {}
    karda_say, hedef_yakin_say, iz_suren_say = 0, 0, 0
    fiyat_cache = {}

    kayitlar = list(aktifler.values()) if isinstance(aktifler, dict) else list(aktifler)

    def _en_iyiyi_tut(hedef_sozluk, obj):
        mevcut = hedef_sozluk.get(obj["sem"])
        if mevcut is None or obj["kz"] > mevcut["kz"]:
            hedef_sozluk[obj["sem"]] = obj
            
    # Sadece YUKARI yonlu BIST hisselerini filtrele (Short ve Endeksleri cikar)
    filtreli_kayitlar = [
        item for item in kayitlar
        if item.get("sembol", "") not in ENDEKSLER and item.get("yon", "YUKARI") == "YUKARI"
    ]

    for item in filtreli_kayitlar:
  
        sem = item.get("sembol", "")
        per = PERIYOT_KISALTMA.get(item.get("periyot", "1d"), "G")
        frm_raw = item.get("formasyon", "")
        frm = FORMASYON_KISALTMA.get(frm_raw, frm_raw[:10])
        giris = float(item.get("giris_fiyat") or item.get("giris") or 0)
        hedef = float(item.get("hedef") or 0)
        yon = item.get("yon", "YUKARI")

        if sem not in fiyat_cache:
            fiyat_cache[sem] = _son_gun_ohlc_getir(sem)
        son, _, _, _ = fiyat_cache[sem]
        guncel = son if son else float(item.get("son_fiyat") or giris)

        if giris > 0:
            kz = ((guncel - giris) / giris * 100.0) if yon == "YUKARI" else ((giris - guncel) / giris * 100.0)
        else:
            kz = 0.0

        if kz > 0:
            karda_say += 1

        # 1. Hedefe ulasmis veya iz suren stop aktiflesmis mi kontrolu
        hedef_gecti = bool(item.get("hedef1_gecti") or item.get("iz_suren_aktif") or item.get("trailing_active"))
        if not hedef_gecti and hedef > 0 and guncel > 0:
            if (yon == "YUKARI" and guncel >= hedef) or (yon != "YUKARI" and guncel <= hedef):
                hedef_gecti = True

        if not hedef_gecti and hedef > 0 and guncel > 0 and abs(hedef - guncel) / guncel <= 0.025:
            hedef_yakin_say += 1

        satir_obj = {"sem": sem, "per": per, "frm": frm, "yon": yon, "kz": round(kz, 2), "etiket": ""}

        # 4. Sutuna (Hedef & Iz Suren Stop) gecenler 1-2-3. sutunlardan cikarilir
        if hedef_gecti:
            iz_suren_say += 1
            _en_iyiyi_tut(sutun4_map, satir_obj)
        else:
            if any(k in frm_raw for k in ("Üçgen", "Kama", "Kırılım")):
                _en_iyiyi_tut(sutun1_map, satir_obj)
            elif any(k in frm_raw for k in ("TOBO", "OBO", "İkili", "Fincan")):
                _en_iyiyi_tut(sutun2_map, satir_obj)
            else:
                _en_iyiyi_tut(sutun3_map, satir_obj)

    # 4. sutunda yer alan bir hissenin baska periyodu 1-2-3. sutunlarda kaldiysa temizle
    for sem_4 in sutun4_map.keys():
        sutun1_map.pop(sem_4, None)
        sutun2_map.pop(sem_4, None)
        sutun3_map.pop(sem_4, None)

    sutun1 = sorted(sutun1_map.values(), key=lambda x: x["kz"], reverse=True)
    sutun2 = sorted(sutun2_map.values(), key=lambda x: x["kz"], reverse=True)
    sutun3 = sorted(sutun3_map.values(), key=lambda x: x["kz"], reverse=True)
    sutun4 = sorted(sutun4_map.values(), key=lambda x: x["kz"], reverse=True)

    # 5. Sutun: Sadece BUGUN kapanan islemler (Ertesi sabah otomatik sifirlanir)
    bugun_str = tr_simdi().strftime("%Y-%m-%d")
    arsiv_tum = json_yukle(ARSIV_DOSYASI, [])
    sutun5 = []
    for k in arsiv_tum:
        if str(k.get("tarih", "")).startswith(bugun_str):
            kz_k = round(float(k.get("getiri_pct", 0)), 2)
            frm_k_raw = k.get("formasyon", "")
            frm_k = FORMASYON_KISALTMA.get(frm_k_raw, frm_k_raw[:9])
            per_k = PERIYOT_KISALTMA.get(k.get("periyot", "1d"), "G")
            etiket_k = "HDF" if (k.get("durum") == "HEDEF" or kz_k > 0) else "STP"
            sutun5.append({
                "sem": k.get("sembol", ""),
                "per": per_k,
                "frm": frm_k,
                "yon": "YUKARI" if kz_k >= 0 else "ASAGI",
                "kz": kz_k,
                "etiket": etiket_k,
            })
    sutun5.sort(key=lambda x: x["kz"], reverse=True)

    max_satir = max(len(sutun1), len(sutun2), len(sutun3), len(sutun4), len(sutun5), 6)
    satir_h = 0.36
    fig_h = max(7.8, 3.65 + max_satir * satir_h)

    fig, ax = plt.subplots(figsize=(18.5, fig_h), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    ozetler = [
        (f"AKTİF FORMASYON: {len(filtreli_kayitlar)}", "#1e3a8a", "#3b82f6"),
        (f"KÂRDA OLAN: {karda_say}", "#065f46", "#10b981"),
        (f"1. HEDEFE YAKIN: {hedef_yakin_say}", "#78350f", "#f59e0b"),
        (f"İZ SÜREN / BUGÜN KAPANAN: {len(sutun4)} / {len(sutun5)}", "#4c1d95", "#8b5cf6"),
    ]
    y_grid_top = _piyasa_bar_ve_kutu_ciz(
        ax, fig_h, "MSNGR PRO • BIST AKŞAM PİYASA & PORTFÖY ÖZETİ (18:15) — FORMASYON KARNESİ", piyasa_list, ozetler
    )

    kolonlar = [
        (f"1. ÜÇGEN & KAMA ({len(sutun1)})", sutun1, "#1e3a8a", "#3b82f6"),
        (f"2. TOBO, 2'Lİ DİP & KUPA ({len(sutun2)})", sutun2, "#4c1d95", "#8b5cf6"),
        (f"3. FİBONACCİ BÖLGESİ ({len(sutun3)})", sutun3, "#115e59", "#14b8a6"),
        (f"4. HEDEF & İZ SÜREN ({len(sutun4)})", sutun4, "#78350f", "#f59e0b"),
        (f"5. BUGÜN KAPANAN ({len(sutun5)})", sutun5, "#831843", "#ec4899"),
    ]

    kutu_w = 18.4
    bosluk_w = 1.25
    kutu_h = max_satir * satir_h + 0.95
    y_box_bottom = y_grid_top - kutu_h

    for idx, (k_baslik, liste, hdr_bg, border_c) in enumerate(kolonlar):
        x0 = 1.5 + idx * (kutu_w + bosluk_w)
        r_col = patches.FancyBboxPatch((x0, y_box_bottom), kutu_w, kutu_h, boxstyle="round,pad=0.03,rounding_size=0.15",
                                       facecolor="#0f172a", edgecolor=border_c, linewidth=1.3)
        ax.add_patch(r_col)

        r_kh = patches.FancyBboxPatch((x0, y_grid_top - 0.50), kutu_w, 0.50, boxstyle="round,pad=0.02,rounding_size=0.12",
                                      facecolor=hdr_bg, edgecolor=border_c, linewidth=1.0)
        ax.add_patch(r_kh)
        ax.text(x0 + kutu_w / 2, y_grid_top - 0.25, k_baslik, color="#ffffff", fontsize=9.8, fontweight="bold", va="center", ha="center")

        for r_i, it in enumerate(liste):
            ry = y_grid_top - 0.76 - r_i * satir_h
            ok_simge = "▲" if it["yon"] == "YUKARI" else "▼"
            ok_renk = "#38bdf8" if it["yon"] == "YUKARI" else "#f87171"
            ax.text(x0 + 0.55, ry, ok_simge, color=ok_renk, fontsize=9.0, fontweight="bold", va="center")

            etiket_ek = f" ({it['etiket']})" if it.get("etiket") else ""
            ax.text(x0 + 1.55, ry, f"{it['sem']} [{it['per']}] {it['frm']}{etiket_ek}", color="#e2e8f0", fontsize=8.8, fontweight="bold", va="center")

            kz_v = it["kz"]
            pill_bg = "#065f46" if kz_v >= 0 else "#7f1d1d"
            pill_fg = "#34d399" if kz_v >= 0 else "#fca5a5"
            isaret = "+" if kz_v >= 0 else ""
            r_pill = patches.FancyBboxPatch((x0 + kutu_w - 4.7, ry - 0.12), 4.2, 0.24,
                                            boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=pill_bg, edgecolor="none")
            ax.add_patch(r_pill)
            ax.text(x0 + kutu_w - 2.6, ry, f"%{isaret}{kz_v:.2f}", color=pill_fg, fontsize=8.5, fontweight="bold", va="center", ha="center")

    ax.text(50, 0.24, "MSNGR PRO • BIST 100 & Yıldız/Ana Pazar Dinamik Formasyon Karnesi • Yatırım tavsiyesi değildir.",
            color="#64748b", fontsize=9.5, ha="center", va="center")
    plt.tight_layout(pad=0.2)
    plt.savefig(dosya_adi, dpi=160, facecolor="#0b0f17", bbox_inches="tight")
    plt.close(fig)

def _periyodik_istatistik_hesapla(arsiv, baslangic_tarih_str, acik_sayisi=0):
    kayitlar = [k for k in arsiv if str(k.get("tarih", "")) >= baslangic_tarih_str]
    toplam = len(kayitlar)

    # Kar ile kapananlar (Dogrudan Hedef + Iz Suren Stop karlari)
    karlilar = [k for k in kayitlar if float(k.get("getiri_pct", 0)) > 0 or k.get("durum") == "HEDEF"]
    # Zarar ile kapananlar (Stop-Loss)
    zararlilar = [k for k in kayitlar if not (float(k.get("getiri_pct", 0)) > 0 or k.get("durum") == "HEDEF")]

    karlilar.sort(key=lambda x: float(x.get("getiri_pct", 0)), reverse=True)
    zararlilar.sort(key=lambda x: float(x.get("getiri_pct", 0)))

    ort_getiri = round(sum(float(k.get("getiri_pct", 0)) for k in kayitlar) / toplam, 2) if toplam > 0 else 0.0
    kar_orani = round((len(karlilar) / toplam * 100.0), 1) if toplam > 0 else 0.0
    zarar_orani = round((len(zararlilar) / toplam * 100.0), 1) if toplam > 0 else 0.0

    return {
        "toplam": toplam,
        "basarili": len(karlilar),
        "stoplu": len(zararlilar),
        "kar_orani": kar_orani,
        "zarar_orani": zarar_orani,
        "ort_getiri": ort_getiri,
        "karlilar": karlilar,
        "zararlilar": zararlilar,
        "acik_sayisi": acik_sayisi,
    }

def periyodik_performans_gorseli_olustur(baslik_ana, alt_bilgi, istatistik):
    fig = None
    try:
        karlilar = istatistik.get("karlilar", [])
        zararlilar = istatistik.get("zararlilar", [])
        max_satir = max(len(karlilar), len(zararlilar), 5)

        satir_h = 0.36
        ust_alan = 2.75
        alt_alan = 0.55
        fig_h = max(7.2, ust_alan + max_satir * satir_h + alt_alan)

        fig, ax = plt.subplots(figsize=(16.5, fig_h), dpi=160)
        fig.patch.set_facecolor("#0b0f17")
        ax.set_facecolor("#0b0f17")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, fig_h)
        ax.axis("off")

        y_hdr = fig_h - 0.90
        ax.add_patch(patches.FancyBboxPatch((2, y_hdr), 96, 0.72, boxstyle="round,pad=0.05,rounding_size=0.15",
                                            facecolor="#131c2e", edgecolor="#00e5ff", lw=1.6))
        ax.text(50, y_hdr + 0.48, baslik_ana, color="#ffffff", fontsize=14, fontweight="bold", ha="center", va="center")
        ax.text(50, y_hdr + 0.18, alt_bilgi, color="#7dd3fc", fontsize=9.8, ha="center", va="center")

        y_kpi = y_hdr - 1.15
        kutular = [
            ("TOPLAM İŞLEM", str(istatistik["toplam"]), "#38bdf8"),
            ("KÂRLI KAPANIŞ", str(istatistik["basarili"]), "#00e676"),
            ("ZARARLI (STOP)", str(istatistik["stoplu"]), "#ff5252"),
            ("KÂR ORANI", f"%{istatistik['kar_orani']}", "#00e676"),
            ("ZARAR ORANI", f"%{istatistik['zarar_orani']}", "#ff5252"),
            ("NET ORT. GETİRİ", f"%{istatistik['ort_getiri']:+.2f}", "#facc15"),
        ]
        kutu_w = 14.8
        for i, (k_baslik, k_deger, k_renk) in enumerate(kutular):
            x = 2.0 + i * (kutu_w + 1.84)
            ax.add_patch(patches.FancyBboxPatch((x, y_kpi), kutu_w, 0.95, boxstyle="round,pad=0.04,rounding_size=0.14",
                                                facecolor="#111827", edgecolor=k_renk, lw=1.4))
            ax.text(x + kutu_w / 2, y_kpi + 0.70, k_baslik, color="#cbd5e1", fontsize=8.5, fontweight="bold", ha="center", va="center")
            ax.text(x + kutu_w / 2, y_kpi + 0.30, k_deger, color=k_renk, fontsize=14.0, fontweight="bold", ha="center", va="center")

        y_list_top = y_kpi - 0.25
        liste_h = max_satir * satir_h + 0.65
        y_list_bot = y_list_top - liste_h

        paneller = [
            (2.0, 47.0, f"KÂRLA KAPANAN İŞLEMLER — HEDEF & İZ SÜREN ({len(karlilar)})", karlilar, "#064e3b", "#00e676", True),
            (51.0, 47.0, f"ZARARLA KAPANAN İŞLEMLER — STOP ({len(zararlilar)})", zararlilar, "#7f1d1d", "#ff5252", False),
        ]

        for px, pw, p_baslik, p_liste, hdr_bg, p_renk, kar_mi in paneller:
            ax.add_patch(patches.FancyBboxPatch((px, y_list_bot), pw, liste_h, boxstyle="round,pad=0.03,rounding_size=0.15",
                                                facecolor="#111827", edgecolor=p_renk, lw=1.2))
            ax.add_patch(patches.FancyBboxPatch((px, y_list_top - 0.45), pw, 0.45, boxstyle="round,pad=0.02,rounding_size=0.12",
                                                facecolor=hdr_bg, edgecolor=p_renk, lw=1.0))
            ax.text(px + pw / 2, y_list_top - 0.22, p_baslik, color="#ffffff", fontsize=10.2, fontweight="bold", ha="center", va="center")

            if p_liste:
                for idx, k in enumerate(p_liste):
                    ry = y_list_top - 0.72 - idx * satir_h
                    per_s = PERIYOT_KISALTMA.get(k.get("periyot", ""), k.get("periyot", ""))
                    if kar_mi:
                        etiket = "HEDEF" if k.get("durum") == "HEDEF" else "İZ SÜREN"
                    else:
                        etiket = "STOP"
                    satir = (
                        f"{idx+1}. #{k['sembol']} [{per_s}] {k['formasyon']}  |  {k['tarih']}  |  "
                        f"{float(k['giris']):.2f} -> {float(k['cikis']):.2f}  |  %{float(k['getiri_pct']):+.2f} ({etiket})"
                    )
                    ax.text(px + 0.8, ry, satir, color=p_renk, fontsize=8.8, fontweight="bold", va="center")
            else:
                ax.text(px + 1.0, y_list_top - 0.80, "• Bu dönemde kayıt bulunmuyor.", color="#94a3b8", fontsize=9.5, va="center")

        acik_not = f"  •  Hâlâ Açık / Devam Eden Formasyon Sayısı: {istatistik.get('acik_sayisi', 0)}"
        ax.text(50, 0.22, f"MSNGR PRO • BIST Kesinleşmiş Formasyon Performans Karnesi{acik_not} • Yatırım tavsiyesi değildir.",
                color="#94a3b8", fontsize=9.2, ha="center", va="center")

        fig.savefig(PERYODIK_GORSEL_DOSYASI, dpi=160, facecolor="#0b0f17", bbox_inches="tight")
        return os.path.exists(PERYODIK_GORSEL_DOSYASI)
    except Exception as e:
        print(f"[PERYODIK-GORSEL-HATA] {e}", flush=True)
        return False
    finally:
        if fig is not None:
            plt.close(fig)



def _tarama_aksam_karnesi_ciz(gunluk_taramalar, piyasa_list, dosya_adi):
    satirlar = []
    stop_say = 0
    zirve_farklar, net_kz_list = [], []
    bugun_str = tr_simdi().strftime("%Y-%m-%d")

    kayit_sozlugu = gunluk_taramalar.get("kayitlar", gunluk_taramalar) if isinstance(gunluk_taramalar, dict) else {}
    for _, kayit in kayit_sozlugu.items():
        if not isinstance(kayit, dict):
            continue
        if kayit.get("tarih") and kayit.get("tarih") != bugun_str and kayit.get("durum") == "ACIK":
            continue
        sem = str(kayit.get("sembol") or _).strip().upper()
        tespit = float(kayit.get("giris_fiyat") or kayit.get("tespit_fiyat") or kayit.get("fiyat") or 0)
        if tespit <= 0:
            continue

        son, yuksek, dusuk, _ = _son_gun_ohlc_getir(sem)
        gun_zirve = max(yuksek or tespit, float(kayit.get("zirve_fiyat") or kayit.get("gun_zirve") or tespit))
        gun_dip = dusuk if dusuk else tespit
        kapanis = son if son else float(kayit.get("kapanis", tespit))

        stop_seviye = float(kayit.get("stop") or (tespit * 0.982))
        stop_oldu = (gun_dip <= stop_seviye) or bool(kayit.get("stop_oldu", False)) or (kayit.get("durum") == "STOP")

        zirve_pct = ((gun_zirve - tespit) / tespit) * 100.0
        if stop_oldu:
            stop_say += 1
            kap_pct = ((stop_seviye - tespit) / tespit) * 100.0
        else:
            kap_pct = ((kapanis - tespit) / tespit) * 100.0

        zirve_farklar.append(zirve_pct)
        net_kz_list.append(kap_pct)

        str_map = {}
        for s_item in kayit.get("stratejiler", []):
            if isinstance(s_item, (list, tuple)) and len(s_item) >= 2:
                ad, per = s_item[0], PERIYOT_KISALTMA.get(s_item[1], s_item[1])
            else:
                ad, per = str(s_item), "G"
            kisa_ad = STRATEJI_KISALTMA.get(ad, ad[:12])
            str_map.setdefault(kisa_ad, []).append(per)

        etiket_parcalar = [f"{k} [{', '.join(dict.fromkeys(v))}]" for k, v in str_map.items()]
        strateji_metni = " • ".join(etiket_parcalar) if etiket_parcalar else "Çoklu Strateji Onayı"
        onay_say = int(kayit.get("onay_sayisi") or sum(len(v) for v in str_map.values()) or 1)

        satirlar.append({
            "sem": sem,
            "onay": onay_say,
            "tespit": tespit,
            "zirve": gun_zirve,
            "zirve_pct": round(zirve_pct, 2),
            "kapanis": stop_seviye if stop_oldu else kapanis,
            "kap_pct": round(kap_pct, 2),
            "stop_oldu": stop_oldu,
            "stratejiler": strateji_metni,
        })

    satirlar.sort(key=lambda x: (x["onay"], x["kap_pct"]), reverse=True)
    ort_zirve = round(sum(zirve_farklar) / len(zirve_farklar), 2) if zirve_farklar else 0.0
    net_kz = round(sum(net_kz_list) / len(net_kz_list), 2) if net_kz_list else 0.0

    satir_sayisi = max(len(satirlar), 4)
    satir_h = 0.44
    fig_h = max(6.8, 3.3 + satir_sayisi * satir_h)

    fig, ax = plt.subplots(figsize=(16, fig_h), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    ozetler = [
        (f"TOPLAM TARAMA: {len(satirlar)} HİSSE", "#1e3a8a", "#3b82f6"),
        (f"STOP OLAN: {stop_say}", "#7f1d1d", "#ef4444"),
        (f"ORT. ZİRVE GETİRİ: %{'+' if ort_zirve >= 0 else ''}{ort_zirve:.2f}", "#78350f", "#f59e0b"),
        (f"NET KAPANIŞ K/Z: %{'+' if net_kz >= 0 else ''}{net_kz:.2f}", "#065f46" if net_kz >= 0 else "#7f1d1d", "#10b981" if net_kz >= 0 else "#ef4444"),
    ]
    y_tbl_top = _piyasa_bar_ve_kutu_ciz(
        ax, fig_h, "MSNGR PRO • BIST 11 STRATEJİ TARAMA AKŞAM KARNESİ (18:15)", piyasa_list, ozetler
    )

    tbl_h = satir_sayisi * satir_h + 0.55
    y_tbl_bot = y_tbl_top - tbl_h
    r_tbl = patches.FancyBboxPatch((1.5, y_tbl_bot), 97, tbl_h, boxstyle="round,pad=0.03,rounding_size=0.15",
                                   facecolor="#0f172a", edgecolor="#06b6d4", linewidth=1.3)
    ax.add_patch(r_tbl)

    r_th = patches.FancyBboxPatch((1.5, y_tbl_top - 0.45), 97, 0.45, boxstyle="round,pad=0.02,rounding_size=0.12",
                                  facecolor="#1e293b", edgecolor="#334155", linewidth=1.0)
    ax.add_patch(r_th)
    basliklar = [
        (5.5, "HİSSE", "center"),
        (13.0, "ONAY", "center"),
        (22.0, "TESPİT FİYATI", "center"),
        (34.5, "GÜN ZİRVE (FARK)", "center"),
        (48.5, "KAPANIŞ (FARK)", "center"),
        (57.5, "TETİKLENEN STRATEJİLER (PERİYOT)", "left"),
    ]
    for bx, btxt, bha in basliklar:
        ax.text(bx, y_tbl_top - 0.225, btxt, color="#94a3b8", fontsize=10.2, fontweight="bold", va="center", ha=bha)

    if not satirlar:
        ax.text(50, y_tbl_bot + tbl_h / 2 - 0.2, "Bugün 11 strateji filtresine uyan sinyal oluşmadı.",
                color="#94a3b8", fontsize=11.5, ha="center", va="center")
    else:
        for idx, row in enumerate(satirlar):
            ry = y_tbl_top - 0.68 - idx * satir_h
            if idx % 2 == 1:
                r_alt = patches.Rectangle((1.6, ry - satir_h / 2), 96.8, satir_h, facecolor="#131c31", edgecolor="none")
                ax.add_patch(r_alt)

            ax.text(5.5, ry, row["sem"], color="#f8fafc", fontsize=10.5, fontweight="bold", va="center", ha="center")

            r_onay = patches.FancyBboxPatch((11.6, ry - 0.13), 2.8, 0.26, boxstyle="round,pad=0.02,rounding_size=0.07",
                                            facecolor="#0369a1", edgecolor="#38bdf8", linewidth=0.8)
            ax.add_patch(r_onay)
            ax.text(13.0, ry, str(row["onay"]), color="#ffffff", fontsize=10.0, fontweight="bold", va="center", ha="center")

            ax.text(22.0, ry, f"{row['tespit']:,.2f} TL", color="#e2e8f0", fontsize=10.2, fontweight="bold", va="center", ha="center")

            z_isaret = "+" if row["zirve_pct"] >= 0 else ""
            ax.text(34.5, ry, f"{row['zirve']:,.2f} TL  [%{z_isaret}{row['zirve_pct']:.2f}]",
                    color="#34d399", fontsize=10.0, fontweight="bold", va="center", ha="center")

            if row["stop_oldu"]:
                kap_str = f"{row['kapanis']:,.2f} TL  [STOP %{row['kap_pct']:.2f}]"
                kap_renk = "#f87171"
            else:
                k_isaret = "+" if row["kap_pct"] >= 0 else ""
                kap_str = f"{row['kapanis']:,.2f} TL  [%{k_isaret}{row['kap_pct']:.2f}]"
                kap_renk = "#34d399" if row["kap_pct"] >= 0 else "#f87171"
            ax.text(48.5, ry, kap_str, color=kap_renk, fontsize=10.0, fontweight="bold", va="center", ha="center")

            ax.text(57.5, ry, row["stratejiler"], color="#cbd5e1", fontsize=9.6, va="center", ha="left")

    ax.text(50, 0.18, "MSNGR PRO • 11 Strateji Tarama Motoru • Dinamik Tablo Görünümü • Yatırım tavsiyesi değildir.",
            color="#64748b", fontsize=9.5, ha="center", va="center")
    plt.tight_layout(pad=0.2)
    plt.savefig(dosya_adi, dpi=160, facecolor="#0b0f17", bbox_inches="tight")
    plt.close(fig)

def gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet):
    tarih_etiket = tr_simdi().strftime("%d_%m_%Y")
    tarih_goster = tr_simdi().strftime("%d.%m.%Y")
    dosya_karne = f"BIST_Formasyon_Karnesi_{tarih_etiket}.png"
    dosya_tarama = f"BIST_Tarama_Karnesi_{tarih_etiket}.png"

    piyasa_list = _piyasa_listesi_hazirla()
    try:
        _formasyon_aksam_karnesi_ciz(aktifler, piyasa_list, dosya_karne)
    except Exception as e:
        print(f"[GUNSONU-FORMASYON-HATA] {e}", flush=True)

    try:
        tarama_veri = json_yukle(TARAMA_TAKIP_DOSYASI, {})
        _tarama_aksam_karnesi_ciz(tarama_veri, piyasa_list, dosya_tarama)
    except Exception as e:
        print(f"[GUNSONU-TARAMA-HATA] {e}", flush=True)

    host = "api." + "telegram.org"
    tg_doc_url = f"https://{host}/bot{TOKEN}/sendDocument"
    for d_yol, konu_id, baslik in [
        (dosya_karne, BIST_KONU_ID, f"📊 *MSNGR BIST Formasyon Akşam Karnesi ({tarih_goster})* — Rapor"),
        (dosya_tarama, TARAMALAR_KONU_ID, f"🎯 *MSNGR BIST 11 Strateji Tarama Akşam Karnesi ({tarih_goster})* — Günlük K/Z & Zirve Tablosu"),
    ]:
        if os.path.exists(d_yol):
            try:
                if TOKEN and CHAT_ID:
                    with open(d_yol, "rb") as f:
                        requests.post(
                            tg_doc_url,
                            data={"chat_id": CHAT_ID, "message_thread_id": konu_id, "caption": baslik, "parse_mode": "Markdown"},
                            files={"document": f},
                            timeout=30,
                        )
            except Exception as e:
                print(f"[TG-DOC-HATA] {d_yol}: {e}", flush=True)
            finally:
                try:
                    os.remove(d_yol)
                except Exception:
                    pass
def gun_sonu_raporu_gonder(aktifler, ozet):
    gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet)
    bugun_dt = tr_simdi()
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    acik_adet = len([
        item for item in (aktifler.values() if isinstance(aktifler, dict) else aktifler)
        if item.get("sembol", "") not in ENDEKSLER and item.get("yon", "YUKARI") == "YUKARI"
    ])

    # Yalnizca Cuma gunleri (weekday == 4) haftalik karne gonderilir
    if bugun_dt.weekday() == 4 and not ozet.get("haftalik_gonderildi"):
        pazartesi_str = (bugun_dt - timedelta(days=4)).strftime("%Y-%m-%d")
        ist_h = _periyodik_istatistik_hesapla(arsiv, pazartesi_str, acik_sayisi=acik_adet)
        if periyodik_performans_gorseli_olustur(
            f"MSNGR HAFTALIK PERFORMANS KARNESİ ({pazartesi_str} / {bugun_dt.strftime('%Y-%m-%d')})",
            "Hafta Boyunca Kâr ve Zararla Kapanan Tüm Formasyon İşlemlerinin Detaylı Dökümü",
            ist_h,
        ):
            telegram_foto(PERYODIK_GORSEL_DOSYASI, "📅 *MSNGR HAFTALIK BIST FORMASYON PERFORMANS KARNESİ*")
            ozet["haftalik_gonderildi"] = True

    # Yalnizca ayin son is/takvim gunu aylik karne gonderilir
    yarin_dt = bugun_dt + timedelta(days=1)
    if yarin_dt.month != bugun_dt.month and not ozet.get("aylik_gonderildi"):
        ay_basi_str = bugun_dt.strftime("%Y-%m-01")
        ist_a = _periyodik_istatistik_hesapla(arsiv, ay_basi_str, acik_sayisi=acik_adet)
        if periyodik_performans_gorseli_olustur(
            f"MSNGR AYLIK PERFORMANS KARNESİ ({bugun_dt.strftime('%m.%Y')})",
            "Ay Boyunca Kâr ve Zararla Kapanan Tüm Formasyon İşlemlerinin Detaylı Dökümü",
            ist_a,
        ):
            telegram_foto(PERYODIK_GORSEL_DOSYASI, "🗓️ *MSNGR AYLIK BIST FORMASYON PERFORMANS KARNESİ*")
            ozet["aylik_gonderildi"] = True
       
# ==================== KAZANAN KOMBİNASYON, CANLI TAKİP & OTOMATİK EXCEL ====================
def _atr_seviyeleri_hesapla(df: pd.DataFrame, giris_fiyati: float, periyot: int = 14) -> dict:
    if df is None or len(df) < periyot + 1:
        atr = giris_fiyati * 0.010
    else:
        high = df["High"].astype(float)
        low = df["Low"].astype(float)
        close = df["Close"].astype(float)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr_val = tr.rolling(window=periyot).mean().iloc[-1]
        atr = float(atr_val) if (pd.notna(atr_val) and atr_val > 0) else giris_fiyati * 0.010

    ham_stop = giris_fiyati - (1.5 * atr)
    min_stop = giris_fiyati * 0.975  # Maksimum -%2.5 zarar-kes siniri
    stop = round(max(ham_stop, min_stop), 2)

    ham_tp1 = giris_fiyati + (2.0 * atr)
    tp1 = round(min(max(ham_tp1, giris_fiyati * 1.030), giris_fiyati * 1.045), 2)

    ham_tp2 = giris_fiyati + (3.5 * atr)
    tp2 = round(min(max(ham_tp2, giris_fiyati * 1.055), giris_fiyati * 1.080), 2)

    return {
        "atr": round(atr, 2),
        "stop": stop,
        "stop_pct": round(((stop - giris_fiyati) / giris_fiyati) * 100.0, 2),
        "tp1": tp1,
        "tp1_pct": round(((tp1 - giris_fiyati) / giris_fiyati) * 100.0, 2),
        "tp2": tp2,
        "tp2_pct": round(((tp2 - giris_fiyati) / giris_fiyati) * 100.0, 2),
    }

def _kazanan_kombinasyon_gecer_mi(detay: dict, etiket_listesi: list, dk_toplam: int, kapanis_sonrasi: bool = False) -> tuple:
    hacim = float(detay.get("hacim", 0))
    degisim = float(detay.get("degisim", 0))
    if not (1.8 <= hacim <= 6.5):
        return False, ""
    if not kapanis_sonrasi and not (0.5 <= degisim <= 4.0):
        return False, ""
    if len(etiket_listesi) < 3:
        return False, ""
    ust_periyot_var = any(("[4h]" in e or "[1d]" in e) for e in etiket_listesi)
    if not ust_periyot_var:
        return False, ""

    # 11:30 - 18:10 arasi Oglenden Sonra Ekstra Firsat Modu
    if not kapanis_sonrasi and dk_toplam >= 690:
        tepki_var = any(("HACİMLİ TREND" in e or "DİP TEPKİSİ" in e or "YÜKSEK HACİMLİ RALLİ" in e) for e in etiket_listesi)
        if hacim < 2.2 and not tepki_var:
            return False, ""
        return True, "⚡ *ÖĞLEDEN SONRA EKSTRA FIRSAT*"

    if kapanis_sonrasi:
        return True, "🌙 *YARIN SABAH İZLEME KARTI*"
    return True, "🎯 *SİNYAL KARTI*"

def _tarama_excel_olustur_ve_gonder(takip: dict, yarin_izleme_listesi: list, bugun_str: str):
    return

    if not TOKEN or not CHAT_ID:
        return
    tarih_etiket = tr_simdi().strftime("%d_%m_%Y")
    dosya_adi = f"MSNGR_Tarama_Raporu_{tarih_etiket}.xlsx"
    try:
        rows_gun = []
        for k in takip.get("kayitlar", {}).values():
            if not k.get("kart_gonderildi") or k.get("kapanis_sonrasi_eklendi"):
                continue
            if k.get("tarih") != bugun_str and k.get("durum") == "ACIK":
                continue
            g = float(k["giris_fiyat"])
            z = float(k["zirve_fiyat"])
            s = float(k["son_fiyat"])
            z_pct = ((z - g) / g) if g > 0 else 0.0
            s_pct = ((s - g) / g) if g > 0 else 0.0
            rows_gun.append({
                "Tarih": k.get("tarih", bugun_str),
                "Saat": k.get("saat", ""),
                "Hisse Kodu": k.get("sembol", ""),
                "Onaylar": k.get("strateji", ""),
                "Giris Fiyati": round(g, 2),
                "Gun Ici Zirve": round(z, 2),
                "Giris -> Zirve (% Kar)": round(z_pct, 4),
                "Kapanis Fiyati": round(s, 2),
                "Giris -> Kapanis (% Kar/Zarar)": round(s_pct, 4),
                "Zirve - Kapanis Farki": round(s_pct - z_pct, 4),
                "Hacim Carpani": k.get("hacim", 0),
                "TL Hacim": k.get("tl_hacim", "-"),
            })

        df_gun = pd.DataFrame(rows_gun)
        if not df_gun.empty:
            ort_satir = {
                "Tarih": "GENEL ORTALAMA",
                "Saat": f"{len(df_gun)} Sinyal",
                "Hisse Kodu": "",
                "Onaylar": "",
                "Giris Fiyati": "",
                "Gun Ici Zirve": "",
                "Giris -> Zirve (% Kar)": round(df_gun["Giris -> Zirve (% Kar)"].mean(), 4),
                "Kapanis Fiyati": "",
                "Giris -> Kapanis (% Kar/Zarar)": round(df_gun["Giris -> Kapanis (% Kar/Zarar)"].mean(), 4),
                "Zirve - Kapanis Farki": round(df_gun["Zirve - Kapanis Farki"].mean(), 4),
                "Hacim Carpani": "",
                "TL Hacim": "",
            }
            df_gun = pd.concat([df_gun, pd.DataFrame([ort_satir])], ignore_index=True)

        df_yarin = pd.DataFrame(yarin_izleme_listesi)

        with pd.ExcelWriter(dosya_adi, engine="openpyxl") as writer:
            (df_gun if not df_gun.empty else pd.DataFrame([{"Bilgi": "Bugun seans ici filtreye uyan sinyal yok"}])).to_excel(
                writer, sheet_name="Gun Ici Tekil Sinyaller", index=False
            )
            (df_yarin if not df_yarin.empty else pd.DataFrame([{"Bilgi": "Kapanis taramasinda aday yok"}])).to_excel(
                writer, sheet_name="Yarin Izleme Listesi", index=False
            )

        if os.path.exists(dosya_adi):
            host = "api." + "telegram.org"
            url = f"https://{host}/bot{TOKEN}/sendDocument"
            with open(dosya_adi, "rb") as f:
                requests.post(
                    url,
                    data={
                        "chat_id": CHAT_ID,
                        "message_thread_id": TARAMALAR_KONU_ID,
                        "caption": f"📊 *MSNGR GÜNLÜK TARAMA & KÂR/ZARAR EXCEL RAPORU* — {tr_simdi().strftime('%d.%m.%Y')}",
                        "parse_mode": "Markdown",
                    },
                    files={"document": f},
                    timeout=35,
                )
            os.remove(dosya_adi)
    except Exception as e:
        print(f"[EXCEL-RAPOR-HATA] {e}", flush=True)

def tarama_raporu_ve_zirve_takip(tum_sonuclar, veri_onbellek):
    simdi = tr_simdi()
    bugun = simdi.strftime("%Y-%m-%d")
    saat_str = simdi.strftime("%H:%M")
    dk_toplam = simdi.hour * 60 + simdi.minute
    kapanis_sonrasi = dk_toplam >= 1090  # 18:10 sonrasi kesinlesmis kapanis

    takip = json_yukle(TARAMA_TAKIP_DOSYASI, {"surum": TARAMA_SURUM_KODU, "son_rapor_tarihi": "", "kayitlar": {}})
    # Eski test surumu varsa temizle ve yeni kriterlerle sifirdan baslat
    if takip.get("surum") != TARAMA_SURUM_KODU:
        takip = {"surum": TARAMA_SURUM_KODU, "son_rapor_tarihi": "", "kayitlar": {}}

    # 1. Mevcut Acik Kartlarin Canli Fiyat & Esik Takibi (TaraMix + TP1/Stop Uyarilari)
    for sem_k, kayit in list(takip["kayitlar"].items()):
        if kayit.get("durum") != "ACIK":
            continue
        df_g = veri_onbellek.get((sem_k, "1d"))
        if df_g is None or df_g.empty:
            continue
        gun_yuksek = float(df_g["High"].iloc[-1])
        gun_son = float(df_g["Close"].iloc[-1])
        giris = float(kayit["giris_fiyat"])
        if gun_yuksek > float(kayit["zirve_fiyat"]):
            kayit["zirve_fiyat"] = round(gun_yuksek, 2)
        kayit["son_fiyat"] = round(gun_son, 2)

        # Ertesi gune devreden izleme kartlari sadece seans icinde canli uyari verir
        if kayit.get("kapanis_sonrasi_eklendi") and kayit.get("tarih") == bugun:
            continue

        degisim_pct = ((gun_son - giris) / giris * 100.0) if giris > 0 else 0.0
        uyarilar = kayit.setdefault("uyarilar", [])

        if gun_son <= float(kayit["stop"]) and "STOP" not in uyarilar:
            uyarilar.append("STOP")
            kayit["durum"] = "KAPALI_STOP"
            kayit["kapanis_tarihi"] = bugun
            taramalar_sekmesine_gonder(
                f"🛑 *STOP SEVİYESİ ÇALIŞTI | #{sem_k}*\n"
                f"• Giriş: `{giris:.2f} TL` ➔ Güncel: `{gun_son:.2f} TL` (*%{degisim_pct:+.2f}*)\n"
                f"• Stop Seviyesi: `{kayit['stop']:.2f} TL`"
            )
        elif gun_son >= float(kayit["tp1"]) and "TP1" not in uyarilar:
            uyarilar.append("TP1")
            taramalar_sekmesine_gonder(
                f"🎯 *1. HEDEF (TP1) ULAŞILDI — %50 KÂR AL | #{sem_k}*\n"
                f"• Giriş: `{giris:.2f} TL` ➔ Güncel: `{gun_son:.2f} TL` (*%{degisim_pct:+.2f}*)\n"
                f"• Kalan %50 için Stopu maliyet seviyesine (`{giris:.2f} TL`) çekip TP2 (`{kayit['tp2']:.2f} TL`) iz süren takip edilebilir."
            )
        elif degisim_pct >= 2.0 and "KAR2" not in uyarilar:
            uyarilar.append("KAR2")
            taramalar_sekmesine_gonder(
                f"🟢 *CANLI TAKİP: +%{degisim_pct:.2f} KÂRDA | #{sem_k}*\n"
                f"• Sinyal Saati: `{kayit['saat']}` | Giriş: `{giris:.2f} TL` ➔ Güncel: `{gun_son:.2f} TL`"
            )

    # 2. Yeni Tarama Sonuclarini Grupla ve 4 Ana Kosul Suzgecinden Gecir
    onay_sayaci = {}
    for per_kod, strateji_map in tum_sonuclar.items():
        for st_ad, liste in strateji_map.items():
            for sem, d in liste:
                onay_sayaci.setdefault(sem, {"sayi": 0, "detay": d, "etiketler": []})
                etiket = f"{st_ad} [{per_kod}]"
                if etiket not in onay_sayaci[sem]["etiketler"]:
                    onay_sayaci[sem]["etiketler"].append(etiket)
                    onay_sayaci[sem]["sayi"] += 1

    sirali_adaylar = sorted(onay_sayaci.items(), key=lambda x: (x[1]["sayi"], x[1]["detay"]["hacim"]), reverse=True)
    yarin_izleme_listesi = []
    secilen_sayisi = 0

    for sem, info in sirali_adaylar:
        if secilen_sayisi >= 5:
            break

        d = info["detay"]
        etiketler = info["etiketler"]
        onay_sayisi = info["sayi"]

        gecerli, kart_baslik = _kazanan_kombinasyon_gecer_mi(d, etiketler, dk_toplam, kapanis_sonrasi=kapanis_sonrasi)
        if not gecerli:
            continue

        df_atr = veri_onbellek.get((sem, "1h"))
        if df_atr is None or df_atr.empty:
            df_atr = veri_onbellek.get((sem, "1d"))
        seviyeler = _atr_seviyeleri_hesapla(df_atr, float(d["fiyat"]))

        if kapanis_sonrasi:
            yarin_izleme_listesi.append({
                "Hisse": sem,
                "Kapanis Fiyat": d["fiyat"],
                "Gunluk Prim (%)": d["degisim"],
                "Hacim": d["hacim"],
                "TL Hacim": d.get("tl_hacim", "-"),
                "Onay Sayisi": onay_sayisi,
                "Stop-Loss": seviyeler["stop"],
                "TP1 (%50 Kar Al)": seviyeler["tp1"],
                "TP2 (Iz Suren)": seviyeler["tp2"],
                "Stratejiler": " | ".join(etiketler),
            })

        mevcut = takip["kayitlar"].get(sem)
        if mevcut and mevcut.get("durum") == "ACIK":
            if onay_sayisi < int(mevcut.get("onay_sayisi", 0)) + 2:
                continue
            kart_baslik = "🔄 *GÜNCELLEME (GÜÇLENEN TREND)*"

        secilen_sayisi += 1
        onay_metni = " • ".join(etiketler)
        kart_mesaj = (
            f"{kart_baslik} (#{secilen_sayisi}/5) | *#{sem}*\n"
            f"🕒 *Saat:* `{saat_str}` | 💰 *Fiyat:* `{d['fiyat']:.2f} TL` (*%{d['degisim']:+.2f}*) | 🔥 *Hacim:* `{d['hacim']:.2f}x` (`{d.get('tl_hacim', '-')}`)\n"
            f"✅ *Onaylar ({onay_sayisi} Strateji):* `{onay_metni}`\n\n"
            f"🛑 *Stop-Loss:* `{seviyeler['stop']:.2f} TL` _(%{seviyeler['stop_pct']:.2f})_\n"
            f"🎯 *Hedef 1 (TP1 - %50 Sat):* `{seviyeler['tp1']:.2f} TL` _(+%{seviyeler['tp1_pct']:.2f})_\n"
            f"🚀 *Hedef 2 (TP2 - İz Süren):* `{seviyeler['tp2']:.2f} TL` _(+%{seviyeler['tp2_pct']:.2f})_\n\n"
            f"⚠️ _Yatırım tavsiyesi değildir._"
        )

        taramalar_sekmesine_gonder(kart_mesaj)

        takip["kayitlar"][sem] = {
            "tarih": bugun,
            "sembol": sem,
            "strateji": onay_metni,
            "onay_sayisi": onay_sayisi,
            "hacim": d["hacim"],
            "tl_hacim": d.get("tl_hacim", "-"),
            "giris_fiyat": d["fiyat"],
            "zirve_fiyat": d["fiyat"],
            "son_fiyat": d["fiyat"],
            "stop": seviyeler["stop"],
            "tp1": seviyeler["tp1"],
            "tp2": seviyeler["tp2"],
            "saat": saat_str,
            "durum": "ACIK",
            "uyarilar": [],
            "kart_gonderildi": True,
            "kapanis_sonrasi_eklendi": kapanis_sonrasi,
        }

    # 3. Gun Sonu Performans Ozeti + Arsiv + Haftalik Karne + Otomatik Excel (18:10 Sonrasi)
    if kapanis_sonrasi and takip.get("son_rapor_tarihi") != bugun:
        seans_ici_kartlar = [
            k for k in takip["kayitlar"].values()
            if k.get("kart_gonderildi") and not k.get("kapanis_sonrasi_eklendi")
        ]
        tarama_arsiv = json_yukle(TARAMA_ARSIV_DOSYASI, [])

        if seans_ici_kartlar:
            ozet_satirlar = [f"🏆 *GÜN SONU SEÇİLMİŞ TARAMA PERFORMANSI ({simdi.strftime('%d.%m.%Y')}):*\n"]
            perf_list = []
            for k in seans_ici_kartlar:
                g = float(k["giris_fiyat"])
                z = float(k["zirve_fiyat"])
                s = float(k["son_fiyat"])
                z_pct = ((z - g) / g * 100.0) if g > 0 else 0.0
                s_pct = ((s - g) / g * 100.0) if g > 0 else 0.0
                perf_list.append((z_pct, s_pct, k))
                tarama_arsiv.append({
                    "tarih": bugun,
                    "sembol": k["sembol"],
                    "strateji": k["strateji"],
                    "giris": g,
                    "zirve": z,
                    "kapanis": s,
                    "zirve_pct": round(z_pct, 2),
                    "kapanis_pct": round(s_pct, 2),
                })
            perf_list.sort(key=lambda x: x[0], reverse=True)
            for z_pct, s_pct, k in perf_list:
                ozet_satirlar.append(
                    f"• *#{k['sembol']}* ({k['saat']}) — Giriş: `{k['giris_fiyat']:.2f}` ➔ Zirve: `{k['zirve_fiyat']:.2f}` (*%{z_pct:+.2f}*) | Kapanış: *%{s_pct:+.2f}*"
                )
            taramalar_sekmesine_gonder("\n".join(ozet_satirlar))
            json_kaydet(TARAMA_ARSIV_DOSYASI, tarama_arsiv)

        # Cuma aksamlari Haftalik Tarama Performans Karnesi
        if simdi.weekday() == 4:
            pazartesi_str = (simdi - timedelta(days=4)).strftime("%Y-%m-%d")
            hafta_kayitlar = [x for x in tarama_arsiv if str(x.get("tarih", "")) >= pazartesi_str]
            if hafta_kayitlar:
                ort_z = sum(float(x["zirve_pct"]) for x in hafta_kayitlar) / len(hafta_kayitlar)
                ort_k = sum(float(x["kapanis_pct"]) for x in hafta_kayitlar) / len(hafta_kayitlar)
                pozitif_s = sum(1 for x in hafta_kayitlar if float(x["kapanis_pct"]) > 0)
                basari_yuzde = (pozitif_s / len(hafta_kayitlar)) * 100.0
                en_iyi = max(hafta_kayitlar, key=lambda x: float(x["zirve_pct"]))
                haftalik_msg = (
                    f"📅 *MSNGR HAFTALIK STRATEJİ TARAMA KARNESİ ({pazartesi_str} / {bugun})*\n\n"
                    f"• *Toplam Seçilmiş Sinyal:* `{len(hafta_kayitlar)} Adet`\n"
                    f"• *Pozitif Kapanış Oranı:* `%{basari_yuzde:.1f}` ({pozitif_s}/{len(hafta_kayitlar)})\n"
                    f"• *Haftalık Ort. Zirve Getirisi:* `*%{ort_z:+.2f}*`\n"
                    f"• *Haftalık Ort. Kapanış Getirisi:* `*%{ort_k:+.2f}*`\n"
                    f"• *Haftanın Yıldızı:* *#{en_iyi['sembol']}* (`*%{en_iyi['zirve_pct']:+.2f}*` Zirve)"
                )
                taramalar_sekmesine_gonder(haftalik_msg)

        _tarama_excel_olustur_ve_gonder(takip, yarin_izleme_listesi, bugun)
        takip["son_rapor_tarihi"] = bugun

        # Ertesi gune devretmeyen (seans ici) eski kayitlari temizle, yarinin izleme kartlarini koru
        yeni_kayitlar = {}
        for sem_k, k in takip["kayitlar"].items():
            if k.get("kapanis_sonrasi_eklendi") and k.get("tarih") == bugun:
                yeni_kayitlar[sem_k] = k
        takip["kayitlar"] = yeni_kayitlar

    json_kaydet(TARAMA_TAKIP_DOSYASI, takip)

# ==================== ANA TARAMA VE TAKİP DÖNGÜSÜ ====================
def ana_calistir():
    simdi = tr_simdi()
    dk_toplam = simdi.hour * 60 + simdi.minute
    olay_adi = os.getenv("GITHUB_EVENT_NAME", "")
    manuel_mi = (olay_adi == "workflow_dispatch")

    # 1. Resmi Tatil Kontrolu
    if resmi_tatil_mi(simdi) and not manuel_mi:
        print(f"[TATIL] Bugün hafta sonu veya resmi tatil ({simdi.strftime('%d.%m.%Y')}), tarama pas geçildi.", flush=True)
        return

    # 2. XU100 Canli Mum Tarihi Kontrolu (BIST Kapali Gun Kilidi)
    df_xu100_1d = veri_cek("XU100", "1d", tail_limit=60)
    if bist_bugun_kapali_mi(df_xu100_1d, simdi) and not manuel_mi:
        print(f"[KAPALI-PIYASA] XU100 güncel mum tarihi eşleşmedi, BIST bugün kapalı.", flush=True)
        return

    aktifler = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()
    semboller, tedbirli_sayisi = sembol_listesi_al()

    # 1. Senaryo: Sabah Bulteni (07:00 - 08:00 TSİ)
    if (420 <= dk_toplam <= 480) and not ozet.get("sabah_gonderildi"):
        kuresel = kuresel_ve_kur_bilgisi_al()
        kap_listesi = kap_bildirimleri_al()
        if sabah_iki_gorsel_olustur(aktifler, kuresel, kap_listesi, tedbirli_sayisi):
            telegram_foto(SABAH_GORSEL_1, "🌅 *MSNGR BORSADA GÜNE BAŞLARKEN — KÜRESEL PİYASALAR*")
            telegram_foto(SABAH_GORSEL_2, "📰 *MSNGR KAP HABER AKIŞI & ÖNEMLİ ŞİRKET BİLDİRİMLERİ*")
            ozet["sabah_gonderildi"] = True
    # 2. Senaryo: Seans Acilis Yol Haritasi (08:10 - 09:00 TSİ)
    if (490 <= dk_toplam <= 540) and not ozet.get("acilis_gonderildi"):
        if acilis_yol_haritasi_gorsel_olustur(aktifler, veri_onbellek):
            telegram_foto(ACILIS_GORSEL, "🔔 *MSNGR SEANS AÇILIŞ & GÜN İÇİ YOL HARİTASI*")
            ozet["acilis_gonderildi"] = True


    # Tum sembollerin verilerini paralel cek
    veri_onbellek = {}
    if df_xu100_1d is not None:
        veri_onbellek[("XU100", "1d")] = df_xu100_1d

    def _sembol_veri_topla(sem):
        sonuc_map = {}
        d_1d = veri_cek(sem, "1d", tail_limit=260)
        if d_1d is not None:
            sonuc_map[(sem, "1d")] = d_1d
        d_1h_tam = veri_cek(sem, "1h", tail_limit=300)
        if d_1h_tam is not None:
            sonuc_map[(sem, "1h")] = d_1h_tam.tail(BAR_SAYISI).copy()
        d_4h = saatlikten_4s_uret(d_1h_tam)
        if d_4h is not None:
            sonuc_map[(sem, "4h")] = d_4h
        return sonuc_map

    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = [ex.submit(_sembol_veri_topla, s) for s in semboller]
        for fut in as_completed(futures):
            try:
                veri_onbellek.update(fut.result())
            except Exception:
                pass

    # Seans Acilis Yol Haritasi (09:50 - 10:15)
    if (590 <= dk_toplam <= 615) and not ozet.get("acilis_gonderildi"):
        if acilis_yol_haritasi_gorsel_olustur(aktifler, veri_onbellek):
            telegram_foto(ACILIS_GORSEL, "🔔 *MSNGR SEANS AÇILIŞ & GÜN İÇİ YOL HARİTASI*")
            ozet["acilis_gonderildi"] = True

        # 3. Mevcut Aktif Formasyonlarin Hedef & Iz Suren Stop Takibi
    for uid, kayit in list(aktifler.items()):
        sem = kayit["sembol"]
        per = kayit["periyot"]
        df_g = veri_onbellek.get((sem, per))
        if df_g is None or df_g.empty:
            continue
        son_fiyat = float(df_g["Close"].iloc[-1])
        giris = float(kayit["giris_fiyat"])
        hedef = float(kayit["hedef"])
        stop = float(kayit["stop"])
        yon = kayit.get("yon", "YUKARI")
        hedef1_gecti = bool(kayit.get("hedef1_gecti", False))

        hedef_ok = (son_fiyat >= hedef) if yon == "YUKARI" else (son_fiyat <= hedef)
        stop_ok = (son_fiyat <= stop) if yon == "YUKARI" else (son_fiyat >= stop)

        if not hedef1_gecti and hedef_ok:
            kayit["hedef1_gecti"] = True
            kayit["zirve_fiyat"] = son_fiyat
            # Stopu en az maliyet seviyesine ve zirveden %2.5 iz suren stopa cek
            yeni_stop = round(max(giris, son_fiyat * 0.975), 2) if yon == "YUKARI" else round(min(giris, son_fiyat * 1.025), 2)
            kayit["stop"] = yeni_stop
            msg = (
                f"🎯 *1. HEDEF TAMAMLANDI — İZ SÜREN STOP AKTİF:* #{sem} [{PERIYOT_KISA.get(per, per)}] — {kayit['formasyon']}\n"
                f"• Giriş: `{giris}` ➔ Güncel: `{son_fiyat}` | Yeni İz Süren Stop: `{yeni_stop}`"
            )
            telegram_mesaj(msg)
            ozet["basarili"].append(f"#{sem} [{PERIYOT_KISA.get(per, per)}] {kayit['formasyon']} ({giris} -> {son_fiyat})")
        elif hedef1_gecti:
            # Zirve yenilendikce iz suren stopu yukari (veya dusus yonunde asagi) tasi
            if yon == "YUKARI":
                zirve = max(float(kayit.get("zirve_fiyat", son_fiyat)), son_fiyat)
                kayit["zirve_fiyat"] = zirve
                kayit["stop"] = max(float(kayit["stop"]), round(zirve * 0.975, 2))
                stop_ok = son_fiyat <= float(kayit["stop"])
            else:
                dip = min(float(kayit.get("zirve_fiyat", son_fiyat)), son_fiyat)
                kayit["zirve_fiyat"] = dip
                kayit["stop"] = min(float(kayit["stop"]), round(dip * 1.025, 2))
                stop_ok = son_fiyat >= float(kayit["stop"])

            if stop_ok:
                son_stop = float(kayit["stop"])
                msg = f"💰 *İZ SÜREN STOP İLE KÂRLI KAPANIŞ:* #{sem} [{PERIYOT_KISA.get(per, per)}] — {kayit['formasyon']} | Giriş: `{giris}` ➔ Çıkış: `{son_stop}`"
                telegram_mesaj(msg)
                arsiv_ekle(sem, per, kayit["formasyon"], giris, son_stop, "İZ SÜREN HEDEF")
                del aktifler[uid]
        elif stop_ok:
            msg = f"❌ *STOP ÇALIŞTI:* #{sem} [{PERIYOT_KISA.get(per, per)}] — {kayit['formasyon']} | Giriş: `{giris}` ➔ Stop: `{stop}`"
            telegram_mesaj(msg)
            ozet["stop"].append(f"#{sem} [{PERIYOT_KISA.get(per, per)}] {kayit['formasyon']} ({giris} -> {stop})")
            arsiv_ekle(sem, per, kayit["formasyon"], giris, stop, "STOP")
            del aktifler[uid]
    
    # 4. Yeni Formasyon, Fibonacci ve 11 Strateji Taramasi
    tum_strateji_sonuclari = {"1h": {}, "4h": {}, "1d": {}}

    for sem in semboller:
        df_1d_kont = veri_onbellek.get((sem, "1d"))
        if sem not in ENDEKSLER and spek_veya_sig_mi(df_1d_kont, None):
            continue

        for per in PERIYOTLAR:
            df_p = veri_onbellek.get((sem, per))
            if df_p is None or len(df_p) < 50:
                continue

            # 11 Strateji Tarama Motoru
            st_bulunanlar = strateji_taramalarini_calistir(df_p, per, df_1d_kont)

            for st_ad, det in st_bulunanlar:
                tum_strateji_sonuclari[per].setdefault(st_ad, []).append((sem, det))

            # Formasyon & Fibonacci Taramasi
            uid = f"{sem}_{per}"
            if uid in aktifler:
                continue

            sinyal = formasyon_bul(df_p, per) or fib_sinyal_bul(df_p, periyot=per)
            if sinyal:
                f_ad, boyun, hedef, stop, cizgiler, yon = sinyal
                fiyat = float(df_p["Close"].iloc[-1])
                h_oran = hacim_orani_hesapla(df_p)
                gecerli, durum_et = sinyal_filtreden_gecer_mi(df_p, fiyat, boyun, yon, h_oran, sem)
                if gecerli:
                    fk_str, pddd_str, pddd_val, _ = temel_veri_al(sem) if sem not in ENDEKSLER else ("-", "-", None, None)
                    if pddd_val is not None and (pddd_val <= 0 or pddd_val > MAX_PDDD):
                        continue
                    komp_ok, komp_not = xu100_kompozit_kontrol(df_p, per, df_xu100_1d)
                    rsi_v = rsi_hesapla(df_p["Close"])
                    hedef_yuzde = ((float(hedef) - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
                    stop_yuzde = ((float(stop) - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
                    rr_v = round(abs(float(hedef) - fiyat) / max(abs(fiyat - float(stop)), 1e-9), 2)
                    skor_v = min(10, 7 + (1 if h_oran >= 2.0 else 0) + (1 if rr_v >= 2.8 else 0) + (1 if komp_not else 0))

                    dosya_g = f"sinyal_{sem}_{per}.png"

                    asagi_not = (
                        "\n⚠️ _Not: Düşüş yönlü formasyondur; hisse elinizde mevcutsa pozisyon kapat / kâr realizasyonu amaçlı değerlendirilmelidir._"
                        if yon == "ASAGI" else ""
                    )
                    baslik_g = (
                        f"🚨 *YENİ SİNYAL ({durum_et})*\n"
                        f"📌 *{sem}* {PERIYOT_ETIKET.get(per, per)} — *{f_ad} ({yon})*\n"
                        f"💰 Fiyat: `{fiyat:.2f} TL` | Kırılım: `{boyun} TL`\n"
                        f"🎯 1. Hedef: `{hedef} TL` (*%{hedef_yuzde:+.2f}*)\n"
                        f"🛑 Stop: `{stop} TL` (*%{stop_yuzde:+.2f}*) | ⚖️ R/R: `{rr_v}`\n"
                        f"📊 RSI: `{rsi_v}` | Hacim: `{h_oran}x` | Skor: ★ `{skor_v}/10`"
                        f"{asagi_not}\n"
                        f"⚠️ _Yatırım tavsiyesi değildir._"
                    )
                    
                    if grafik_ciz(df_p, sem, f_ad, per, hedef, stop, cizgiler, boyun, dosya_g, rsi_v, h_oran, fk_str, pddd_str, durum_et, komp_not):
                        telegram_foto(dosya_g, baslik_g)
                        try:
                            os.remove(dosya_g)
                        except Exception:
                            pass
                    if yon == "YUKARI" and sem not in ENDEKSLER:
                        aktifler[uid] = {
                            "sembol": sem,
                            "periyot": per,
                            "formasyon": f_ad,
                            "giris_fiyat": round(fiyat, 2),
                            "hedef": hedef,
                            "stop": stop,
                            "yon": yon,
                            "tarih": simdi.strftime("%Y-%m-%d"),
                        }
                        ozet["yeni"].append(f"#{sem} [{PERIYOT_KISA.get(per, per)}] {f_ad} ({fiyat:.2f})")
                                       
    # 5. Gun Sonu Formasyon & Tarama Karneleri (18:10 Sonrasi veya Manuel Test)
    if (dk_toplam >= 1090 and not ozet.get("rapor_gonderildi")) or manuel_mi:
        gun_sonu_raporu_gonder(aktifler, ozet)
        ozet["rapor_gonderildi"] = True

    # 6. Kazanan Kombinasyon Top 5 Kartlari ve Canli Takip
    tarama_raporu_ve_zirve_takip(tum_strateji_sonuclari, veri_onbellek)

    json_kaydet(TAKIP_DOSYASI, aktifler)
    json_kaydet(OZET_DOSYASI, ozet)

if __name__ == "__main__":
    ana_calistir()

   
