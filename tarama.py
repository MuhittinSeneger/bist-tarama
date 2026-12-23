import json
import os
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
OZET_GORSEL_DOSYASI = "gunluk_ozet_tablo.png"
SABAH_GORSEL_DOSYASI = "sabah_bulteni.png"

ENDEKSLER = ["XU030", "XU100"]
MIN_RR_ORANI = 1.75               # %3 stop için en az %5.25 teorik hedef
MIN_HACIM_ORANI = 1.3             # Hacim ortalamanın en az 1.3 katı olmalı
KIRILIM_ALT_YAKINLIK_PCT = 0.006  # Direncin en fazla %0.6 altındayken (kırılıma yakın) bildir
KIRILIM_UST_TOLERANS_PCT = 0.012  # Direnci en fazla %1.2 geçmiş olmalı
MAX_STOP_PCT = 0.030              # Tüm periyotlarda maksimum %3 zarar-kes (stop)

MIN_GUNLUK_TL_HACIM = 30_000_000  # 30 Milyon TL altı sığ tahtalar elenir
MAX_PDDD = 20.0                   # Özsermayesinin 20 katı üzeri spek tahtalar elenir

BAR_SAYISI = 120
PERIYOTLAR = ["1h", "4h", "1d"]
PERIYOT_GECMIS = {"1h": "3mo", "4h": "3mo", "1d": "1y"}
PERIYOT_ETIKET = {"1h": "SAATLİK (1S)", "4h": "4 SAATLİK (4S)", "1d": "GÜNLÜK (G)"}
PERIYOT_KISA = {"1h": "1S", "4h": "4S", "1d": "G"}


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
        "yeni": [],
        "basarili": [],
        "stop": [],
        "iptal": [],
    }
    veri = json_yukle(OZET_DOSYASI, varsayilan)
    if veri.get("tarih") != bugun:
        return varsayilan
    for k, v in varsayilan.items():
        veri.setdefault(k, v)
    return veri


def _kod_gecerli_mi(kod: str) -> bool:
    s = str(kod or "").strip().upper()
    if not s or s in {"XU100", "XU030", "XUTUM", "XBANK", "XUSIN", "XYILDIZ", "XUHIZ"}:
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
    urller = [
        "https://borsaistanbul.com",
        "https://isyatirim.com.tr",
    ]
    for url in urller:
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if resp.ok and resp.text:
                tablolar = pd.read_html(resp.text)
                for df in tablolar:
                    for col in df.columns:
                        for val in df[col].dropna().tolist():
                            kod = str(val).strip().upper()
                            if _kod_gecerli_mi(kod):
                                tedbirliler.add(kod)
            if tedbirliler:
                break
        except Exception as e:
            print(f"[WARN] Tedbir listesi çekilemedi ({url}): {e}", flush=True)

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
            time.sleep(0.18)
            if sembol in ENDEKSLER or sembol in {"XBANK", "XUSIN"}:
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
            print(f"[VERI-HATA] {sembol} {periyot}: {e}", flush=True)
            return None
    return None


def saatlikten_4s_uret(df_1h_tam):
    if df_1h_tam is None or len(df_1h_tam) < 80:
        return None
    df_4h = df_1h_tam.resample("4h", offset="1h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
