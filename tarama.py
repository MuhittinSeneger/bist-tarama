import json
import os
import time
from datetime import datetime, timedelta, timezone

import borsapy as bp
import matplotlib

matplotlib.use("Agg")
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

MIN_RR_ORANI = 1.5
BAR_SAYISI = 120
PERIYOTLAR = ["1d", "1wk"]
PERIYOT_GECMIS = {"1d": "1y", "1wk": "3y"}
PERIYOT_ETIKET = {"1d": "GÜNLÜK", "1wk": "HAFTALIK"}

FALLBACK_SEMBOL_ETIKET = {
    "XU100": "ENDEKS",
    "XU030": "ENDEKS",
    "THYAO": "BIST30",
    "ASELS": "BIST30",
    "KCHOL": "BIST30",
    "AKBNK": "BIST30",
    "GARAN": "BIST30",
    "ISCTR": "BIST30",
    "EREGL": "BIST30",
    "TUPRS": "BIST30",
    "SISE": "BIST30",
    "BIMAS": "BIST30",
    "SAHOL": "BIST30",
    "YKBNK": "BIST30",
    "FROTO": "BIST30",
    "TOASO": "BIST30",
    "PGSUS": "BIST30",
    "TCELL": "BIST30",
    "TTKOM": "BIST30",
    "ENKAI": "BIST30",
}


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


def _liste_cikart(obj):
    if obj is None:
        return []
    if isinstance(obj, pd.DataFrame):
        for col in ("symbol", "Symbol", "ticker", "Ticker", "code", "Code", "hisse"):
            if col in obj.columns:
                return [str(x).strip().upper() for x in obj[col].dropna().tolist()]
        return [str(x).strip().upper() for x in obj.index.tolist()]
    if isinstance(obj, (list, tuple, set)):
        out = []
        for item in obj:
            if isinstance(item, dict):
                val = item.get("symbol") or item.get("ticker") or item.get("code")
                if val:
                    out.append(str(val).strip().upper())
            else:
                out.append(str(item).strip().upper())
        return out
    return []


def sembol_listesi_al():
    etiket_map = dict(FALLBACK_SEMBOL_ETIKET)
    for endeks, etiket in [("XU030", "BIST30"), ("XU100", "BIST100"), ("XUTUM", "BISTTUM")]:
        try:
            if hasattr(bp, "index_components"):
                raw = bp.index_components(endeks)
                for sym in _liste_cikart(raw):
                    if sym and sym.isalpha() and 3 <= len(sym) <= 6:
                        etiket_map.setdefault(sym, etiket)
            elif hasattr(bp, "Index"):
                idx_obj = bp.Index(endeks)
                for attr in ("components", "constituents", "symbols"):
                    if hasattr(idx_obj, attr):
                        val = getattr(idx_obj, attr)
                        raw = val() if callable(val) else val
                        for sym in _liste_cikart(raw):
                            if sym and sym.isalpha() and 3 <= len(sym) <= 6:
                                etiket_map.setdefault(sym, etiket)
                        break
        except Exception:
            pass
    return list(etiket_map.keys()), etiket_map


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
    req = {"Open", "High", "Low", "Close"}
    if not req.issubset(set(d.columns)):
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
    d = d[~d.index.isna()]
    d = d.sort_index()
    d = d[~d.index.duplicated(keep="last")]
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    return d if len(d) >= 45 else None


def periyot_gercek_mi(df, periyot, sembol=""):
    if len(df) < 10:
        return False
    try:
        idx = pd.to_datetime(df.index)
        ns = idx.ASI8 if hasattr(idx, "ASI8") else idx.astype("int64")
        diffs = np.diff(ns) / 1e9
        diffs = diffs[diffs > 0]
        if len(diffs) == 0:
            return True
        med_gun = float(np.median(diffs)) / 86400.0
        print(f"[DEBUG-TF] {sembol} {periyot} n={len(df)} med_gun={med_gun:.3f}", flush=True)
        if periyot == "1d" and not (0.5 <= med_gun <= 6.5):
            return False
        if periyot == "1wk" and not (3.5 <= med_gun <= 14.0):
            return False
        return True
    except Exception:
        return True


def veri_cek(sembol, periyot):
    gecmis = PERIYOT_GECMIS.get(periyot, "1y")
    try:
        if sembol in ("XU100", "XU030", "XUTUM"):
            raw = bp.Index(sembol).history(period=gecmis, interval=periyot)
        else:
            raw = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
        df = df_normalize(raw)
        if df is None:
            return None
        if not periyot_gercek_mi(df, periyot, sembol=sembol):
            print(f"[SKIP-TF] {sembol} {periyot} uyumsuz bar aralığı", flush=True)
            return None
        df = df.tail(BAR_SAYISI).copy()
        print(f"[OK-DATA] {sembol} {periyot} rows={len(df)} last={df.index[-1]}", flush=True)
        return df
    except Exception as e:
        print(f"[VERI-HATA] {sembol} {periyot}: {e}", flush=True)
        return None


def rsi_hesapla(close_series, periyot=14):
    delta = close_series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=periyot, min_periods=periyot).mean()
    avg_loss = loss.rolling(window=periyot, min_periods=periyot).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    son = rsi.iloc[-1]
    return round(float(son), 2) if pd.notna(son) else 0.0


def hacim_orani_hesapla(df, periyot=20):
    if "Volume" not in df.columns or len(df) < periyot + 1:
        return 0.0
    ort = df["Volume"].iloc[-(periyot + 1) : -1].mean()
    son = df["Volume"].iloc[-1]
    if ort and ort > 0:
        return round(float(son / ort), 2)
    return 0.0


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


# ==================== FORMASYON TESPİTİ ====================
def formasyon_bul(df):
    """
    Dönüş: (ad, boyun, hedef, stop, cizgiler, yon) veya None
    """
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in df.index]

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
