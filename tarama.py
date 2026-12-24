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
ARSIV_DOSYASI = "islem_arsivi.json"
PERYODIK_GORSEL_DOSYASI = "periyodik_performans.png"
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
        "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    return df_4h.tail(BAR_SAYISI).copy() if len(df_4h) >= 50 else None

def temel_veri_al(sembol):
    if sembol in ENDEKSLER:
        return "-", "-", None
    try:
        info = getattr(bp.Ticker(sembol), "info", {}) or {}
        fk = info.get("trailingPE") or info.get("pe") or info.get("fk")
        pddd = info.get("priceToBook") or info.get("pb") or info.get("pddd")
        fk_str = f"{float(fk):.2f}" if fk else "-"
        pddd_val = float(pddd) if pddd is not None else None
        pddd_str = f"{pddd_val:.2f}" if pddd_val is not None else "-"
        return fk_str, pddd_str, pddd_val
    except Exception:
        return "-", "-", None

def spek_veya_sig_mi(df_1d, pddd_val=None):
    if df_1d is None or len(df_1d) < 20:
        return True
    if pddd_val is not None and (pddd_val <= 0 or pddd_val > 20.0):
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

def endeks_durumu_al():
    df_xu = veri_cek("XU100", "1d", tail_limit=60)
    if df_xu is None or len(df_xu) < 20:
        return True, 0.0
    son = float(df_xu["Close"].iloc[-1])
    onc = float(df_xu["Close"].iloc[-2])
    deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
    ema20 = float(df_xu["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    uygun = (son >= ema20) and (deg > -1.5)
    return uygun, round(deg, 2)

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

def kalite_puani_hesapla(hacim_orani, rsi, xu_uygun, mtf_uyumlu, pddd_val):
    puan = 3
    if hacim_orani >= 2.0:
        puan += 3
    elif hacim_orani >= 1.5:
        puan += 2
    elif hacim_orani >= 1.3:
        puan += 1
    if xu_uygun:
        puan += 2
    if mtf_uyumlu:
        puan += 1
    if 48 <= rsi <= 68:
        puan += 1
    if pddd_val is not None and 0.5 <= pddd_val <= 8.0:
        puan += 1
    return min(puan, 10)

# ==================== FORMASYON TESPİTİ ====================
def formasyon_bul(df):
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
                stop = round(max(min(v1, v2) * 0.985, fiyat * (1.0 - MAX_STOP_PCT)), 2)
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
                stop = round(min(max(v1, v2) * 1.015, fiyat * (1.0 + MAX_STOP_PCT)), 2)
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
                stop = round(max(min(v_s1, v_s2) * 0.98, fiyat * (1.0 - MAX_STOP_PCT)), 2)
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
                stop = round(max(v_s1, v_s2) * 1.02, 2)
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
                    stop = round(kulp_dip * 0.98, 2)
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
                    stop = round(kulp_tepe * 1.02, 2)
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
                        stop = round(min(ld2, alt_guncel) * 0.985, 2)
                    else:
                        hedef = round(boyun_seviye - yukseklik, 2)
                        stop = round(max(ht2, ust_guncel) * 1.015, 2)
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
                    stop = round(son_dip * 0.98, 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        cizgiler = [
                            [(idx_str[t1], ht1), (idx_str[-1], round(kirilim_seviye, 2))],
                        ]
                        return ("Düşen Trend Kırılımı", round(kirilim_seviye, 2), hedef, stop, cizgiler, yon)
    return None

# ==================== FİBONACCİ SİNYAL TESPİTİ ====================
def fib_sinyal_bul(df, pencere=80):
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
            stop = round(lo_val * 0.975, 2)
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
            stop = round(fib_0618 * 0.975, 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[i_hi], fib_0500), (idx_str[-1], fib_0500)],
                ]
                return ("Fib Golden Zone AL", round(fib_0500, 2), hedef, stop, cizgiler, yon)
        if float(np.max(high[-12:])) >= hi_val * 0.98 and fib_0382 * 0.988 <= fiyat <= fib_0382 * 1.006:
            hedef = round(fib_0786 if fib_0786 < fiyat * 0.945 else lo_val, 2)
            stop = round(hi_val * 1.02, 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[i_hi], fib_0382), (idx_str[-1], fib_0382)],
                ]
                return ("Fib Tepe SAT", round(fib_0382, 2), hedef, stop, cizgiler, yon)
    return None

# ==================== KOYU TERMİNAL + MSNGR SİNYAL KARTI GRAFİK ====================
def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon, durum_etiket, rr, rsi, hacim_orani, skor=7, fk_str="-", pddd_str="-"):
    dosya = f"grafik_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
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
        fig_mpf.text(0.055, 0.945, f"{sembol}  |  {etiket}  |  {formasyon_ad} ({yon}) • {durum_etiket}", color="#ffffff", fontsize=10.2, fontweight="bold")
        fig_mpf.text(0.675, 0.945, "[1S / 4S / G] MSNGR BOT", color="#ffffff", fontsize=9.2, fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor="#38bdf8"))
        fig_mpf.text(0.37, 0.52, "MSNGR", fontsize=95, fontweight="bold", color="#ffffff", alpha=0.055, ha="center", va="center", rotation=22)
        ax_card = fig_mpf.add_axes([0.72, 0.08, 0.255, 0.82])
        ax_card.set_facecolor(bg_kart)
        ax_card.set_xticks([])
        ax_card.set_yticks([])
        for spine in ax_card.spines.values():
            spine.set_edgecolor(border_renk)
            spine.set_linewidth(1.2)
        ax_card.text(0.06, 0.945, "((•)) MSNGR SİNYAL KARTI", color="#ffffff", fontsize=10.2, fontweight="bold", ha="left", va="center")
        skor_bg = "#15803d" if skor >= 8 else ("#b45309" if skor >= 6 else "#475569")
        ax_card.text(0.94, 0.945, f" ★ {skor}/10 ", color="#ffffff", fontsize=8.8, fontweight="bold", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.25", facecolor=skor_bg, edgecolor="none"))
        hero_box = patches.FancyBboxPatch((0.05, 0.81), 0.90, 0.095, boxstyle="round,pad=0.01", facecolor=bg_kutu, edgecolor=border_renk, linewidth=1.0)
        ax_card.add_patch(hero_box)
        ax_card.text(0.09, 0.858, f"{fiyat:.2f} TL", color="#ffffff", fontsize=16, fontweight="bold", ha="left", va="center")
        deg_bg = "#16a34a" if degisim_pct >= 0 else "#dc2626"
        deg_ok = "▲" if degisim_pct >= 0 else "▼"
        ax_card.text(0.91, 0.858, f" %{degisim_pct:+.2f} {deg_ok} ", color="#ffffff", fontsize=9.5, fontweight="bold", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.32", facecolor=deg_bg, edgecolor="none"))
        durum_bg = "#16a34a" if "TAM KIRILIM" in durum_etiket else "#d97706"
        ax_card.text(0.06, 0.755, "Durum:", color="#cbd5e1", fontsize=8.8, ha="left", va="center")
        ax_card.text(0.24, 0.755, f" ● {durum_etiket} ", color="#ffffff", fontsize=7.6, fontweight="bold", ha="left", va="center", bbox=dict(boxstyle="round,pad=0.28", facecolor=durum_bg, edgecolor="none"))
        ax_card.text(0.06, 0.70, "Formasyon:", color="#cbd5e1", fontsize=8.8, ha="left", va="center")
        ax_card.text(0.34, 0.70, f"{formasyon_ad} ({yon})", color="#38bdf8", fontsize=8.8, fontweight="bold", ha="left", va="center")
        bar_y = 0.585
        ax_card.plot([0.07, 0.93], [bar_y, bar_y], color="#334155", linewidth=5.0, solid_capstyle="round")
        aralik = abs(hedef - stop) if abs(hedef - stop) > 1e-6 else 1.0
        oran = np.clip(abs(fiyat - stop) / aralik, 0.05, 0.95)
        fiyat_x = 0.07 + oran * 0.86
        ax_card.plot([0.07, fiyat_x], [bar_y, bar_y], color="#22c55e", linewidth=5.0, solid_capstyle="round")
        ax_card.plot(fiyat_x, bar_y, marker="o", markersize=8, color="#ffffff", markeredgecolor="#22c55e", markeredgewidth=2)
        ax_card.text(fiyat_x, bar_y + 0.035, f"Giriş: {fiyat:.2f}", color="#ffffff", fontsize=8.5, fontweight="bold", ha="center")
        ax_card.text(0.07, bar_y - 0.04, f"Stop: {stop:.2f}", color="#ef4444", fontsize=8.0, fontweight="bold", ha="left")
        ax_card.text(0.93, bar_y - 0.04, f"Hedef: {hedef:.2f}", color="#22c55e", fontsize=8.0, fontweight="bold", ha="right")
        hedef_pct = ((hedef - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
        stop_pct = ((stop - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
        seviyeler = [
            ("Kırılım Eşiği:", f"{boyun:.2f} TL", "#ffffff", 0.475),
            ("Teorik Hedef (%100):", f"{hedef:.2f} TL (%{hedef_pct:+.2f})", "#22c55e", 0.420),
            ("Stop Seviyesi (%3):", f"{stop:.2f} TL (%{stop_pct:+.2f})", "#ef4444", 0.365),
        ]
        for lbl, val, clr, yp in seviyeler:
            ax_card.text(0.06, yp, lbl, color="#cbd5e1", fontsize=8.8, ha="left", va="center")
            ax_card.text(0.94, yp, val, color=clr, fontsize=8.8, fontweight="bold", ha="right", va="center")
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
            ax_card.text(kx + 0.03, ky + 0.062, k_baslik, color="#cbd5e1", fontsize=7.8, ha="left", va="center")
            ax_card.text(kx + 0.03, ky + 0.025, k_deger, color="#ffffff", fontsize=10.5, fontweight="bold", ha="left", va="center")
        ax_card.text(0.06, 0.04, f"MSNGR • {tr_simdi().strftime('%d.%m.%Y %H:%M')}\nYatırım tavsiyesi değildir.", color="#ffffff", fontsize=7.5, ha="left", va="center")
        fig_mpf.savefig(dosya, dpi=140, bbox_inches="tight", facecolor=bg_ana)
        plt.close(fig_mpf)
        return dosya if os.path.exists(dosya) else None
    except Exception as e:
        print(f"[GRAFIK-HATA] {sembol} {periyot}: {e}", flush=True)
        return None

# ==================== SABAH BÜLTENİ & ÖZET PANOSU ====================
def sabah_bulteni_olustur_ve_gonder(semboller, tedbirli_sayisi, ozet, xu100_durum_txt="XU100: Nötr", xu100_renk="#38bdf8"):
    simdi_str = tr_simdi().strftime("%d.%m.%Y %H:%M")
    endeks_kartlar = []
    sektor_notlari = [(f"● {xu100_durum_txt}", xu100_renk)]
    for kod, ad in [("XU100", "XU100"), ("XU030", "XU030"), ("XBANK", "BANKACILIK (XBANK)"), ("XUSIN", "SANAYİ (XUSIN)")]:
        df_e = veri_cek(kod, "1d")
        if df_e is not None and len(df_e) >= 20:
            son_c = float(df_e["Close"].iloc[-1])
            onc_c = float(df_e["Close"].iloc[-2])
            deg = ((son_c - onc_c) / onc_c * 100.0) if onc_c > 0 else 0.0
            ema20_v = float(df_e["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
            endeks_kartlar.append((kod, f"{son_c:,.0f} (%{deg:+.2f})", "#22c55e" if deg >= 0 else "#ef4444"))
            if kod in ("XBANK", "XUSIN"):
                durum_e = "EMA20 Üzeri Güçlü" if son_c > ema20_v else "EMA20 Altı Zayıf"
                sektor_notlari.append((f"{'●' if son_c > ema20_v else '○'} {ad} • {durum_e}", "#22c55e" if son_c > ema20_v else "#f59e0b"))
    hazir_listesi = []
    fibo_listesi = []
    for sembol in semboller:
        if sembol in ENDEKSLER:
            continue
        df_1d = veri_cek(sembol, "1d")
        if df_1d is None or spek_veya_sig_mi(df_1d):
            continue
        df_1h = veri_cek(sembol, "1h")
        veriler = {"G": df_1d, "4S": saatlikten_4s_uret(df_1h), "1S": df_1h}
        for kisa_tf, df in veriler.items():
            if df is None:
                continue
            fiyat = float(df["Close"].iloc[-1])
            f_res = formasyon_bul(df)
            if f_res and f_res[5] == "YUKARI":
                boyun = f_res[1]
                fark_p = (fiyat - boyun) / boyun * 100.0
                if -1.0 <= fark_p <= 0.8:
                    hazir_listesi.append((abs(fark_p), f"○ {sembol} ({kisa_tf}) • {f_res[0]} • %{fark_p:+.2f}"))
            fib_res = fib_sinyal_bul(df)
            if fib_res and fib_res[5] == "YUKARI":
                boyun = fib_res[1]
                fark_p = (fiyat - boyun) / boyun * 100.0
                if -1.0 <= fark_p <= 0.8:
                    fibo_listesi.append((abs(fark_p), f"○ {sembol} ({kisa_tf}) • {fib_res[0]} • %{fark_p:+.2f}"))
    hazir_sirali = [x[1] for x in sorted(hazir_listesi, key=lambda z: z[0])]
    fibo_sirali = [x[1] for x in sorted(fibo_listesi, key=lambda z: z[0])]
    sektor_ve_fibo = [s[0] for s in sektor_notlari] + fibo_sirali
    LIMIT_SABAH = 18
    max_s = max(len(hazir_sirali), len(sektor_ve_fibo), 7)
    gosterilen_s = min(max_s, LIMIT_SABAH)
    fig_h = max(6.8, 2.8 + gosterilen_s * 0.34)
    fig = plt.figure(figsize=(14.5, fig_h), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")
    fig.text(0.5, 0.48, "MSNGR", fontsize=115, fontweight="bold", color="#ffffff", alpha=0.045, ha="center", va="center", rotation=22, zorder=1)
    ax.text(0.03, 0.94, "MSNGR • SEANS ÖNCESİ İZLEME LİSTESİ (09:30)", color="#ffffff", fontsize=15, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.94, f"MSNGR PRO  |  {simdi_str}", color="#ffffff", fontsize=10.5, fontweight="bold", ha="right", va="center")
    x_pos = 0.03
    for kod, val_str, clr in endeks_kartlar:
        ax.text(
            x_pos, 0.865, f"  {kod}: {val_str}  ", color="#ffffff", fontsize=9.8, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=clr, edgecolor="#334155")
        )
        x_pos += 0.23
    sutunlar = [
        (f"KIRILIMA ÇOK YAKIN ADAYLAR ({len(hazir_sirali)})", hazir_sirali, "#22c55e", 0.03),
        (f"SEKTÖR & FİBONACCİ DESTEKLERİ ({len(fibo_sirali)})", sektor_ve_fibo, "#38bdf8", 0.355),
        ("SABAH TARAMA & RİSK KURALLARI", [
            f"🚫 Elenen Tedbirli Hisse: {tedbirli_sayisi}",
            "🛡️ Maksimum Stop Tavanı: %3.0 (Sabit)",
            "🎯 Hedef Takibi: %100 Teorik Hedef",
            "📊 Filtre: Kırılım (%0.6) + Hacim (1.3x+)",
            "💎 Kalite: PD/DD (0-20) + 30M+ TL Hacim",
            "⏰ Öğle Karnesi: 13:02 TSİ",
            "⏰ Gün Sonu Özeti: 18:15 TSİ",
        ], "#f59e0b", 0.68),
    ]
    for baslik_s, liste_s, renk_s, x0 in sutunlar:
        rect = plt.Rectangle((x0, 0.11), 0.29, 0.69, facecolor="#111827", edgecolor="#334155", linewidth=1.0, alpha=0.92, zorder=2)
        ax.add_patch(rect)
        serit = plt.Rectangle((x0, 0.11), 0.005, 0.69, facecolor=renk_s, edgecolor="none", zorder=3)
        ax.add_patch(serit)
        ax.text(x0 + 0.015, 0.765, baslik_s, color="#ffffff", fontsize=9.6, fontweight="bold", ha="left", va="center", zorder=4)
        ax.plot([x0 + 0.01, x0 + 0.28], [0.74, 0.74], color="#334155", linewidth=0.9, zorder=4)
        y_s = 0.705
        if not liste_s:
            ax.text(x0 + 0.015, y_s, "Kritere uygun aday bulunmadı", color="#cbd5e1", fontsize=9.0, ha="left", va="center", zorder=4)
        else:
            for item_txt in liste_s[:LIMIT_SABAH]:
                ax.text(x0 + 0.015, y_s, item_txt[:42], color="#ffffff", fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=4)
                y_s -= 0.032
            if len(liste_s) > LIMIT_SABAH:
                ax.text(x0 + 0.015, y_s, f"... ve +{len(liste_s) - LIMIT_SABAH} aday daha", color="#ffffff", fontsize=8.2, style="italic", ha="left", va="center", zorder=4)
    ax.text(
        0.5, 0.045,
        "○ Kırılıma Çok Yakın   ● Güçlü Sektör   •   1S: Saatlik  |  4S: 4 Saatlik  |  G: Günlük   •   MSNGR Otomatik Sabah Bülteni • Yatırım tavsiyesi değildir.",
        color="#ffffff", fontsize=8.6, ha="center", va="center"
    )
    try:
        plt.savefig(SABAH_GORSEL_DOSYASI, dpi=140, bbox_inches="tight", facecolor="#0b1120")
        plt.close(fig)
        if os.path.exists(SABAH_GORSEL_DOSYASI):
            caption = f"🌅 *MSNGR Sabah Seansı İzleme Listesi* ({ozet.get('tarih')})\nAçılışa hazır adaylar ve sektör görünümü eklidir."
            mid = telegram_foto_gonder(SABAH_GORSEL_DOSYASI, caption)
            if mid:
                ozet["sabah_gonderildi"] = True
                json_kaydet(OZET_DOSYASI, ozet)
    except Exception as e:
        plt.close(fig)
        print(f"[SABAH-BULTEN-HATA] {e}", flush=True)

def ozet_tablo_gorseli_olustur(ozet, aktifler, rapor_baslik="GÜN SONU ÖZET KARNESİ (18:15)"):
    simdi_str = tr_simdi().strftime("%d.%m.%Y %H:%M")
    yeni = ozet.get("yeni", [])
    basarili = ozet.get("basarili", [])
    stop = ozet.get("stop", [])
    iptal = ozet.get("iptal", [])

    kat_ucgen, kat_klasik, kat_fibo, kat_sonuc = [], [], [], []

    for _, kayit in aktifler.items():
        if kayit.get("durum") != "AKTIF" or kayit.get("yon") != "YUKARI":
            continue
        sembol = kayit.get("sembol", "")
        kisa_tf = PERIYOT_KISA.get(kayit.get("periyot", "1d"), "G")
        f_ad = str(kayit.get("formasyon", ""))
        ikon = "●" if kayit.get("asama") == "TEYITLI" else "○"

        giris = float(kayit.get("giris_fiyat", 0))
        guncel = float(kayit.get("son_fiyat", giris))
        kz_pct = ((guncel - giris) / giris) * 100.0 if giris > 0 else 0.0

        renk = "#22c55e" if kz_pct >= 0 else "#ef4444"
        metin_sol = f"{ikon} {sembol} ({kisa_tf}) • {f_ad} •"
        metin_sag = f"%{kz_pct:+.2f}"
        eleman = (kz_pct, metin_sol, metin_sag, renk)

        if any(k in f_ad for k in ("Üçgen", "Kama", "Düşen Trend")):
            kat_ucgen.append(eleman)
        elif "Fib" in f_ad:
            kat_fibo.append(eleman)
        else:
            kat_klasik.append(eleman)

    kat_ucgen.sort(key=lambda x: x[0], reverse=True)
    kat_klasik.sort(key=lambda x: x[0], reverse=True)
    kat_fibo.sort(key=lambda x: x[0], reverse=True)

    for item in basarili:
        kat_sonuc.append((f"🎯 {item.get('sembol')} ({item.get('periyot_kisa', 'G')}) • HEDEF TAMAM • {item.get('fiyat')}", "#22c55e"))
    for item in stop:
        kat_sonuc.append((f"🛑 {item.get('sembol')} ({item.get('periyot_kisa', 'G')}) • STOP • {item.get('fiyat')}", "#ef4444"))
    for item in iptal:
        kat_sonuc.append((f"⚠️ {item.get('sembol')} ({item.get('periyot_kisa', 'G')}) • İPTAL • {item.get('fiyat')}", "#f59e0b"))

    aktif_sayisi = len(kat_ucgen) + len(kat_klasik) + len(kat_fibo)
    max_satir = max(len(kat_ucgen), len(kat_klasik), len(kat_fibo), len(kat_sonuc), 4)
    fig_h = max(6.2, 2.6 + max_satir * 0.24)
    satir_adimi = 0.58 / max(max_satir, 1)

    fig = plt.figure(figsize=(14.5, fig_h), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    fig.text(0.5, 0.48, "MSNGR", fontsize=115, fontweight="bold", color="#ffffff", alpha=0.045, ha="center", va="center", rotation=22, zorder=1)
    ax.text(0.03, 0.94, f"MSNGR • BIST {rapor_baslik}", color="#ffffff", fontsize=15, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.94, f"MSNGR PRO  |  {simdi_str}", color="#ffffff", fontsize=10.5, fontweight="bold", ha="right", va="center")

    kpi_bilgiler = [
        (f"Aktif Alış Takip: {aktif_sayisi}", "#1e3a8a", 0.03),
        (f"Yeni Alım: {len(yeni)}", "#0e7490", 0.23),
        (f"Hedef Tamam: {len(basarili)}", "#15803d", 0.40),
        (f"Stop: {len(stop)}", "#b91c1c", 0.59),
        (f"İptal: {len(iptal)}", "#b45309", 0.74),
    ]
    for metin, bg_renk, x_bas in kpi_bilgiler:
        ax.text(
            x_bas, 0.865, f"  {metin}  ", color="#ffffff", fontsize=9.8, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=bg_renk, edgecolor="#ffffff", linewidth=0.6)
        )

    kolonlar = [
        ("DÜŞEN TREND & ÜÇGEN", kat_ucgen, "#22c55e", 0.03, True),
        ("TOBO, İKİLİ DİP & KULP", kat_klasik, "#22c55e", 0.27, True),
        ("FİBONACCİ BÖLGESİ", kat_fibo, "#38bdf8", 0.51, True),
        ("GÜN İÇİ PERFORMANS", kat_sonuc, "#f59e0b", 0.75, False),
    ]
    for baslik_k, liste, serit_renk, x0, performans_kolonu in kolonlar:
        genislik = 0.22
        rect = plt.Rectangle((x0, 0.11), genislik, 0.69, facecolor="#111827", edgecolor="#334155", linewidth=1.0, alpha=0.92, zorder=2)
        ax.add_patch(rect)
        serit = plt.Rectangle((x0, 0.11), 0.005, 0.69, facecolor=serit_renk, edgecolor="none", zorder=3)
        ax.add_patch(serit)
        ax.text(x0 + 0.015, 0.765, f"{baslik_k} ({len(liste)})", color="#ffffff", fontsize=9.6, fontweight="bold", ha="left", va="center", zorder=4)
        ax.plot([x0 + 0.01, x0 + genislik - 0.01], [0.74, 0.74], color="#334155", linewidth=0.9, zorder=4)
        y_satir = 0.710
        if not liste:
            ax.text(x0 + 0.015, y_satir, "Henüz kayıt yok", color="#cbd5e1", fontsize=8.8, ha="left", va="center", zorder=4)
        else:
            for eleman in liste:
                if performans_kolonu:
                    _, m_sol, m_sag, p_renk = eleman
                    ax.text(x0 + 0.013, y_satir, m_sol[:31], color="#ffffff", fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=4)
                    ax.text(x0 + genislik - 0.010, y_satir, m_sag, color=p_renk, fontsize=8.2, fontweight="bold", ha="right", va="center", zorder=4)
                else:
                    txt, c_renk = eleman
                    ax.text(x0 + 0.014, y_satir, txt[:38], color=c_renk, fontsize=8.2, fontweight="bold", ha="left", va="center", zorder=4)
                y_satir -= satir_adimi

    ax.text(
        0.5, 0.045,
        "● Tam Kırılım Anı   ○ Kırılım Eşiğinde (Onaylı)   🎯 Hedef Tamam   •   1S: Saatlik  |  4S: 4 Saatlik  |  G: Günlük   •   MSNGR Otomatik Tarama",
        color="#ffffff", fontsize=8.6, ha="center", va="center"
    )
    try:
        plt.savefig(OZET_GORSEL_DOSYASI, dpi=140, bbox_inches="tight", facecolor="#0b1120")
        plt.close(fig)
        return OZET_GORSEL_DOSYASI if os.path.exists(OZET_GORSEL_DOSYASI) else None
    except Exception as e:
        plt.close(fig)
        print(f"[OZET-GORSEL-HATA] {e}", flush=True)
        return None

def arsiv_islem_ekle(kayit, sonuc_durum, kapanis_fiyat):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    giris = float(kayit.get("giris_fiyat", 0))
    kz_pct = ((kapanis_fiyat - giris) / giris * 100.0) if giris > 0 else 0.0
    arsiv.append({
        "sembol": kayit.get("sembol"),
        "periyot": kayit.get("periyot", "1d"),
        "periyot_kisa": PERIYOT_KISA.get(kayit.get("periyot", "1d"), "G"),
        "formasyon": kayit.get("formasyon"),
        "giris_fiyat": round(giris, 2),
        "kapanis_fiyat": round(kapanis_fiyat, 2),
        "kz_pct": round(kz_pct, 2),
        "durum": sonuc_durum,
        "tarih": tr_simdi().strftime("%Y-%m-%d"),
    })
    json_kaydet(ARSIV_DOSYASI, arsiv)

def periyodik_performans_gorseli_olustur(gun_sayisi=7, baslik="HAFTALIK PERFORMANS KARNESİ"):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    sinir_tarih = (tr_simdi() - timedelta(days=gun_sayisi)).strftime("%Y-%m-%d")
    kayitlar = [x for x in arsiv if x.get("tarih", "") >= sinir_tarih]

    basarili = [x for x in kayitlar if x.get("durum") == "BASARILI"]
    stop = [x for x in kayitlar if x.get("durum") == "STOP"]
    net_islem = len(basarili) + len(stop)
    basari_orani = (len(basarili) / net_islem * 100.0) if net_islem > 0 else 0.0
    ort_getiri = (sum(x.get("kz_pct", 0) for x in kayitlar) / len(kayitlar)) if kayitlar else 0.0

    sirali = sorted(kayitlar, key=lambda x: x.get("kz_pct", 0), reverse=True)
    satir_sayisi = max(len(sirali), 4)
    fig_h = max(6.0, 2.8 + satir_sayisi * 0.26)
    satir_adimi = 0.58 / max(satir_sayisi, 1)

    fig = plt.figure(figsize=(13.5, fig_h), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    simdi_str = tr_simdi().strftime("%d.%m.%Y %H:%M")
    fig.text(0.5, 0.48, "MSNGR", fontsize=110, fontweight="bold", color="#ffffff", alpha=0.045, ha="center", va="center", rotation=22)
    ax.text(0.03, 0.94, f"MSNGR • BIST {baslik}", color="#ffffff", fontsize=15, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.94, f"MSNGR PRO  |  {simdi_str}", color="#ffffff", fontsize=10.5, fontweight="bold", ha="right", va="center")

    kpi_bilgiler = [
        (f"Toplam Kapanan: {len(kayitlar)}", "#1e3a8a", 0.03),
        (f"Hedef Tamam: {len(basarili)}", "#15803d", 0.23),
        (f"Stop: {len(stop)}", "#b91c1c", 0.41),
        (f"Başarı Oranı: %{basari_orani:.1f}", "#0e7490", 0.54),
        (f"Ort. Getiri: %{ort_getiri:+.2f}", "#15803d" if ort_getiri >= 0 else "#b91c1c", 0.74),
    ]
    for metin, bg_renk, x_bas in kpi_bilgiler:
        ax.text(
            x_bas, 0.865, f"  {metin}  ", color="#ffffff", fontsize=9.6, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=bg_renk, edgecolor="#ffffff", linewidth=0.6)
        )

    rect = plt.Rectangle((0.03, 0.10), 0.94, 0.70, facecolor="#111827", edgecolor="#334155", linewidth=1.0, alpha=0.92)
    ax.add_patch(rect)
    ax.text(0.05, 0.765, "HİSSE & FORMASYON", color="#38bdf8", fontsize=9.8, fontweight="bold", ha="left", va="center")
    ax.text(0.42, 0.765, "GİRİŞ -> KAPANIŞ", color="#38bdf8", fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(0.65, 0.765, "DURUM", color="#38bdf8", fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(0.82, 0.765, "TARİH", color="#38bdf8", fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(0.95, 0.765, "NET KÂR / ZARAR", color="#38bdf8", fontsize=9.8, fontweight="bold", ha="right", va="center")
    ax.plot([0.04, 0.96], [0.74, 0.74], color="#334155", linewidth=1.0)

    y_satir = 0.710
    if not sirali:
        ax.text(0.05, y_satir, "Bu dönem içinde kapanan işlem kaydı bulunmuyor.", color="#cbd5e1", fontsize=9.2, ha="left", va="center")
    else:
        for item in sirali:
            kz = float(item.get("kz_pct", 0))
            durum = item.get("durum", "")
            renk = "#22c55e" if kz >= 0 else "#ef4444"
            ikon = "🎯" if durum == "BASARILI" else ("🛑" if durum == "STOP" else "⚠️")
            sol_txt = f"{ikon} {item.get('sembol')} ({item.get('periyot_kisa', 'G')}) • {item.get('formasyon')}"
            fiyat_txt = f"{item.get('giris_fiyat')} TL -> {item.get('kapanis_fiyat')} TL"
            ax.text(0.05, y_satir, sol_txt[:45], color="#ffffff", fontsize=8.5, fontweight="bold", ha="left", va="center")
            ax.text(0.42, y_satir, fiyat_txt, color="#cbd5e1", fontsize=8.5, ha="center", va="center")
            ax.text(0.65, y_satir, durum, color=renk, fontsize=8.5, fontweight="bold", ha="center", va="center")
            ax.text(0.82, y_satir, item.get("tarih", ""), color="#94a3b8", fontsize=8.3, ha="center", va="center")
            ax.text(0.95, y_satir, f"%{kz:+.2f}", color=renk, fontsize=8.8, fontweight="bold", ha="right", va="center")
            y_satir -= satir_adimi

    ax.text(0.5, 0.045, "MSNGR Otomatik Performans Arşivi • Kârdan Zarara Sıralı • Yatırım tavsiyesi değildir.", color="#ffffff", fontsize=8.6, ha="center", va="center")
    try:
        plt.savefig(PERYODIK_GORSEL_DOSYASI, dpi=140, bbox_inches="tight", facecolor="#0b1120")
        plt.close(fig)
        return PERYODIK_GORSEL_DOSYASI if os.path.exists(PERYODIK_GORSEL_DOSYASI) else None
    except Exception as e:
        plt.close(fig)
        print(f"[PERIYODIK-GORSEL-HATA] {e}", flush=True)
        return None


# ==================== TELEGRAM & TAKİP ====================
def _tg_istek_retry(url, data=None, files=None, deneme=3):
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
    url = "https://api." + f"telegram.org/bot{TOKEN}/sendPhoto"
    data = {"chat_id": CHAT_ID, "caption": mesaj[:1024], "parse_mode": "Markdown"}
    return _tg_istek_retry(url, data=data, files={"photo": resim_yolu})

def telegram_mesaj_gonder(mesaj, reply_to_message_id=None):
    if not TOKEN or not CHAT_ID:
        return None
    url = "https://api." + f"telegram.org/bot{TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": mesaj, "parse_mode": "Markdown"}
    if reply_to_message_id:
        payload["reply_to_message_id"] = int(reply_to_message_id)
        payload["allow_sending_without_reply"] = True
    return _tg_istek_retry(url, data=payload)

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
            df = saatlikten_4s_uret(veri_cek(sembol, "1h"))
        else:
            df = veri_cek(sembol, periyot)
        if df is None or len(df) < 2:
            continue
        son_fiyat = float(df["Close"].iloc[-1])
        kayit["son_fiyat"] = round(son_fiyat, 2)
        kapanis_fiyat = float(df["Close"].iloc[-2])
        yon = kayit.get("yon")
        hedef = float(kayit.get("hedef", 0))
        stop = float(kayit.get("stop", 0))
        boyun = float(kayit.get("boyun", 0))
        giris = float(kayit.get("giris_fiyat", son_fiyat))
        msg_id = kayit.get("message_id")
        etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)
        kisa_tf = PERIYOT_KISA.get(periyot, "G")
        form_ad = kayit.get("formasyon", "")

        # 1. Ön Uyarı -> Teyitli Kırılım
        if kayit.get("asama") == "ON_UYARI" and boyun > 0:
            if son_fiyat >= boyun:
                kayit["asama"] = "TEYITLI"
                teyit_msg = (
                    f"🟢 *TEYİTLİ KIRILIM ONAYI* (MSNGR)\n"
                    f"• Sembol: *{sembol}* ({etiket_tf})\n"
                    f"• Sinyal: *{form_ad}* ({yon})\n"
                    f"• Fiyat: *{son_fiyat:.2f}* | Kırılım: *{boyun:.2f}*\n"
                    f"• Hedef: *{hedef:.2f}* | Stop: *{stop:.2f}*"
                )
                telegram_mesaj_gonder(teyit_msg, reply_to_message_id=msg_id)
                time.sleep(0.5)

        # 2. İz Süren Stop (Breakeven: +%3 kâra geçince stopu maliyete çek)
        if not kayit.get("maliyete_cekildi") and giris > 0:
            if son_fiyat >= giris * 1.03 and stop < giris:
                kayit["stop"] = round(giris, 2)
                kayit["maliyete_cekildi"] = True
                stop = kayit["stop"]
                telegram_mesaj_gonder(
                    f"🛡️ *STOP MALİYETİNE ÇEKİLDİ* (MSNGR)\n"
                    f"• *{sembol}* ({etiket_tf}) +%3 kâra ulaştı.\n"
                    f"• Yeni Stop: *{stop:.2f} TL* (Risk Sıfırlandı)",
                    reply_to_message_id=msg_id,
                )
                time.sleep(0.4)
                continue

        # 3. %100 Teorik Hedef ve Güncel Fiyat Stop Kontrolü
        sonuc_durum, durum_detay = None, ""
        if son_fiyat >= hedef:
            sonuc_durum, durum_detay = "BASARILI", "HEDEF TAMAM"
        elif son_fiyat <= stop:
            sonuc_durum, durum_detay = "STOP", "STOP"
        elif boyun > 0 and kapanis_fiyat < boyun * 0.95:
            sonuc_durum, durum_detay = "IPTAL", "İPTAL"

        if sonuc_durum:
            kayit["durum"] = sonuc_durum
            kayit["kapanis_fiyat"] = round(son_fiyat, 2)
            kayit["kapanis_zamani"] = tr_simdi().strftime("%Y-%m-%d %H:%M")
            degisen_anahtarlar.append(anahtar)
            arsiv_islem_ekle(kayit, sonuc_durum, son_fiyat)

            if sonuc_durum == "BASARILI":
                baslik = f"🎯 *HEDEFE GELDİ ({durum_detay})*"
                ozet["basarili"].append({"sembol": sembol, "periyot": etiket_tf, "periyot_kisa": kisa_tf, "formasyon": form_ad, "durum_detay": durum_detay, "fiyat": round(son_fiyat, 2)})
            elif sonuc_durum == "STOP":
                baslik = "🛑 *SİNYAL STOP OLDU*"
                ozet["stop"].append({"sembol": sembol, "periyot": etiket_tf, "periyot_kisa": kisa_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})
            else:
                baslik = "⚠️ *SİNYAL İPTAL OLDU*"
                ozet["iptal"].append({"sembol": sembol, "periyot": etiket_tf, "periyot_kisa": kisa_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})
            reply_msg = (
                f"{baslik}\n"
                f"• Sembol: *{sembol}* ({etiket_tf})\n"
                f"• Sinyal: *{form_ad}* ({yon})\n"
                f"• Son Fiyat: *{son_fiyat:.2f}* | Kırılım: *{boyun:.2f}*\n"
                f"• Teorik Hedef: *{hedef:.2f}* | Stop: *{stop:.2f}*"
            )
            telegram_mesaj_gonder(reply_msg, reply_to_message_id=msg_id)
            time.sleep(0.5)

    for k in degisen_anahtarlar:
        aktifler.pop(k, None)

def gun_sonu_raporu_gonder(aktifler, ozet):
    simdi = tr_simdi()
    manuel_mi = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    if manuel_mi:
        aktif_sayisi = sum(1 for v in aktifler.values() if v.get("durum") == "AKTIF" and v.get("yon") == "YUKARI")
        gorsel = ozet_tablo_gorseli_olustur(ozet, aktifler, rapor_baslik="MANUEL TEST ÖZET KARNESİ")
        caption = f"📊 *MSNGR Test Özet Raporu* ({simdi.strftime('%d.%m.%Y %H:%M')})\nAktif Alış Takip: *{aktif_sayisi}*"
        if gorsel:
            telegram_foto_gonder(gorsel, caption)
        return
    if simdi.weekday() >= 5:
        return
    aktif_sayisi = sum(1 for v in aktifler.values() if v.get("durum") == "AKTIF" and v.get("yon") == "YUKARI")
    if (13, 0) <= (simdi.hour, simdi.minute) <= (14, 30) and not ozet.get("ogle_gonderildi"):
        gorsel = ozet_tablo_gorseli_olustur(ozet, aktifler, rapor_baslik="SABAH SEANSI KARNESİ (13:02)")
        caption = f"📊 *MSNGR Sabah Seansı Özeti* ({ozet.get('tarih')})\nAktif Alış Takip: *{aktif_sayisi}* | Yeni Alım: *{len(ozet.get('yeni', []))}* | Hedef Tamam: *{len(ozet.get('basarili', []))}*"
        mid = telegram_foto_gonder(gorsel, caption) if gorsel else telegram_mesaj_gonder(caption)
        if mid:
            ozet["ogle_gonderildi"] = True
            json_kaydet(OZET_DOSYASI, ozet)
    if (simdi.hour, simdi.minute) >= (18, 15) and not ozet.get("rapor_gonderildi"):
        gorsel = ozet_tablo_gorseli_olustur(ozet, aktifler, rapor_baslik="GÜN SONU ÖZET KARNESİ (18:15)")
        caption = (
            f"📊 *MSNGR Gün Sonu Özet Raporu* ({ozet.get('tarih')})\n"
            f"Aktif Alış Takip: *{aktif_sayisi}* | Yeni Alım: *{len(ozet.get('yeni', []))}* | "
            f"Hedef Tamam: *{len(ozet.get('basarili', []))}* | Stop: *{len(ozet.get('stop', []))}*"
        )
        mid = telegram_foto_gonder(gorsel, caption) if gorsel else telegram_mesaj_gonder(caption)
        if mid:
            ozet["rapor_gonderildi"] = True
            json_kaydet(OZET_DOSYASI, ozet)
         # Cuma günleri 18:15 sonrası Haftalık Performans Karnesi
 if simdi.weekday() == 4 and (simdi.hour, simdi.minute) >= (18, 15) and not ozet.get("haftalik_gonderildi"):
     h_gorsel = periyodik_performans_gorseli_olustur(gun_sayisi=7, baslik="HAFTALIK PERFORMANS KARNESİ")
     if h_gorsel:
         mid = telegram_foto_gonder(h_gorsel, f"📅 *MSNGR Haftalık Performans Karnesi* ({ozet.get('tarih')})")
         if mid:
             ozet["haftalik_gonderildi"] = True
             json_kaydet(OZET_DOSYASI, ozet)

 # Ayın son günü 18:15 sonrası Aylık Performans Karnesi
 yarin = simdi + timedelta(days=1)
 if yarin.day == 1 and (simdi.hour, simdi.minute) >= (18, 15) and not ozet.get("aylik_gonderildi"):
     a_gorsel = periyodik_performans_gorseli_olustur(gun_sayisi=31, baslik="AYLIK PERFORMANS KARNESİ")
     if a_gorsel:
         mid = telegram_foto_gonder(a_gorsel, f"🗓️ *MSNGR Aylık Performans Karnesi* ({simdi.strftime('%m/%Y')})")
         if mid:
             ozet["aylik_gonderildi"] = True
             json_kaydet(OZET_DOSYASI, ozet)


def _sinyal_isle(df, sembol, periyot, sonuc, kategori, aktifler, ozet, xu100_guclu=True, gunluk_ema20_ustu=True):
    formasyon_ad, boyun, hedef, stop, cizgiler, yon = sonuc
    fiyat = float(df["Close"].iloc[-1])
    if yon == "YUKARI" and not xu100_guclu:
        return
    if yon == "YUKARI" and periyot in ("1h", "4h") and not gunluk_ema20_ustu:
        return
    max_stop_pct = 0.030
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
    bugun_kayitli = any(
        x.get("sembol") == sembol and x.get("periyot_kisa") == PERIYOT_KISA.get(periyot) and x.get("formasyon") == formasyon_ad
        for x in ozet.get("yeni", [])
    )
    if bugun_kayitli:
        return
    hacim_orani = hacim_orani_hesapla(df)
    filtre_ok, kirilim_etiket = sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani, sembol=sembol)
    if not filtre_ok:
        return
    fk_str, pddd_str, pddd_val = temel_veri_al(sembol)
    if sembol not in ENDEKSLER and pddd_val is not None:
        if pddd_val <= 0 or pddd_val > 20.0:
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
    etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)
    kisa_tf = PERIYOT_KISA.get(periyot, "G")
    asama = "TEYITLI" if "TAM KIRILIM" in kirilim_etiket else "ON_UYARI"
    durum_ikon = "🟢" if asama == "TEYITLI" else "🟡"
    pano_ikon = "●" if asama == "TEYITLI" else "○"
    fark_pct = ((fiyat - boyun) / boyun * 100.0) if boyun > 0 else 0.0
    grafik_yolu = grafik_ciz(
        df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon,
        kirilim_etiket, rr, rsi, hacim_orani, skor=skor, fk_str=fk_str, pddd_str=pddd_str
    )

    # AŞAĞI YÖNLÜ İSE SADECE PORTFÖY KORUMA/SATIŞ UYARISI AT, TAKİP VE KAR/ZARAR LİSTESİNE EKLEME
    if yon == "ASAGI":
        uyari_mesaj = (
            f"⚠️ *DÜŞÜŞ / SATIŞ BASKISI UYARISI* (MSNGR)\n"
            f"• *{sembol}* (*{etiket_tf}*) | *{kirilim_etiket}* | ★ *{skor}/10*\n"
            f"• {kategori}: *{formasyon_ad}* (Aşağı Kırılım)\n"
            f"• Fiyat: *{fiyat:.2f}* | Destek/Boyun: *{boyun:.2f}* (%{fark_pct:+.2f})\n"
            f"• Olası Düşüş Hedefi: *{hedef:.2f}* | İptal/Stop: *{stop:.2f}*\n"
            f"• RSI(14): *{rsi}* | Hacim: *{hacim_orani}x*\n"
            f"📌 _Portföyde varsa koruma/satış değerlendirilebilir; nakitteyseniz dönüş sinyali beklenmelidir._"
        )
        mid = telegram_foto_gonder(grafik_yolu, uyari_mesaj) if grafik_yolu else telegram_mesaj_gonder(uyari_mesaj)
        if mid:
            uyari_listesi.append(anahtar)
            json_kaydet(OZET_DOSYASI, ozet)
            time.sleep(1.2)
        return

    # YUKARI YÖNLÜ ALIM SİNYALİ (TAKİP + KARNE DAHİL)
    mesaj = (
        f"{durum_ikon} *{sembol}* (*{etiket_tf}*) | *{kirilim_etiket}* | ★ *{skor}/10*\n"
        f"• {kategori}: *{formasyon_ad}* ({yon})\n"
        f"• Fiyat: *{fiyat:.2f}* | Kırılım Eşiği: *{boyun:.2f}* (%{fark_pct:+.2f})\n"
        f"• Hedef (%100): *{hedef:.2f}* | Stop (%3): *{stop:.2f}* | R/R: *{rr}*\n"
        f"• RSI(14): *{rsi}* | Hacim: *{hacim_orani}x* | PD/DD: *{pddd_str}*"
    )
    msg_id = telegram_foto_gonder(grafik_yolu, mesaj) if grafik_yolu else telegram_mesaj_gonder(mesaj)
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
        time.sleep(1.2)

# ==================== ANA TARAMA (PARALEL HIZLANDIRILMIŞ) ====================
def xu100_trend_durumu():
    df_xu = veri_cek("XU100", "1d")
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
    df_1d = veri_cek(sembol, "1d")
    if df_1d is None:
        return sembol, bulunanlar, True
    if sembol not in ENDEKSLER and spek_veya_sig_mi(df_1d):
        return sembol, bulunanlar, True
    ema20_1d = float(df_1d["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    gunluk_ema20_ustu = float(df_1d["Close"].iloc[-1]) >= ema20_1d
    df_1h = veri_cek(sembol, "1h")
    veriler = {
        "1h": df_1h,
        "4h": saatlikten_4s_uret(df_1h),
        "1d": df_1d,
    }
    for periyot, df in veriler.items():
        if df is None:
            continue
        form_sonuc = formasyon_bul(df)
        if form_sonuc:
            bulunanlar.append((df, periyot, form_sonuc, "FORMASYON"))
        fib_sonuc = fib_sinyal_bul(df)
        if fib_sonuc:
            bulunanlar.append((df, periyot, fib_sonuc, "FIBO"))
    return sembol, bulunanlar, gunluk_ema20_ustu

def tara():
    simdi = tr_simdi()
    manuel_mi = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    seans_acik_mi = (simdi.weekday() < 5) and ((9, 25) <= (simdi.hour, simdi.minute) <= (18, 30))
    print(f"[BASLANGIC] {simdi.strftime('%Y-%m-%d %H:%M:%S')} TSİ | Manuel={manuel_mi}", flush=True)
    if not TOKEN or not CHAT_ID:
        print("[HATA] TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID eksik.", flush=True)
        return
    if not manuel_mi and not seans_acik_mi:
        print("[BILGI] Borsa kapalı, otomatik tarama atlandı.", flush=True)
        return
    aktifler = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()
    semboller, tedbirli_sayisi = sembol_listesi_al()
    xu100_guclu, xu100_txt, xu100_renk = xu100_trend_durumu()
    if not manuel_mi and simdi.weekday() < 5 and (9, 25) <= (simdi.hour, simdi.minute) <= (9, 55):
        if not ozet.get("sabah_gonderildi"):
            sabah_bulteni_olustur_ve_gonder(semboller, tedbirli_sayisi, ozet, xu100_txt, xu100_renk)
        print("[BITIS] Sabah bülteni kontrolü tamamlandı.", flush=True)
        return
    aktif_formasyonlari_kontrol_et(aktifler, ozet)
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
    gun_sonu_raporu_gonder(aktifler, ozet)
    print("[BITIS] Tarama tamamlandı.", flush=True)

if __name__ == "__main__":
    tara()
