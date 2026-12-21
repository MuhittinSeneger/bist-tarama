import json
import os
import re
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

ENDEKSLER = ["XU030", "XU100"]
MIN_RR_ORANI = 1.5
BAR_SAYISI = 120
PERIYOTLAR = ["1d", "1wk"]
PERIYOT_GECMIS = {"1d": "1y", "1wk": "3y"}
PERIYOT_ETIKET = {"1d": "GÜNLÜK", "1wk": "HAFTALIK"}

FIB_ORANLAR = [
    -0.315, -0.214, -0.114, 0.0, 0.114, 0.214,
    0.315, 0.382, 0.5, 0.618, 0.685, 0.786, 0.886, 1.0, 1.214,
]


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


def sembol_listesi_al():
    kodlar = set()

    for fn_name in (
        "ana_pazar",
        "yildiz_pazar",
        "bist_ana_pazar",
        "bist_yildiz_pazar",
        "bist_tickers",
        "tickers",
        "symbols",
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

    if not kodlar:
        aday_urller = [
            "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalari/default.aspx",
        ]
        for url in aday_urller:
            try:
                resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
                if resp.ok and resp.text:
                    for m in re.findall(r"/hisse/([A-Z0-9]{3,6})", resp.text):
                        if _kod_gecerli_mi(m):
                            kodlar.add(m.upper())
            except Exception as e:
                print(f"[WARN] Pazar listesi çekilemedi ({url}): {e}", flush=True)

    hisseler = sorted(k for k in kodlar if k not in ENDEKSLER)
    semboller = list(ENDEKSLER) + hisseler
    print(
        f"[INFO] Taranacak sembol sayısı: {len(semboller)} (Endeks: {len(ENDEKSLER)}, Hisse: {len(hisseler)})",
        flush=True,
    )
    return semboller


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
        ns = idx.to_numpy(dtype="datetime64[ns]").astype("int64")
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
        if sembol in ENDEKSLER:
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
        v1, v2 = float(low[d1]), float(low[d2])
        ara_tepeler = [int(t) for t in tepe_idx if d1 < t < d2]
        if ara_tepeler and 8 <= (d2 - d1) <= 85:
            t_mid = max(ara_tepeler, key=lambda x: high[x])
            boyun = float(high[t_mid])
            fark_pct = abs(v1 - v2) / max(v1, v2)
            if fark_pct <= 0.045 and fiyat >= boyun * 0.96:
                yukseklik = max(boyun - min(v1, v2), fiyat * 0.03)
                hedef = round(boyun + yukseklik, 2)
                stop = round(min(v1, v2) * 0.985, 2)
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
            if fark_pct <= 0.045 and fiyat <= boyun * 1.04:
                yukseklik = max(max(v1, v2) - boyun, fiyat * 0.03)
                hedef = round(boyun - yukseklik, 2)
                stop = round(max(v1, v2) * 1.015, 2)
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
            ):
                yukseklik = max(boyun - v_bas, fiyat * 0.04)
                hedef = round(boyun + yukseklik, 2)
                stop = round(min(v_s1, v_s2) * 0.98, 2)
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
            ):
                yukseklik = max(v_bas - boyun, fiyat * 0.04)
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
        sub_h = high[-pencere:]
        sub_l = low[-pencere:]
        kulp_bar = min(18, max(5, pencere // 7))
        govde_h = sub_h[:-kulp_bar]
        govde_l = sub_l[:-kulp_bar]
        kulp_h = sub_h[-kulp_bar:]
        kulp_l = sub_l[-kulp_bar:]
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
                    and fiyat >= boyun * 0.94
                ):
                    yukseklik = max(boyun - fincan_dip, fiyat * 0.04)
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
        sub_h = high[-pencere:]
        sub_l = low[-pencere:]
        kulp_bar = min(18, max(5, pencere // 7))
        govde_h = sub_h[:-kulp_bar]
        govde_l = sub_l[:-kulp_bar]
        kulp_h = sub_h[-kulp_bar:]
        kulp_l = sub_l[-kulp_bar:]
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
                    and fiyat <= boyun * 1.06
                ):
                    yukseklik = max(fincan_tepe - boyun, fiyat * 0.04)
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

    return None


def fib_sinyal_bul(df, pencere=80):
    if df is None or len(df) < pencere:
        return None
    sub = df.tail(pencere)
    high = sub["High"].to_numpy(dtype=float)
    low = sub["Low"].to_numpy(dtype=float)
    close = sub["Close"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in sub.index]

    i_hi = int(np.argmax(high))
    i_lo = int(np.argmin(low))
    fiyat = float(close[-1])

    # Düşüş bacağına çekilen Fib -> Dip AL / Dönüş
    if i_hi < i_lo:
        hi_val = float(high[i_hi])
        lo_val = float(low[i_lo])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        seviye_0114 = lo_val + fark * 0.114
        seviye_0214 = lo_val + fark * 0.214
        seviye_0618 = lo_val + fark * 0.618
        ext_dip = lo_val - fark * 0.214

        if float(np.min(low[-12:])) <= lo_val * 1.02 and fiyat >= seviye_0114:
            ad = "Fib Dip AL" if fiyat >= seviye_0214 else "Fib Dip AL (Erken)"
            hedef = round(seviye_0618 if seviye_0618 > fiyat * 1.04 else hi_val, 2)
            stop = round(max(lo_val * 0.95, min(lo_val, ext_dip) * 0.985), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_hi], hi_val), (idx_str[i_lo], lo_val)],
                    [(idx_str[i_lo], seviye_0114), (idx_str[-1], seviye_0114)],
                ]
                return (ad, round(seviye_0114, 2), hedef, stop, cizgiler, yon)

    # Yükseliş bacağına çekilen Fib -> Tepe SAT / Red
    if i_lo < i_hi:
        lo_val = float(low[i_lo])
        hi_val = float(high[i_hi])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        seviye_0618 = hi_val - fark * 0.382
        seviye_0786 = hi_val - fark * 0.214
        seviye_0382 = hi_val - fark * 0.618
        ext_tepe = hi_val + fark * 0.214

        if float(np.max(high[-12:])) >= hi_val * 0.98 and fiyat <= seviye_0786:
            ad = "Fib Tepe SAT" if fiyat <= seviye_0618 else "Fib Tepe SAT (Erken)"
            hedef = round(seviye_0382 if seviye_0382 < fiyat * 0.96 else lo_val, 2)
            stop = round(max(hi_val, ext_tepe) * 1.015, 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[i_hi], seviye_0786), (idx_str[-1], seviye_0786)],
                ]
                return (ad, round(seviye_0786, 2), hedef, stop, cizgiler, yon)

    return None


# ==================== GRAFİK ÇİZİMİ ====================
def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon):
    dosya = f"grafik_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
    hacim_var = bool("Volume" in df.columns and float(df["Volume"].fillna(0).sum()) > 0.0)

    mc = mpf.make_marketcolors(
        up="#26a69a", down="#ef5350", edge="inherit", wick="inherit", volume="in"
    )
    style = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, gridstyle=":")

    hlines_dict = dict(
        hlines=[hedef, boyun, stop],
        colors=["#22c55e", "#f59e0b", "#ef4444"],
        linestyle=["--", "-.", "--"],
        linewidths=[1.4, 1.2, 1.4],
    )

    alines_kwargs = {}
    if cizgiler:
        valid_lines = [c for c in cizgiler if isinstance(c, list) and len(c) >= 2]
        if valid_lines:
            alines_kwargs["alines"] = dict(
                alines=valid_lines,
                colors=["#38bdf8"] * len(valid_lines),
                linewidths=[1.6] * len(valid_lines),
                alpha=0.9,
            )

    try:
        mpf.plot(
            df,
            type="candle",
            style=style,
            volume=hacim_var,
            title=f"{sembol} | {etiket} | {formasyon_ad} ({yon}) | Seviye:{boyun} Hedef:{hedef} Stop:{stop}",
            hlines=hlines_dict,
            figsize=(11, 6.5),
            savefig=dict(fname=dosya, dpi=130, bbox_inches="tight"),
            **alines_kwargs,
        )
        return dosya if os.path.exists(dosya) else None
    except Exception as e:
        print(f"[GRAFIK-HATA] {sembol} {periyot}: {e}", flush=True)
        return None


def ozet_tablo_gorseli_olustur(ozet, aktif_sayisi):
    tarih = ozet.get("tarih", tr_simdi().strftime("%Y-%m-%d"))
    yeni = ozet.get("yeni", [])
    basarili = ozet.get("basarili", [])
    stop = ozet.get("stop", [])
    iptal = ozet.get("iptal", [])

    # Klasik formasyonları önce, Fib sinyallerini sonra sırala
    yeni_sirali = sorted(
        yeni,
        key=lambda x: (0 if "Fib" not in str(x.get("formasyon", "")) else 1, str(x.get("sembol", ""))),
    )

    max_yeni_satir = 45
    satirlar = []
    for item in basarili:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), "HEDEF (BAŞARILI)", str(item.get("fiyat", "-"))])
    for item in stop:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), "STOP", str(item.get("fiyat", "-"))])
    for item in iptal:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), "İPTAL", str(item.get("fiyat", "-"))])
    for item in yeni_sirali[:max_yeni_satir]:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), f"YENİ ({item.get('yon', '')})", str(item.get("fiyat", "-"))])
    if len(yeni_sirali) > max_yeni_satir:
        kalan = len(yeni_sirali) - max_yeni_satir
        satirlar.append(["...", "-", f"+{kalan} yeni sinyal daha", "ÖZET", str(len(yeni_sirali))])

    if not satirlar:
        satirlar.append(["-", "-", "Bugün yeni olay yok", "TAKİPTE", str(aktif_sayisi)])

    fig_h = max(4.2, 2.4 + len(satirlar) * 0.36)
    fig, ax = plt.subplots(figsize=(10.8, fig_h))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")

    baslik = f"BIST GÜN SONU FORMASYON ÖZETİ ({tarih})"
    alt = f"Aktif Takip: {aktif_sayisi}  |  Yeni: {len(yeni)}  |  Başarılı: {len(basarili)}  |  Stop: {len(stop)}  |  İptal: {len(iptal)}"
    ax.text(0.5, 0.97, baslik, color="#f8fafc", fontsize=14, fontweight="bold", ha="center", va="top")
    ax.text(0.5, 0.92, alt, color="#94a3b8", fontsize=10, ha="center", va="top")

    kolonlar = ["Sembol", "Periyot", "Sinyal / Formasyon", "Durum", "Fiyat"]
    tablo = ax.table(cellText=satirlar, colLabels=kolonlar, cellLoc="center", loc="center", bbox=[0.03, 0.03, 0.94, 0.84])
    tablo.auto_set_font_size(False)
    tablo.set_fontsize(9.0)

    for (r, c), cell in tablo.get_celld().items():
        cell.set_edgecolor("#334155")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="#e2e8f0", fontweight="bold")
        else:
            durum_txt = satirlar[r - 1][3] if r - 1 < len(satirlar) else ""
            if "HEDEF" in durum_txt:
                bg = "#14532d"
            elif "STOP" in durum_txt:
                bg = "#7f1d1d"
            elif "İPTAL" in durum_txt:
                bg = "#78350f"
            elif durum_txt == "ÖZET":
                bg = "#312e81"
            else:
                bg = "#1e293b" if r % 2 == 0 else "#0f172a"
            cell.set_facecolor(bg)
            cell.set_text_props(color="#f8fafc")

    try:
        plt.savefig(OZET_GORSEL_DOSYASI, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return OZET_GORSEL_DOSYASI if os.path.exists(OZET_GORSEL_DOSYASI) else None
    except Exception as e:
        plt.close(fig)
        print(f"[OZET-GORSEL-HATA] {e}", flush=True)
        return None


# ==================== TELEGRAM ====================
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
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    data = {"chat_id": CHAT_ID, "caption": mesaj[:1024], "parse_mode": "Markdown"}
    return _tg_istek_retry(url, data=data, files={"photo": resim_yolu})


def telegram_mesaj_gonder(mesaj, reply_to_message_id=None):
    if not TOKEN or not CHAT_ID:
        return None
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": mesaj, "parse_mode": "Markdown"}
    if reply_to_message_id:
        payload["reply_to_message_id"] = int(reply_to_message_id)
        payload["allow_sending_without_reply"] = True
    return _tg_istek_retry(url, data=payload)


# ==================== TAKİP & ÖZET ====================
def aktif_formasyonlari_kontrol_et(aktifler, ozet):
    degisen_anahtarlar = []
    for anahtar, kayit in list(aktifler.items()):
        if kayit.get("durum") != "AKTIF":
            continue
        sembol = kayit.get("sembol")
        periyot = kayit.get("periyot")
        if periyot not in PERIYOTLAR:
            continue

        df = veri_cek(sembol, periyot)
        if df is None or df.empty:
            continue

        son_fiyat = float(df["Close"].iloc[-1])
        yon = kayit.get("yon")
        hedef = float(kayit.get("hedef", 0))
        stop = float(kayit.get("stop", 0))
        boyun = float(kayit.get("boyun", 0))
        msg_id = kayit.get("message_id")

        sonuc_durum = None
        if yon == "YUKARI":
            if son_fiyat >= hedef:
                sonuc_durum = "BASARILI"
            elif son_fiyat <= stop:
                sonuc_durum = "STOP"
            elif boyun > 0 and son_fiyat < boyun * 0.93:
                sonuc_durum = "IPTAL"
        elif yon == "ASAGI":
            if son_fiyat <= hedef:
                sonuc_durum = "BASARILI"
            elif son_fiyat >= stop:
                sonuc_durum = "STOP"
            elif boyun > 0 and son_fiyat > boyun * 1.07:
                sonuc_durum = "IPTAL"

        if sonuc_durum:
            kayit["durum"] = sonuc_durum
            kayit["kapanis_fiyat"] = round(son_fiyat, 2)
            kayit["kapanis_zamani"] = tr_simdi().strftime("%Y-%m-%d %H:%M")
            degisen_anahtarlar.append(anahtar)

            etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)
            form_ad = kayit.get("formasyon", "")
            if sonuc_durum == "BASARILI":
                baslik = "✅ *SİNYAL HEDEFİNE ULAŞTI*"
                ozet["basarili"].append({"sembol": sembol, "periyot": etiket_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})
            elif sonuc_durum == "STOP":
                baslik = "🛑 *SİNYAL STOP OLDU*"
                ozet["stop"].append({"sembol": sembol, "periyot": etiket_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})
            else:
                baslik = "⚠️ *SİNYAL İPTAL OLDU*"
                ozet["iptal"].append({"sembol": sembol, "periyot": etiket_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})

            reply_msg = (
                f"{baslik}\n"
                f"• Sembol: *{sembol}* ({etiket_tf})\n"
                f"• Sinyal: *{form_ad}* ({yon})\n"
                f"• Son Fiyat: *{son_fiyat:.2f}* | Seviye: *{boyun:.2f}*\n"
                f"• Hedef: *{hedef:.2f}* | Stop: *{stop:.2f}*"
            )
            telegram_mesaj_gonder(reply_msg, reply_to_message_id=msg_id)
            time.sleep(0.5)

    for k in degisen_anahtarlar:
        aktifler.pop(k, None)


def gun_sonu_raporu_gonder(aktifler, ozet):
    simdi = tr_simdi()
    if ozet.get("rapor_gonderildi"):
        return
    if simdi.weekday() >= 5:
        return
    if (simdi.hour, simdi.minute) < (18, 15):
        return

    aktif_sayisi = sum(1 for v in aktifler.values() if v.get("durum") == "AKTIF")
    gorsel = ozet_tablo_gorseli_olustur(ozet, aktif_sayisi)
    caption = (
        f"📊 *BIST Gün Sonu Özet Raporu* ({ozet.get('tarih')})\n"
        f"Aktif: *{aktif_sayisi}* | Yeni: *{len(ozet.get('yeni', []))}* | "
        f"Başarılı: *{len(ozet.get('basarili', []))}* | Stop: *{len(ozet.get('stop', []))}* | "
        f"İptal: *{len(ozet.get('iptal', []))}*"
    )

    gonderildi = False
    if gorsel:
        mid = telegram_foto_gonder(gorsel, caption)
        gonderildi = mid is not None
    if not gonderildi:
        mid = telegram_mesaj_gonder(caption)
        gonderildi = mid is not None

    if gonderildi:
        ozet["rapor_gonderildi"] = True
        json_kaydet(OZET_DOSYASI, ozet)


def _sinyal_isle(df, sembol, periyot, sonuc, kategori, aktifler, ozet):
    formasyon_ad, boyun, hedef, stop, cizgiler, yon = sonuc
    fiyat = float(df["Close"].iloc[-1])
    _, _, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
    anahtar = f"{sembol}_{periyot}_{kategori}_{formasyon_ad}_{yon}"

    mevcut = aktifler.get(anahtar)
    if mevcut and mevcut.get("durum") == "AKTIF":
        return

    rsi = rsi_hesapla(df["Close"])
    hacim_orani = hacim_orani_hesapla(df)
    etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)

    grafik_yolu = grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon)
    ikon = "📐" if kategori == "FIBO" else "📈"
    mesaj = (
        f"{ikon} *{sembol}* (*{etiket_tf}*)\n"
        f"• {kategori}: *{formasyon_ad}* ({yon})\n"
        f"• Fiyat: *{fiyat:.2f}* | Seviye: *{boyun:.2f}*\n"
        f"• Hedef: *{hedef:.2f}* | Stop: *{stop:.2f}* | R/R: *{rr}*\n"
        f"• RSI(14): *{rsi}* | Hacim Oranı: *{hacim_orani}x*"
    )

    msg_id = telegram_foto_gonder(grafik_yolu, mesaj) if grafik_yolu else telegram_mesaj_gonder(mesaj)
    if msg_id:
        aktifler[anahtar] = {
            "sembol": sembol,
            "periyot": periyot,
            "kategori": kategori,
            "formasyon": formasyon_ad,
            "yon": yon,
            "boyun": boyun,
            "hedef": hedef,
            "stop": stop,
            "giris_fiyat": round(fiyat, 2),
            "tarih": tr_simdi().strftime("%Y-%m-%d %H:%M"),
            "durum": "AKTIF",
            "message_id": msg_id,
        }
        ozet["yeni"].append({
            "sembol": sembol,
            "periyot": etiket_tf,
            "formasyon": formasyon_ad,
            "yon": yon,
            "fiyat": round(fiyat, 2),
        })
        json_kaydet(TAKIP_DOSYASI, aktifler)
        json_kaydet(OZET_DOSYASI, ozet)
        time.sleep(1.2)


# ==================== ANA TARAMA ====================
def tara():
    print(f"[BASLANGIC] {tr_simdi().strftime('%Y-%m-%d %H:%M:%S')} TSİ", flush=True)
    if not TOKEN or not CHAT_ID:
        print("[HATA] TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID eksik.", flush=True)
        return

    aktifler = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()

    aktif_formasyonlari_kontrol_et(aktifler, ozet)

    semboller = sembol_listesi_al()
    for sembol in semboller:
        for periyot in PERIYOTLAR:
            df = veri_cek(sembol, periyot)
            if df is None:
                continue

            form_sonuc = formasyon_bul(df)
            if form_sonuc:
                _sinyal_isle(df, sembol, periyot, form_sonuc, "FORMASYON", aktifler, ozet)

            fib_sonuc = fib_sinyal_bul(df)
            if fib_sonuc:
                _sinyal_isle(df, sembol, periyot, fib_sonuc, "FIBO", aktifler, ozet)

    json_kaydet(TAKIP_DOSYASI, aktifler)
    json_kaydet(OZET_DOSYASI, ozet)

    gun_sonu_raporu_gonder(aktifler, ozet)
    print("[BITIS] Tarama tamamlandı.", flush=True)


if __name__ == "__main__":
    tara()
