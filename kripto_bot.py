import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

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
TOPIC_KRIPTO_ID = 4  # Kripto Formasyon Tarama Sekmesi ID'si

KRIPTO_TAKIP_DOSYASI = "kripto_aktif_formasyonlar.json"
KRIPTO_OZET_DOSYASI = "kripto_gunluk_ozet.json"
KRIPTO_ARSIV_DOSYASI = "kripto_islem_arsivi.json"

BINANCE_BASE_URLS = [
    "https://" + "data-api.binance.vision",
    "https://binance.com",
]

MIN_24S_USDT_HACIM = 2_500_000   # 2.5 Milyon USDT üzeri en likit coinler taranır
MAX_COIN_SAYISI = 120
MIN_RR_ORANI = 3.00              # Risk/Ödül en az 1:3.00 (Stopun en az 3 katı hedef)
MIN_HACIM_ORANI = 1.35           # Kırılım mumu 20 barlık ortalamanın en az %35 üzerinde olmalı
KIRILIM_ALT_YAKINLIK_PCT = 0.010 # Kırılıma %1 yaklaşanları yakalar
KIRILIM_UST_TOLERANS_PCT = 0.020 # Kırılımı en fazla %2 geçmiş olanları alır

PERIYOTLAR = ["1h", "4h", "1d"]
PERIYOT_MAX_STOP = {"15m": 0.010, "1h": 0.018, "4h": 0.028, "1d": 0.040}
PERIYOT_MIN_HEDEF_PCT = {"15m": 0.015, "1h": 0.025, "4h": 0.040, "1d": 0.060}
PERIYOT_ETIKET = {"15m": "15 DK", "1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}
PERIYOT_KISA = {"15m": "15D", "1h": "1S", "4h": "4S", "1d": "G"}
BAR_SAYISI = 120

HARIC_STABLE = {
    "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "DAIUSDT",
    "EURUSDT", "AEURUSDT", "BUSDUSDT", "USTCUSDT", "USDEUSDT",
    "BFUSDUSDT", "USD1USDT", "XUSDUSDT", "RLUSDUSDT", "USDGUSDT",
    "XAUTUSDT", "PAXGUSDT",
}
MAJOR_COINLER = {
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "AVAXUSDT", "ADAUSDT", "DOGEUSDT",
}


def tr_simdi():
    return datetime.now(timezone(timedelta(hours=3)))


def fiyat_fmt(val):
    v = float(val)
    if v >= 1000:
        return f"{v:,.2f}"
    elif v >= 1:
        return f"{v:.4f}".rstrip("0").rstrip(".")
    elif v >= 0.01:
        return f"{v:.5f}".rstrip("0").rstrip(".")
    else:
        return f"{v:.7f}".rstrip("0").rstrip(".")


def json_yukle(dosya, varsayilan):
    if not os.path.exists(dosya):
        return varsayilan
    try:
        with open(dosya, "r", encoding="utf-8") as f:
            veri = json.load(f)
        return veri if isinstance(veri, type(varsayilan)) else varsayilan
    except Exception:
        return varsayilan


def json_kaydet(dosya, veri):
    try:
        with open(dosya, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[JSON-HATA] {e}", flush=True)


def kripto_arsiv_ekle(sembol, periyot, yon, formasyon, giris, cikis, getiri_pct, durum):
    arsiv = json_yukle(KRIPTO_ARSIV_DOSYASI, [])
    arsiv.append({
        "tarih": tr_simdi().strftime("%Y-%m-%d"),
        "saat": tr_simdi().strftime("%H:%M"),
        "sembol": sembol.replace("USDT", ""),
        "periyot": periyot,
        "yon": yon,
        "formasyon": formasyon,
        "giris": round(float(giris), 6),
        "cikis": round(float(cikis), 6),
        "getiri_pct": round(float(getiri_pct), 2),
        "durum": durum,
    })
    json_kaydet(KRIPTO_ARSIV_DOSYASI, arsiv)


def binance_get(path, params=None):
    for base in BINANCE_BASE_URLS:
        try:
            r = requests.get(f"{base}{path}", params=params, timeout=12)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue
    return None


def likit_usdt_pariteleri_al():
    data = binance_get("/api/v3/ticker/24hr")
    if not isinstance(data, list):
        return ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "AVAXUSDT"]

    uygunlar = []
    for item in data:
        sym = str(item.get("symbol", ""))
        # Çince veya ASCII dışı karakterli pariteleri ele (Font kutucuk hatasını önler)
        if not sym.isascii() or not sym.isalnum():
            continue
        if not sym.endswith("USDT") or sym in HARIC_STABLE:
            continue
        if any(sym.endswith(x) for x in ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")):
            continue
        try:
            hacim_usdt = float(item.get("quoteVolume", 0))
            son_fiyat = float(item.get("lastPrice", 0))
            if hacim_usdt >= MIN_24S_USDT_HACIM and son_fiyat > 0:
                uygunlar.append((sym, hacim_usdt))
        except Exception:
            continue

    uygunlar.sort(key=lambda x: x[1], reverse=True)
    secilen = [x[0] for x in uygunlar[:MAX_COIN_SAYISI]]
    print(f"[KRIPTO] Taranacak likit USDT parite sayısı: {len(secilen)}", flush=True)
    print(f"[KRIPTO] Taranan coinler: {', '.join(secilen)}", flush=True)
    return secilen


def kline_cek(sembol, periyot, limit=BAR_SAYISI):
    raw = binance_get("/api/v3/klines", {"symbol": sembol, "interval": periyot, "limit": limit})
    if not isinstance(raw, list) or len(raw) < 50:
        return None
    try:
        df = pd.DataFrame(raw, columns=[
            "open_time", "Open", "High", "Low", "Close", "Volume",
            "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
        ])
        df.index = pd.to_datetime(df["open_time"], unit="ms") + timedelta(hours=3)
        for c in ["Open", "High", "Low", "Close", "Volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df if len(df) >= 50 else None
    except Exception:
        return None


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
    return round(float(son), 2) if pd.notna(son) else 50.0


def hacim_orani_hesapla(df, periyot=20):
    if len(df) < periyot + 1:
        return 0.0
    ort = df["Volume"].iloc[-(periyot + 1):-1].mean()
    son = df["Volume"].iloc[-1]
    return round(float(son / ort), 2) if (ort and ort > 0) else 0.0


def yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot="1h", major_mi=False):
    if fiyat <= 0 or hedef <= 0 or stop <= 0:
        return False, None, None
    if hedef > fiyat > stop:
        yon = "LONG"
    elif hedef < fiyat < stop:
        yon = "SHORT"
    else:
        return False, None, None

    risk = abs(fiyat - stop)
    odul = abs(hedef - fiyat)
    if risk <= 0:
        return False, None, None

    hedef_pct = odul / fiyat
    min_hedef = PERIYOT_MIN_HEDEF_PCT.get(periyot, 0.025)
    if major_mi:
        min_hedef *= 0.50  # Majör coinlerde daha düşük volatiliteye uyum için %50 esneklik
    if hedef_pct < min_hedef:
        return False, None, None

    rr = round(odul / risk, 2)
    min_rr = 2.40 if major_mi else MIN_RR_ORANI
    return rr >= min_rr, yon, rr


def sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani, major_mi=False):
    min_hacim = 1.05 if major_mi else MIN_HACIM_ORANI
    if hacim_orani < min_hacim or boyun <= 0 or len(df) < 2:
        return False, ""
    if yon == "LONG":
        if not (boyun * (1.0 - KIRILIM_ALT_YAKINLIK_PCT) <= fiyat <= boyun * (1.0 + KIRILIM_UST_TOLERANS_PCT)):
            return False, ""
        return True, ("KIRILIMA ÇOK YAKIN" if fiyat < boyun else "TAM KIRILIM ANINDA")
    elif yon == "SHORT":
        if not (boyun * (1.0 - KIRILIM_UST_TOLERANS_PCT) <= fiyat <= boyun * (1.0 + KIRILIM_ALT_YAKINLIK_PCT)):
            return False, ""
        return True, ("KIRILIMA ÇOK YAKIN" if fiyat > boyun else "TAM KIRILIM ANINDA")
    return False, ""


def formasyon_bul(df, periyot="1h"):
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.018)
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in df.index]
    n = len(df)
    fiyat = float(close[-1])

    tepe_idx = argrelextrema(high, np.greater_equal, order=5)[0]
    dip_idx = argrelextrema(low, np.less_equal, order=5)[0]
    if len(tepe_idx) < 2 or len(dip_idx) < 2:
        return None

    # 1. İkili Dip (LONG)
    d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
    v1, v2 = float(low[d1]), float(low[d2])
    ara_tepeler = [int(t) for t in tepe_idx if d1 < t < d2]
    if ara_tepeler and 8 <= (d2 - d1) <= 85:
        t_mid = max(ara_tepeler, key=lambda x: high[x])
        boyun = float(high[t_mid])
        if abs(v1 - v2) / max(v1, v2) <= 0.045 and boyun * 0.992 <= fiyat <= boyun * 1.012:
            yukseklik = max(boyun - min(v1, v2), fiyat * 0.04)
            hedef = boyun + yukseklik
            stop = max(min(v1, v2) * 0.985, fiyat * (1.0 - max_stop_pct))
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                cizgiler = [[(idx_str[d1], v1), (idx_str[t_mid], boyun), (idx_str[d2], v2)], [(idx_str[t_mid], boyun), (idx_str[-1], boyun)]]
                return ("İkili Dip", boyun, hedef, stop, cizgiler, yon)

    # 2. İkili Tepe (SHORT)
    t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
    v1, v2 = float(high[t1]), float(high[t2])
    ara_dipler = [int(d) for d in dip_idx if t1 < d < t2]
    if ara_dipler and 8 <= (t2 - t1) <= 85:
        d_mid = min(ara_dipler, key=lambda x: low[x])
        boyun = float(low[d_mid])
        if abs(v1 - v2) / max(v1, v2) <= 0.045 and boyun * 0.988 <= fiyat <= boyun * 1.008:
            yukseklik = max(max(v1, v2) - boyun, fiyat * 0.04)
            hedef = boyun - yukseklik
            stop = min(max(v1, v2) * 1.015, fiyat * (1.0 + max_stop_pct))
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                cizgiler = [[(idx_str[t1], v1), (idx_str[d_mid], boyun), (idx_str[t2], v2)], [(idx_str[d_mid], boyun), (idx_str[-1], boyun)]]
                return ("İkili Tepe", boyun, hedef, stop, cizgiler, yon)

    # 3. TOBO (LONG)
    if len(dip_idx) >= 3:
        s1, bas, s2 = int(dip_idx[-3]), int(dip_idx[-2]), int(dip_idx[-1])
        v_s1, v_bas, v_s2 = float(low[s1]), float(low[bas]), float(low[s2])
        t_sol = [int(t) for t in tepe_idx if s1 < t < bas]
        t_sag = [int(t) for t in tepe_idx if bas < t < s2]
        if t_sol and t_sag and (s2 - s1) <= 100:
            p1, p2 = max(t_sol, key=lambda x: high[x]), max(t_sag, key=lambda x: high[x])
            boyun = (float(high[p1]) + float(high[p2])) / 2.0
            if v_bas < v_s1 * 0.96 and v_bas < v_s2 * 0.96 and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12 and boyun * 0.992 <= fiyat <= boyun * 1.012:
                hedef = boyun + max(boyun - v_bas, fiyat * 0.04)
                stop = max(min(v_s1, v_s2) * 0.98, fiyat * (1.0 - max_stop_pct))
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
                if ok:
                    cizgiler = [[(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)], [(idx_str[p1], float(high[p1])), (idx_str[p2], float(high[p2]))]]
                    return ("TOBO", boyun, hedef, stop, cizgiler, yon)

    # 4. OBO (SHORT)
    if len(tepe_idx) >= 3:
        s1, bas, s2 = int(tepe_idx[-3]), int(tepe_idx[-2]), int(tepe_idx[-1])
        v_s1, v_bas, v_s2 = float(high[s1]), float(high[bas]), float(high[s2])
        d_sol = [int(d) for d in dip_idx if s1 < d < bas]
        d_sag = [int(d) for d in dip_idx if bas < d < s2]
        if d_sol and d_sag and (s2 - s1) <= 100:
            k1, k2 = min(d_sol, key=lambda x: low[x]), min(d_sag, key=lambda x: low[x])
            boyun = (float(low[k1]) + float(low[k2])) / 2.0
            if v_bas > v_s1 * 1.04 and v_bas > v_s2 * 1.04 and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12 and boyun * 0.988 <= fiyat <= boyun * 1.008:
                hedef = boyun - max(v_bas - boyun, fiyat * 0.04)
                stop = min(max(v_s1, v_s2) * 1.02, fiyat * (1.0 + max_stop_pct))
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
                if ok:
                    cizgiler = [[(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)], [(idx_str[k1], float(low[k1])), (idx_str[k2], float(low[k2]))]]
                    return ("OBO", boyun, hedef, stop, cizgiler, yon)

    # 5. Üçgen & Kama Formasyonları (LONG & SHORT)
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
                form_ad, boyun_seviye, yon_aday = "Yükselen Üçgen", ust_guncel, "LONG"
            elif alt_yatay and ust_egim < 0 and alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                form_ad, boyun_seviye, yon_aday = "Alçalan Üçgen", alt_guncel, "SHORT"
            elif ust_egim < 0 and alt_egim > 0:
                if ust_guncel * 0.994 <= fiyat <= ust_guncel * 1.012:
                    form_ad, boyun_seviye, yon_aday = "Simetrik Üçgen", ust_guncel, "LONG"
                elif alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                    form_ad, boyun_seviye, yon_aday = "Simetrik Üçgen", alt_guncel, "SHORT"
            elif ust_egim < 0 and alt_egim < 0 and abs(ust_egim) > abs(alt_egim) * 1.15 and ust_guncel * 0.994 <= fiyat <= ust_guncel * 1.012:
                form_ad, boyun_seviye, yon_aday = "Alçalan Kama", ust_guncel, "LONG"
            elif ust_egim > 0 and alt_egim > 0 and alt_egim > ust_egim * 1.15 and alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                form_ad, boyun_seviye, yon_aday = "Yükselen Kama", alt_guncel, "SHORT"

            if form_ad and boyun_seviye:
                yukseklik = max(genislik_bas * 0.85, fiyat * 0.04)
                if yon_aday == "LONG":
                    hedef = boyun_seviye + yukseklik
                    stop = max(min(ld2, alt_guncel) * 0.985, fiyat * (1.0 - max_stop_pct))
                else:
                    hedef = boyun_seviye - yukseklik
                    stop = min(max(ht2, ust_guncel) * 1.015, fiyat * (1.0 + max_stop_pct))
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
                if ok:
                    cizgiler = [[(idx_str[t1], ht1), (idx_str[-1], ust_guncel)], [(idx_str[d1], ld1), (idx_str[-1], alt_guncel)]]
                    return (form_ad, boyun_seviye, hedef, stop, cizgiler, yon)

    # 6. Düşen Trend Kırılımı (LONG)
    ht1, ht2 = float(high[t1]), float(high[t2])
    if 8 <= (t2 - t1) <= 95 and ht1 > ht2 * 1.03 and t2 < (n - 2):
        egim = (ht2 - ht1) / float(t2 - t1)
        if not any(float(close[k]) > (ht1 + egim * (k - t1)) * 1.008 for k in range(t1 + 1, t2)):
            kirilim_seviye = ht1 + egim * ((n - 1) - t1)
            if kirilim_seviye > 0 and kirilim_seviye * 0.994 <= fiyat <= kirilim_seviye * 1.012:
                ara_dipler = [float(low[d]) for d in dip_idx if t1 <= d < n]
                son_dip = min(ara_dipler) if ara_dipler else float(np.min(low[t1:]))
                hedef = max(ht1, kirilim_seviye + (ht1 - son_dip) * 0.65)
                stop = max(son_dip * 0.98, fiyat * (1.0 - max_stop_pct))
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
                if ok:
                    return ("Düşen Trend Kırılımı", kirilim_seviye, hedef, stop, [[(idx_str[t1], ht1), (idx_str[-1], kirilim_seviye)]], yon)

    return None


def fib_sinyal_bul(df, pencere=80, periyot="1h"):
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.018)
    if len(df) < pencere:
        return None
    sub = df.tail(pencere)
    high, low, close = sub["High"].to_numpy(dtype=float), sub["Low"].to_numpy(dtype=float), sub["Close"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in sub.index]
    i_hi, i_lo = int(np.argmax(high)), int(np.argmin(low))
    fiyat = float(close[-1])

    if i_hi < i_lo:
        hi_val, lo_val = float(high[i_hi]), float(low[i_lo])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        tetik = lo_val + fark * 0.214
        if float(np.min(low[-12:])) <= lo_val * 1.025 and tetik * 0.994 <= fiyat <= tetik * 1.012:
            hedef = lo_val + fark * 0.618
            stop = max(lo_val * 0.975, fiyat * (1.0 - max_stop_pct))
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                return ("Fib Dip Bölgesi LONG", tetik, hedef, stop, [[(idx_str[i_hi], hi_val), (idx_str[i_lo], lo_val)]], yon)

    if i_lo < i_hi:
        lo_val, hi_val = float(low[i_lo]), float(high[i_hi])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        fib_0382 = hi_val - fark * 0.382
        fib_0500 = hi_val - fark * 0.500
        fib_0618 = hi_val - fark * 0.618
        if fib_0618 * 0.985 <= float(np.min(low[-6:])) <= fib_0500 * 1.015 and fib_0500 * 0.994 <= fiyat <= fib_0500 * 1.012:
            hedef = hi_val
            stop = max(fib_0618 * 0.975, fiyat * (1.0 - max_stop_pct))
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                return ("Fib Golden Zone LONG", fib_0500, hedef, stop, [[(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)]], yon)
        if float(np.max(high[-12:])) >= hi_val * 0.98 and fib_0382 * 0.988 <= fiyat <= fib_0382 * 1.006:
            hedef = hi_val - fark * 0.786
            stop = min(hi_val * 1.02, fiyat * (1.0 + max_stop_pct))
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                return ("Fib Tepe Reddi SHORT", fib_0382, hedef, stop, [[(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)]], yon)

    return None


def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon, durum_etiket, rr, rsi, hacim_orani, skor):
    dosya = f"kripto_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
    fiyat = float(df["Close"].iloc[-1])
    yon_renk = "#22c55e" if yon == "LONG" else "#ef4444"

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
        y_on_right=True,
        rc={"axes.edgecolor": border_renk, "xtick.color": "#94a3b8", "ytick.color": "#94a3b8"},
    )

    ema20 = df["Close"].ewm(span=20, adjust=False).mean()
    ema50 = df["Close"].ewm(span=50, adjust=False).mean()
    rsi_ser = rsi_serisi_hesapla(df["Close"], 14)

    mum_min = float(df["Low"].min())
    mum_max = float(df["High"].max())
    mum_aralik = max(mum_max - mum_min, fiyat * 0.002)

    y_alt_sinir = min(mum_min, boyun, stop) - mum_aralik * 0.18
    y_ust_sinir = max(mum_max, boyun, stop) + mum_aralik * 0.18

    hedef_gorunur = (y_alt_sinir <= hedef <= y_ust_sinir) or (abs(hedef - fiyat) <= mum_aralik * 1.4)
    if hedef_gorunur:
        y_alt_sinir = min(y_alt_sinir, hedef - mum_aralik * 0.12)
        y_ust_sinir = max(y_ust_sinir, hedef + mum_aralik * 0.12)
        h_vals = [hedef, boyun, stop]
        h_cols = ["#22c55e", "#f59e0b", "#ef4444"]
        h_styles = ["--", "-.", "--"]
        h_widths = [1.4, 1.3, 1.4]
    else:
        h_vals = [boyun, stop]
        h_cols = ["#f59e0b", "#ef4444"]
        h_styles = ["-.", "--"]
        h_widths = [1.3, 1.4]

    addplots = [
        mpf.make_addplot(ema20, panel=0, color="#38bdf8", width=1.4),
        mpf.make_addplot(ema50, panel=0, color="#f59e0b", width=1.4),
        mpf.make_addplot(rsi_ser, panel=2, color="#818cf8", width=1.2, ylabel="RSI"),
    ]
    hlines_dict = dict(
        hlines=h_vals,
        colors=h_cols,
        linestyle=h_styles,
        linewidths=h_widths,
    )

    fig_mpf, axes = mpf.plot(
        df,
        type="candle",
        style=style,
        volume=True,
        addplot=addplots,
        hlines=hlines_dict,
        panel_ratios=(5.5, 1.5, 1.4),
        xlim=(-1, len(df) + 5),
        ylim=(y_alt_sinir, y_ust_sinir),
        update_width_config=dict(candle_linewidth=1.1, candle_width=0.62),
        figsize=(14.2, 7.4),
        returnfig=True,
    )
    fig_mpf.patch.set_facecolor(bg_ana)

    if not hedef_gorunur:
        ok_yon = "▲" if yon == "LONG" else "▼"
        y_etiket_pos = 0.93 if yon == "LONG" else 0.05
        axes[0].text(
            0.985,
            y_etiket_pos,
            f"{ok_yon} 1. Hedef: {fiyat_fmt(hedef)} $",
            transform=axes[0].transAxes,
            color="#ffffff",
            fontsize=8.5,
            fontweight="bold",
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#15803d", edgecolor="#4ade80", linewidth=1.0),
        )

    if cizgiler:
        for c in cizgiler:
            if len(c) >= 2:
                xs = df.index.get_indexer([pd.Timestamp(p[0]) for p in c], method="nearest")
                ys = [float(p[1]) for p in c]
                axes[0].plot(xs, ys, color="#38bdf8", linewidth=1.9, alpha=0.95)

    for ax_sub in axes:
        pos = ax_sub.get_position()
        ax_sub.set_position([0.02, pos.y0, 0.635, pos.height])
        ax_sub.set_xlim(-1, len(df) + 6)

    for ax_sub in axes:
        ax_sub.yaxis.tick_right()
        ax_sub.yaxis.set_label_position("right")
        ax_sub.tick_params(axis="y", labelleft=False, labelright=True, colors="#cbd5e1", labelsize=8.5, pad=3)

    ax_rsi = axes[-2]
    ax_rsi.axhline(70, color="#ef4444", linestyle=":", linewidth=0.8, alpha=0.7)
    ax_rsi.axhline(30, color="#22c55e", linestyle=":", linewidth=0.8, alpha=0.7)
    ax_rsi.set_ylim(10, 90)
    ax_rsi.text(0.01, 0.82, f"RSI(14): {rsi}", transform=ax_rsi.transAxes, color="#ffffff", fontsize=8, fontweight="bold")

    yon_ek = "" if yon in formasyon_ad else f" ({yon})"
    fig_mpf.text(0.02, 0.945, f"{sembol}  |  {etiket}  |  {formasyon_ad}{yon_ek} • {durum_etiket}", color="#ffffff", fontsize=10.5, fontweight="bold")
    fig_mpf.text(0.70, 0.945, "[15M / 1S / 4S / G] MSNGR BOT", color="#ffffff", fontsize=9.0, fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor="#38bdf8"))
    fig_mpf.text(0.35, 0.52, "MSNGR", fontsize=95, fontweight="bold", color="#ffffff", alpha=0.055, ha="center", va="center", rotation=22)

    ax_card = fig_mpf.add_axes([0.725, 0.08, 0.255, 0.82])
    ax_card.set_facecolor(bg_kart)
    ax_card.set_xticks([])
    ax_card.set_yticks([])
    for spine in ax_card.spines.values():
        spine.set_edgecolor(border_renk)
        spine.set_linewidth(1.2)

    ax_card.text(0.5, 0.935, f"{sembol}", color="#ffffff", fontsize=16, fontweight="bold", ha="center", va="center")
    ax_card.text(
        0.5, 0.875, f"  {yon} SİNYALİ  ", color="#ffffff", fontsize=10.5, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=yon_renk, edgecolor="none")
    )
    ax_card.text(0.5, 0.81, f"{etiket} • ★ {skor}/10", color="#cbd5e1", fontsize=9.8, fontweight="bold", ha="center", va="center")

    satirlar = [
        ("Anlık Fiyat", f"{fiyat_fmt(fiyat)} $", "#ffffff"),
        ("Kırılım / Tetik", f"{fiyat_fmt(boyun)} $", "#f59e0b"),
        ("1. Hedef", f"{fiyat_fmt(hedef)} $", "#22c55e"),
        ("Stop Seviyesi", f"{fiyat_fmt(stop)} $", "#ef4444"),
        ("Risk / Ödül", f"1:{rr}", "#38bdf8"),
        ("RSI (14)", f"{rsi}", "#ffffff"),
        ("Hacim Artışı", f"{hacim_orani}x", "#ffffff"),
    ]
    y_pos = 0.72
    for ad, val, col in satirlar:
        ax_card.add_patch(patches.FancyBboxPatch((0.06, y_pos - 0.028), 0.88, 0.058, boxstyle="round,pad=0.008", facecolor=bg_kutu, edgecolor=border_renk))
        ax_card.text(0.10, y_pos, ad, color="#e2e8f0", fontsize=9.2, fontweight="bold", va="center")
        ax_card.text(0.90, y_pos, val, color=col, fontsize=9.5, fontweight="bold", ha="right", va="center")
        y_pos -= 0.088

    ax_card.text(0.5, 0.045, "Yatırım Tavsiyesi Değildir.", color="#f59e0b", fontsize=8.5, fontweight="bold", ha="center", va="center")

    fig_mpf.savefig(dosya, dpi=150, bbox_inches="tight", facecolor=bg_ana)
    plt.close(fig_mpf)
    return dosya


def telegram_gonder(metin, resim_yolu=None, reply_id=None):
    if not TOKEN or not CHAT_ID:
        return None
    data = {
        "chat_id": CHAT_ID,
        "message_thread_id": int(TOPIC_KRIPTO_ID),
        "parse_mode": "Markdown",
    }
    if reply_id:
        data["reply_to_message_id"] = int(reply_id)

    base_tg = "https://" + "api.telegram.org/bot" + str(TOKEN)
    try:
        if resim_yolu and os.path.exists(resim_yolu):
            data["caption"] = metin[:1024]
            with open(resim_yolu, "rb") as f:
                r = requests.post(f"{base_tg}/sendPhoto", data=data, files={"photo": f}, timeout=25)
        else:
            data["text"] = metin
            r = requests.post(f"{base_tg}/sendMessage", data=data, timeout=15)
        if r.ok:
            return r.json().get("result", {}).get("message_id")
    except Exception as e:
        print(f"[TG-KRIPTO-HATA] {e}", flush=True)
    return None


def aktifleri_guncelle(aktifler):
    silinecekler = []
    data = binance_get("/api/v3/ticker/24hr")
    fiyat_haritasi = {}
    if isinstance(data, list):
        for item in data:
            sym = str(item.get("symbol", ""))
            try:
                p = float(item.get("lastPrice", 0))
                if p > 0:
                    fiyat_haritasi[sym] = p
            except Exception:
                continue

    for anahtar, kayit in list(aktifler.items()):
        sembol = kayit["sembol"]
        periyot = kayit["periyot"]
        yon = kayit["yon"]
        giris = float(kayit["giris"])
        hedef = float(kayit["hedef"])
        stop = float(kayit["stop"])
        msg_id = kayit.get("msg_id")
        etiket = PERIYOT_ETIKET.get(periyot, periyot)

        son = fiyat_haritasi.get(sembol)
        if son is None:
            df = kline_cek(sembol, periyot, limit=10)
            if df is None:
                continue
            son = float(df["Close"].iloc[-1])

        risk_mesafesi = abs(giris - stop)
        if yon == "LONG":
            kar_pct = ((son - giris) / giris) * 100.0
            stop_oldu = son <= stop
            hedef_oldu = son >= hedef
            maliyet_tetik = (son - giris) >= (risk_mesafesi * 1.5)
        else:
            kar_pct = ((giris - son) / giris) * 100.0
            stop_oldu = son >= stop
            hedef_oldu = son <= hedef
            maliyet_tetik = (giris - son) >= (risk_mesafesi * 1.5)

        if stop_oldu:
            if yon == "LONG":
                stop_yuzde = ((stop - giris) / giris) * 100.0
            else:
                stop_yuzde = ((giris - stop) / giris) * 100.0

            if stop_yuzde > 0.3:
                durum_yazi = "İZ SÜREN STOP İLE KÂRLI KAPANDI"
                arsiv_etiket = "İZ SÜREN"
                ikon = "🎯"
            elif abs(stop_yuzde) <= 0.3:
                durum_yazi = "MALİYETİNE STOP OLDU"
                arsiv_etiket = "MALİYET"
                ikon = "🛡️"
            else:
                durum_yazi = "STOP OLDU"
                arsiv_etiket = "STOP"
                ikon = "🛑"

            telegram_gonder(
                f"{ikon} *{sembol}* [{etiket}] • *{durum_yazi} (%{stop_yuzde:+.2f})*\n"
                f"• Yön: *{yon}* | Formasyon: *{kayit['formasyon']}* | Çıkış: *{fiyat_fmt(stop)} $*",
                reply_id=msg_id,
            )
            kripto_arsiv_ekle(sembol, periyot, yon, kayit["formasyon"], giris, stop, stop_yuzde, arsiv_etiket)
            silinecekler.append(anahtar)
        elif hedef_oldu and not kayit.get("hedef_gecildi"):
            kayit["hedef_gecildi"] = True
            yeni_stop = round(hedef * 0.992, 6) if yon == "LONG" else round(hedef * 1.008, 6)
            kayit["stop"] = yeni_stop
            telegram_gonder(
                f"🚀 *{sembol}* [{etiket}] • *1. HEDEF GEÇİLDİ — İZ SÜREN STOP AKTİF*\n"
                f"• Kâr: *%{kar_pct:+.2f}* | Yeni Stop: *{fiyat_fmt(yeni_stop)} $*",
                reply_id=msg_id,
            )
        elif maliyet_tetik and not kayit.get("maliyete_cekildi") and not kayit.get("hedef_gecildi"):
            kayit["maliyete_cekildi"] = True
            kayit["stop"] = giris
            telegram_gonder(
                f"🛡️ *{sembol}* [{etiket}] • *STOP MALİYETİNE ÇEKİLDİ (1.5R Kâr Koruma)*\n"
                f"• Yeni Stop: *{fiyat_fmt(giris)} $*",
                reply_id=msg_id,
            )

    for k in silinecekler:
        aktifler.pop(k, None)


def coin_tara(sembol):
    bulunanlar = []
    major_mi = sembol in MAJOR_COINLER
    for periyot in PERIYOTLAR:
        df = kline_cek(sembol, periyot, limit=BAR_SAYISI)
        if df is None:
            continue
        fiyat = float(df["Close"].iloc[-1])
        rsi = rsi_hesapla(df["Close"], 14)
        hacim_orani = hacim_orani_hesapla(df, 20)

        res = formasyon_bul(df, periyot) or fib_sinyal_bul(df, pencere=80, periyot=periyot)
        if not res:
            continue
        formasyon_ad, boyun, hedef, stop, cizgiler, yon = res
        ok_f, durum_etiket = sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani, major_mi=major_mi)
        if not ok_f:
            continue

        _, _, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot, major_mi=major_mi)
        skor = 7 + (1 if "TAM KIRILIM" in durum_etiket else 0) + (1 if hacim_orani >= 2.0 else 0) + (1 if rr >= 3.5 else 0)
        bulunanlar.append({
            "sembol": sembol, "periyot": periyot, "formasyon": formasyon_ad,
            "boyun": boyun, "hedef": hedef, "stop": stop, "cizgiler": cizgiler,
            "yon": yon, "durum": durum_etiket, "rr": rr, "rsi": rsi,
            "hacim_orani": hacim_orani, "skor": min(skor, 10), "fiyat": fiyat, "df": df,
        })
    return bulunanlar



def _sayfa_ciz_ve_gonder(
    sayfa_no,
    toplam_sayfa,
    etiket,
    simdi_str,
    majors,
    yon_baslik,
    ozet_kartlar,
    sutunlar,
    dosya_adi,
):
    max_satir = max((len(s["liste"]) for s in sutunlar), default=0)
    max_satir = max(max_satir, 6)

    ust_alan_h = 3.1
    satir_h = 0.42
    alt_alan_h = 0.65
    govde_h = max_satir * satir_h + 0.95
    toplam_h = ust_alan_h + govde_h + alt_alan_h
    fig_w = 20.5

    fig = plt.figure(figsize=(fig_w, toplam_h), facecolor="#060b19")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#060b19")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, toplam_h)
    ax.axis("off")

    # 1. Üst Başlık Bandı
    y_top = toplam_h - 0.85
    ax.add_patch(patches.Rectangle((0.0, y_top), 1.0, 0.85, facecolor="#0f172a", edgecolor="none"))
    ax.text(
        0.020,
        y_top + 0.425,
        f"MSNGR PRO  •  {etiket}  —  {yon_baslik} (SAYFA {sayfa_no}/{toplam_sayfa})",
        color="#ffffff",
        fontsize=15.0,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        0.980,
        y_top + 0.425,
        simdi_str,
        color="#38bdf8",
        fontsize=13.5,
        fontweight="bold",
        ha="right",
        va="center",
    )

    # 2. Majör Coin Şeridi (BTC, ETH, SOL, BNB)
    y_maj = y_top - 0.90
    for m_ad, m_txt, m_deg, mx in majors:
        bg_c = "#15803d" if m_deg >= 0 else "#b91c1c"
        ec_c = "#4ade80" if m_deg >= 0 else "#f87171"
        ax.add_patch(
            patches.FancyBboxPatch(
                (mx, y_maj),
                0.228,
                0.70,
                boxstyle="round,pad=0.004",
                facecolor=bg_c,
                edgecolor=ec_c,
                linewidth=1.2,
            )
        )
        ax.text(
            mx + 0.012,
            y_maj + 0.35,
            f"{m_ad}: {m_txt}",
            color="#ffffff",
            fontsize=11.5,
            fontweight="bold",
            ha="left",
            va="center",
        )

    # 3. Özet İstatistik Kutuları
    y_stat = y_maj - 0.92
    stat_xler = [0.020, 0.264, 0.508, 0.752]
    for (s_baslik, s_deger, s_bg, s_ec), sx in zip(ozet_kartlar, stat_xler):
        ax.add_patch(
            patches.FancyBboxPatch(
                (sx, y_stat),
                0.228,
                0.72,
                boxstyle="round,pad=0.004",
                facecolor=s_bg,
                edgecolor=s_ec,
                linewidth=1.3,
            )
        )
        ax.text(
            sx + 0.114,
            y_stat + 0.36,
            f"{s_baslik}: {s_deger}",
            color="#ffffff",
            fontsize=12.0,
            fontweight="bold",
            ha="center",
            va="center",
        )

    # 4. 5 Sütunlu Formasyon Kartları
    y_card_top = y_stat - 0.28
    y_card_bot = alt_alan_h
    card_h = y_card_top - y_card_bot
    col_xler = [0.020, 0.215, 0.410, 0.605, 0.800]
    col_w = 0.180

    for idx_c, (sutun, cx) in enumerate(zip(sutunlar, col_xler)):
        ax.add_patch(
            patches.FancyBboxPatch(
                (cx, y_card_bot),
                col_w,
                card_h,
                boxstyle="round,pad=0.004",
                facecolor="#0f172a",
                edgecolor=sutun["border"],
                linewidth=1.4,
            )
        )
        hdr_h = 0.56
        ax.add_patch(
            patches.Rectangle(
                (cx, y_card_top - hdr_h),
                col_w,
                hdr_h,
                facecolor="#1e293b",
                edgecolor="none",
            )
        )
        ax.text(
            cx + col_w / 2.0,
            y_card_top - (hdr_h / 2.0),
            f"{idx_c + 1}. {sutun['baslik']} ({len(sutun['liste'])})",
            color=sutun["renk"],
            fontsize=10.2,
            fontweight="bold",
            ha="center",
            va="center",
        )

        y_row = y_card_top - hdr_h - 0.32
        if not sutun["liste"]:
            ax.text(
                cx + 0.010,
                y_row,
                "Kayıt yok.",
                color="#64748b",
                fontsize=10.0,
                va="center",
            )
        for r_idx, item in enumerate(sutun["liste"]):
            if r_idx % 2 == 0:
                ax.add_patch(
                    patches.Rectangle(
                        (cx + 0.003, y_row - 0.18),
                        col_w - 0.006,
                        0.36,
                        facecolor="#131c31",
                        edgecolor="none",
                    )
                )

            ikon = "▲ " if item["hedef_gecildi"] else ("★ " if item["kz"] >= 2.0 else "• ")
            ikon_renk = "#4ade80" if item["hedef_gecildi"] else ("#facc15" if item["kz"] >= 2.0 else "#94a3b8")

            f_temiz = (
                item["formasyon"]
                .replace(" LONG", "")
                .replace(" SHORT", "")
                .replace("Düşen Trend Kırılımı", "Düşen Kırılım")
                .replace("Yükselen Trend Kırılımı", "Yükselen Kırılım")
                .replace("Fib Dip Bölgesi", "Fib Dip")
                .replace("Fib Golden Zone", "Fib GZ")
                .replace("Fib Tepe Reddi", "Fib Red")
                .replace("Yükselen Üçgen", "Y.Üçgen")
                .replace("Alçalan Üçgen", "A.Üçgen")
                .replace("Simetrik Üçgen", "S.Üçgen")
                .replace("Alçalan Kama", "A.Kama")
                .replace("Yükselen Kama", "Y.Kama")
            )
            etiket_ek = f" ({item['etiket']})" if item.get("etiket") else ""
            sol_metin = f"{item['sembol']} [{item['periyot']}] {f_temiz}{etiket_ek}"[:25]

            ax.text(
                cx + 0.006,
                y_row,
                ikon,
                color=ikon_renk,
                fontsize=9.6,
                fontweight="bold",
                ha="left",
                va="center",
            )
            ax.text(
                cx + 0.017,
                y_row,
                sol_metin,
                color="#f8fafc",
                fontsize=9.2,
                fontweight="bold",
                ha="left",
                va="center",
            )

            rozet_bg = "#16a34a" if item["kz"] >= 0 else "#dc2626"
            ax.text(
                cx + col_w - 0.006,
                y_row,
                f"%{item['kz']:+.2f}",
                color="#ffffff",
                fontsize=9.0,
                fontweight="bold",
                ha="right",
                va="center",
                bbox=dict(boxstyle="round,pad=0.16", facecolor=rozet_bg, edgecolor="none"),
            )
            y_row -= satir_h

    # 5. Alt Bilgi Bandı
    ax.text(
        0.5,
        0.30,
        f"MSNGR PRO  •  Binance USDT {yon_baslik} (Sayfa {sayfa_no}/{toplam_sayfa})  •  Yatırım tavsiyesi değildir.",
        color="#94a3b8",
        fontsize=11.0,
        fontweight="bold",
        ha="center",
        va="center",
    )

    fig.savefig(dosya_adi, dpi=160, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig)

    if TOKEN and CHAT_ID and os.path.exists(dosya_adi):
        tg_doc = "https://" + "api.telegram.org/bot" + str(TOKEN) + "/sendDocument"
        with open(dosya_adi, "rb") as f:
            requests.post(
                tg_doc,
                data={
                    "chat_id": CHAT_ID,
                    "message_thread_id": int(TOPIC_KRIPTO_ID),
                    "caption": f"📊 *{etiket}* — *{yon_baslik}* (Sayfa {sayfa_no}/{toplam_sayfa}) | {simdi_str}",
                    "parse_mode": "Markdown",
                },
                files={"document": f},
                timeout=30,
            )
        os.remove(dosya_adi)


def kripto_ozet_karne_gonder(aktifler, etiket="KRİPTO PİYASA & PORTFÖY ÖZETİ"):
    simdi_dt = tr_simdi()
    simdi_str = simdi_dt.strftime("%d.%m.%Y • %H:%M TSİ")
    bugun_str = simdi_dt.strftime("%Y-%m-%d")

    data = binance_get("/api/v3/ticker/24hr")
    btc_str, eth_str, sol_str, bnb_str = "-", "-", "-", "-"
    btc_deg, eth_deg, sol_deg, bnb_deg = 0.0, 0.0, 0.0, 0.0
    fiyat_haritasi = {}

    if isinstance(data, list):
        for item in data:
            sym = str(item.get("symbol", ""))
            if not sym.endswith("USDT") or sym in HARIC_STABLE:
                continue
            try:
                fiyat = float(item.get("lastPrice", 0))
                deg = float(item.get("priceChangePercent", 0))
                if fiyat <= 0:
                    continue
                fiyat_haritasi[sym] = fiyat
                if sym == "BTCUSDT":
                    btc_str, btc_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
                elif sym == "ETHUSDT":
                    eth_str, eth_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
                elif sym == "SOLUSDT":
                    sol_str, sol_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
                elif sym == "BNBUSDT":
                    bnb_str, bnb_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
            except Exception:
                continue

    majors = [
        ("BTC", btc_str, btc_deg, 0.020),
        ("ETH", eth_str, eth_deg, 0.264),
        ("SOL", sol_str, sol_deg, 0.508),
        ("BNB", bnb_str, bnb_deg, 0.752),
    ]

    long_kayitlar, short_kayitlar = [], []
    for _, v in aktifler.items():
        sembol_tam = v["sembol"]
        if not sembol_tam.isascii() or not sembol_tam.isalnum():
            continue
        giris = float(v.get("giris", 0))
        son = fiyat_haritasi.get(sembol_tam)
        if son is None:
            df_s = kline_cek(sembol_tam, v["periyot"], limit=5)
            son = float(df_s["Close"].iloc[-1]) if df_s is not None else giris

        yon = v.get("yon", "LONG")
        if yon == "LONG":
            kz = ((son - giris) / giris * 100.0) if giris > 0 else 0.0
        else:
            kz = ((giris - son) / giris * 100.0) if giris > 0 else 0.0

        kayit_obj = {
            "sembol": sembol_tam.replace("USDT", ""),
            "periyot": PERIYOT_KISA.get(v["periyot"], v["periyot"]),
            "formasyon": v.get("formasyon", ""),
            "kz": round(kz, 2),
            "hedef_gecildi": bool(v.get("hedef_gecildi", False)),
            "maliyete_cekildi": bool(v.get("maliyete_cekildi", False)),
            "etiket": "",
        }
        if yon == "LONG":
            long_kayitlar.append(kayit_obj)
        else:
            short_kayitlar.append(kayit_obj)

    def _tekillestir(liste):
        en_iyiler = {}
        for it in liste:
            s = it["sembol"]
            if s not in en_iyiler or it["kz"] > en_iyiler[s]["kz"]:
                en_iyiler[s] = it
        return sorted(en_iyiler.values(), key=lambda x: x["kz"], reverse=True)

    # 5. Sutun: Bugun kapanan islemler (Ertesi sabah otomatik sifirlanir)
    arsiv_tum = json_yukle(KRIPTO_ARSIV_DOSYASI, [])
    l_kapanan, s_kapanan = [], []
    for ar in arsiv_tum:
        if str(ar.get("tarih", "")) == bugun_str:
            kz_ar = round(float(ar.get("getiri_pct", 0.0)), 2)
            durum_ar = ar.get("durum", "")
            kisa_et = "HDF" if durum_ar in ("HEDEF", "İZ SÜREN") else ("MAL" if durum_ar == "MALİYET" else "STP")
            ar_obj = {
                "sembol": ar.get("sembol", ""),
                "periyot": PERIYOT_KISA.get(ar.get("periyot", ""), ar.get("periyot", "")),
                "formasyon": ar.get("formasyon", ""),
                "kz": kz_ar,
                "hedef_gecildi": kz_ar > 0,
                "maliyete_cekildi": False,
                "etiket": kisa_et,
            }
            if ar.get("yon") == "LONG":
                l_kapanan.append(ar_obj)
            else:
                s_kapanan.append(ar_obj)
    l_kapanan.sort(key=lambda x: x["kz"], reverse=True)
    s_kapanan.sort(key=lambda x: x["kz"], reverse=True)

    # ==================== SAYFA 1: LONG TARAMALARI ====================
    l_hedef_iz = _tekillestir([x for x in long_kayitlar if x["hedef_gecildi"] or x["maliyete_cekildi"]])
    l_hedef_semboller = {x["sembol"] for x in l_hedef_iz}
    l_kalan = _tekillestir([x for x in long_kayitlar if x["sembol"] not in l_hedef_semboller])

    l_trend_ucgen = [x for x in l_kalan if any(k in x["formasyon"] for k in ("Trend", "Üçgen", "Kama"))]
    l_tobo_dip = [x for x in l_kalan if any(k in x["formasyon"] for k in ("TOBO", "İkili Dip", "Kulp"))]
    l_fib = [x for x in l_kalan if "Fib" in x["formasyon"]]

    long_ozet_kartlar = [
        ("AKTİF LONG", len(l_kalan) + len(l_hedef_iz), "#0369a1", "#38bdf8"),
        ("KÂRDA OLAN", sum(1 for x in (l_kalan + l_hedef_iz) if x["kz"] > 0), "#15803d", "#4ade80"),
        ("HEDEF & İZ SÜREN", len(l_hedef_iz), "#854d0e", "#facc15"),
        ("BUGÜN KAPANAN", len(l_kapanan), "#831843", "#f472b6"),
    ]
    long_sutunlar = [
        {"baslik": "TREND & ÜÇGEN", "liste": l_trend_ucgen, "renk": "#38bdf8", "border": "#0284c7"},
        {"baslik": "TOBO & 2'Lİ DİP", "liste": l_tobo_dip, "renk": "#c084fc", "border": "#9333ea"},
        {"baslik": "FİBONACCİ", "liste": l_fib, "renk": "#4ade80", "border": "#16a34a"},
        {"baslik": "HEDEF & İZ SÜREN", "liste": l_hedef_iz, "renk": "#facc15", "border": "#ca8a04"},
        {"baslik": "BUGÜN KAPANAN", "liste": l_kapanan, "renk": "#f472b6", "border": "#db2777"},
    ]
    _sayfa_ciz_ve_gonder(
        sayfa_no=1,
        toplam_sayfa=2,
        etiket=etiket,
        simdi_str=simdi_str,
        majors=majors,
        yon_baslik="LONG KARNESİ",
        ozet_kartlar=long_ozet_kartlar,
        sutunlar=long_sutunlar,
        dosya_adi="kripto_rapor_long.png",
    )

    time.sleep(1.0)

    # ==================== SAYFA 2: SHORT TARAMALARI ====================
    s_hedef_iz = _tekillestir([x for x in short_kayitlar if x["hedef_gecildi"] or x["maliyete_cekildi"]])
    s_hedef_semboller = {x["sembol"] for x in s_hedef_iz}
    s_kalan = _tekillestir([x for x in short_kayitlar if x["sembol"] not in s_hedef_semboller])

    s_trend_ucgen = [x for x in s_kalan if any(k in x["formasyon"] for k in ("Trend", "Üçgen", "Kama"))]
    s_obo_tepe = [x for x in s_kalan if any(k in x["formasyon"] for k in ("OBO", "İkili Tepe", "Kulp"))]
    s_fib = [x for x in s_kalan if "Fib" in x["formasyon"]]

    short_ozet_kartlar = [
        ("AKTİF SHORT", len(s_kalan) + len(s_hedef_iz), "#991b1b", "#f87171"),
        ("KÂRDA OLAN", sum(1 for x in (s_kalan + s_hedef_iz) if x["kz"] > 0), "#15803d", "#4ade80"),
        ("HEDEF & İZ SÜREN", len(s_hedef_iz), "#854d0e", "#facc15"),
        ("BUGÜN KAPANAN", len(s_kapanan), "#831843", "#f472b6"),
    ]
    short_sutunlar = [
        {"baslik": "TREND & ÜÇGEN", "liste": s_trend_ucgen, "renk": "#38bdf8", "border": "#0284c7"},
        {"baslik": "OBO & 2'Lİ TEPE", "liste": s_obo_tepe, "renk": "#c084fc", "border": "#9333ea"},
        {"baslik": "FİB DİRENÇ", "liste": s_fib, "renk": "#f87171", "border": "#dc2626"},
        {"baslik": "HEDEF & İZ SÜREN", "liste": s_hedef_iz, "renk": "#facc15", "border": "#ca8a04"},
        {"baslik": "BUGÜN KAPANAN", "liste": s_kapanan, "renk": "#f472b6", "border": "#db2777"},
    ]
    _sayfa_ciz_ve_gonder(
        sayfa_no=2,
        toplam_sayfa=2,
        etiket=etiket,
        simdi_str=simdi_str,
        majors=majors,
        yon_baslik="SHORT KARNESİ",
        ozet_kartlar=short_ozet_kartlar,
        sutunlar=short_sutunlar,
        dosya_adi="kripto_rapor_short.png",
    )


def ana_calistir():
    aktifler = json_yukle(KRIPTO_TAKIP_DOSYASI, {})
    aktifleri_guncelle(aktifler)

    pariteler = likit_usdt_pariteleri_al()
    yeni_sinyaller = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(coin_tara, s): s for s in pariteler}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                yeni_sinyaller.extend(res)

    yeni_sinyaller.sort(key=lambda x: x["skor"], reverse=True)
    gonderilen = 0
    for item in yeni_sinyaller:
        if gonderilen >= 6:
            break
        anahtar = f"{item['sembol']}_{item['periyot']}_{item['yon']}"
        if anahtar in aktifler:
            continue

        gorsel = grafik_ciz(
            item["df"], item["sembol"], item["periyot"], item["formasyon"],
            item["boyun"], item["hedef"], item["stop"], item["cizgiler"],
            item["yon"], item["durum"], item["rr"], item["rsi"],
            item["hacim_orani"], item["skor"]
        )
        etiket = PERIYOT_ETIKET.get(item["periyot"], item["periyot"])
        hedef_pct = abs((item["hedef"] - item["fiyat"]) / item["fiyat"]) * 100.0
        stop_pct = abs((item["fiyat"] - item["stop"]) / item["fiyat"]) * 100.0

        yon_etiket = "LONG (YUKARI)" if item["yon"] == "LONG" else "SHORT (AŞAĞI)"
        hedef_isaret = "+" if item["yon"] == "LONG" else "-"
        stop_isaret = "-" if item["yon"] == "LONG" else "+"
        metin = (
            f"🚨 *KRİPTO YENİ SİNYAL ({item['durum']})*\n"
            f"📌 *{item['sembol']}* [{etiket}] — *{item['formasyon']}* ({yon_etiket})\n"
            f"💰 Fiyat: *{fiyat_fmt(item['fiyat'])} $*  |  Eşik: *{fiyat_fmt(item['boyun'])} $*\n"
            f"🎯 1. Hedef: *{fiyat_fmt(item['hedef'])} $* (*%{hedef_isaret}{hedef_pct:.2f}*)\n"
            f"🛑 Stop: *{fiyat_fmt(item['stop'])} $* (*%{stop_isaret}{stop_pct:.2f}*)  |  ⚖️ R/R: *1:{item['rr']}*\n"
            f"📊 RSI: *{item['rsi']}*  |  Hacim: *{item['hacim_orani']}x*  |  Skor: *★ {item['skor']}/10*"
        )

        msg_id = telegram_gonder(metin, resim_yolu=gorsel)
        if os.path.exists(gorsel):
            os.remove(gorsel)

        if msg_id:
            aktifler[anahtar] = {
                "sembol": item["sembol"], "periyot": item["periyot"], "yon": item["yon"],
                "formasyon": item["formasyon"], "giris": item["fiyat"], "hedef": item["hedef"],
                "stop": item["stop"], "msg_id": msg_id, "tarih": tr_simdi().strftime("%Y-%m-%d %H:%M"),
            }
            gonderilen += 1
            time.sleep(1.2)

    json_kaydet(KRIPTO_TAKIP_DOSYASI, aktifler)
    print(f"[KRIPTO] Tarama tamamlandı. Yeni sinyal: {gonderilen} | Aktif takip: {len(aktifler)}", flush=True)
    simdi = tr_simdi()
    bugun_str = simdi.strftime("%Y-%m-%d")
    ozet_k = json_yukle(KRIPTO_OZET_DOSYASI, {"tarih": bugun_str, "sabah": False, "aksam": False})
    if ozet_k.get("tarih") != bugun_str:
        ozet_k = {"tarih": bugun_str, "sabah": False, "aksam": False}

    if simdi.hour == 10 and not ozet_k.get("sabah"):
        kripto_ozet_karne_gonder(aktifler, "KRİPTO SABAH PİYASA & PORTFÖY ÖZETİ (10:00)")
        ozet_k["sabah"] = True
    elif simdi.hour == 18 and not ozet_k.get("aksam"):
        kripto_ozet_karne_gonder(aktifler, "KRİPTO AKŞAM PİYASA & PORTFÖY ÖZETİ (18:00)")
        ozet_k["aksam"] = True
    json_kaydet(KRIPTO_OZET_DOSYASI, ozet_k)


if __name__ == "__main__":
    ana_calistir()
 
