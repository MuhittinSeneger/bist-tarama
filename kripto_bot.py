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
KRIPTO_RAPOR_GORSEL = "kripto_rapor_karnesi.png"
BINANCE_BASE_URLS = [
    "https://" + "data-api.binance.vision",
    "https://binance.com",
]

MIN_24S_USDT_HACIM = 300_000     # 300 Bin USDT üzeri en likit 140 coin'in tamamı taranır
MAX_COIN_SAYISI = 140
MIN_RR_ORANI = 1.50
MIN_HACIM_ORANI = 0.85           # Hafta sonu/gece hacim düşüşlerinde sinyali kesmez
KIRILIM_ALT_YAKINLIK_PCT = 0.015 # Kırılıma %1.5 yaklaşanları da yakalar
KIRILIM_UST_TOLERANS_PCT = 0.025 # Kırılımı yeni geçmiş (%2.5'e kadar) olanları da alır

PERIYOTLAR = ["15m", "1h", "4h", "1d"]
PERIYOT_MAX_STOP = {"15m": 0.018, "1h": 0.028, "4h": 0.040, "1d": 0.055}
PERIYOT_ETIKET = {"15m": "15 DK", "1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}
BAR_SAYISI = 120

HARIC_STABLE = {
    "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "DAIUSDT",
    "EURUSDT", "AEURUSDT", "BUSDUSDT", "USTCUSDT", "USDEUSDT",
    "BFUSDUSDT", "USD1USDT", "XUSDUSDT",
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

def yon_ve_rr_gecerli_mi(fiyat, hedef, stop):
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
    rr = round(odul / risk, 2)
    return rr >= MIN_RR_ORANI, yon, rr

def sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani):
    if hacim_orani < MIN_HACIM_ORANI or boyun <= 0 or len(df) < 2:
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
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.03)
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
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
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
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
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
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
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
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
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
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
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
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    return ("Düşen Trend Kırılımı", kirilim_seviye, hedef, stop, [[(idx_str[t1], ht1), (idx_str[-1], kirilim_seviye)]], yon)

    return None

def fib_sinyal_bul(df, pencere=80, periyot="1h"):
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.03)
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
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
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
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                return ("Fib Golden Zone LONG", fib_0500, hedef, stop, [[(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)]], yon)
        if float(np.max(high[-12:])) >= hi_val * 0.98 and fib_0382 * 0.988 <= fiyat <= fib_0382 * 1.006:
            hedef = hi_val - fark * 0.786
            stop = min(hi_val * 1.02, fiyat * (1.0 + max_stop_pct))
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                return ("Fib Tepe Reddi SHORT", fib_0382, hedef, stop, [[(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)]], yon)

    return None

def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon, durum_etiket, rr, rsi, hacim_orani, skor):
    dosya = f"kripto_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
    stop_yuzde_bilgi = round(PERIYOT_MAX_STOP.get(periyot, 0.03) * 100, 1)
    fiyat = float(df["Close"].iloc[-1])
    onceki = float(df["Close"].iloc[-2]) if len(df) >= 2 else fiyat
    degisim_pct = ((fiyat - onceki) / onceki * 100.0) if onceki > 0 else 0.0

    hedef_pct = abs((hedef - fiyat) / fiyat) * 100.0 if fiyat > 0 else 0.0
    stop_pct = abs((fiyat - stop) / fiyat) * 100.0 if fiyat > 0 else 0.0
    hedef_isaret = "+" if yon == "LONG" else "-"
    stop_isaret = "-" if yon == "LONG" else "+"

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
        mpf.make_addplot(rsi_ser, panel=2, color="#818cf8", width=1.2, ylabel="RSI"),
    ]
    hlines_dict = dict(
        hlines=[hedef, boyun, stop],
        colors=["#22c55e", "#f59e0b", "#ef4444"],
        linestyle=["--", "-.", "--"],
        linewidths=[1.4, 1.3, 1.4],
    )

    fig, axes = mpf.plot(
        df, type="candle", style=style, volume=True, addplot=addplots,
        hlines=hlines_dict, panel_ratios=(5, 1.3, 1.5), figsize=(14.5, 7.6),
        returnfig=True, tight_layout=False
    )

    # Sağ tarafa hafif boşluk bırakarak son mumların net görünmesini sağla
    axes[0].set_xlim(-1, len(df) + 3)

    if cizgiler:
        for c in cizgiler:
            if len(c) >= 2:
                xs = df.index.get_indexer([pd.Timestamp(p[0]) for p in c], method="nearest")
                ys = [float(p[1]) for p in c]
                axes[0].plot(xs, ys, color="#38bdf8", linewidth=1.8, alpha=0.95)

        fig.subplots_adjust(left=0.055, right=0.695, top=0.90, bottom=0.10)

    # Üst Sol Başlık ve Sağ Rozet
    yon_tr = "YUKARI / LONG" if yon == "LONG" else "AŞAĞI / SHORT"
    fig.text(
        0.055, 0.945,
        f"{sembol}  |  {etiket}  |  {formasyon_ad} ({yon}) • {durum_etiket}",
        color="#ffffff", fontsize=10.5, fontweight="bold", va="center"
    )
    fig.text(
        0.74, 0.945,
        " [15M / 1S / 4S / G] MSNGR BOT ",
        color="#38bdf8", fontsize=8.8, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0f172a", edgecolor="#1e3a8a", linewidth=1.1)
    )


    # RSI Paneli Üzeri Bilgi
    axes[4].text(0.01, 0.85, f"RSI(14): {rsi}", transform=axes[4].transAxes, color="#e2e8f0", fontsize=8.5, fontweight="bold")

    # Arka Plan Silik Filigran
    fig.text(0.39, 0.50, "MSNGR", color="#ffffff", alpha=0.035, fontsize=68, fontweight="bold", ha="center", va="center", rotation=18)

    # Sağ Bilgi Kartı
    ax_card = fig.add_axes([0.755, 0.06, 0.225, 0.89])
    ax_card.set_facecolor(bg_kart)
    ax_card.set_xticks([])
    ax_card.set_yticks([])
    for sp in ax_card.spines.values():
        sp.set_edgecolor(border_renk)
        sp.set_linewidth(1.2)

    # Kart Başlık & Skor Rozeti
    ax_card.text(0.06, 0.945, "((•)) MSNGR SİNYAL KARTI", color="#38bdf8", fontsize=9.5, fontweight="bold", va="center")
    ax_card.text(
        0.94, 0.945, f" ★ {skor}/10 ", color="#ffffff", fontsize=8.5, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#15803d" if yon == "LONG" else "#b91c1c", edgecolor="none")
    )

    # Fiyat Kutusu
    ax_card.add_patch(patches.FancyBboxPatch((0.06, 0.81), 0.88, 0.095, boxstyle="round,pad=0.01", facecolor=bg_kutu, edgecolor=border_renk))
    ax_card.text(0.11, 0.857, f"{fiyat_fmt(fiyat)} $", color="#ffffff", fontsize=14.5, fontweight="bold", va="center")
    deg_bg = "#16a34a" if degisim_pct >= 0 else "#dc2626"
    deg_ok = "▲" if degisim_pct >= 0 else "▼"
    ax_card.text(
        0.90, 0.857, f" %{degisim_pct:+.2f} {deg_ok} ", color="#ffffff", fontsize=9.0, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=deg_bg, edgecolor="none")
    )

    # Durum & Formasyon Satırları
    ax_card.text(0.06, 0.76, "Durum:", color="#94a3b8", fontsize=8.8, va="center")
    durum_bg = "#d97706" if "YAKIN" in durum_etiket else "#16a34a"
    ax_card.text(
        0.27, 0.76, f" ● {durum_etiket} ", color="#ffffff", fontsize=7.8, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=durum_bg, edgecolor="none")
    )
    ax_card.text(0.06, 0.705, "Formasyon:", color="#94a3b8", fontsize=8.8, va="center")
    ax_card.text(0.35, 0.705, f"{formasyon_ad} ({yon})", color="#38bdf8", fontsize=8.8, fontweight="bold", va="center")

    # Stop - Giriş - Hedef İlerleme Çubuğu
    ax_card.text(0.06, 0.635, f"Giriş: {fiyat_fmt(fiyat)}", color="#e2e8f0", fontsize=8.5, fontweight="bold")
    bar_y = 0.60
    ax_card.add_patch(patches.FancyBboxPatch((0.06, bar_y), 0.88, 0.016, boxstyle="round,pad=0.002", facecolor="#1e293b", edgecolor="none"))
    ax_card.add_patch(patches.FancyBboxPatch((0.06, bar_y), 0.22, 0.016, boxstyle="round,pad=0.002", facecolor="#22c55e", edgecolor="none"))
    ax_card.text(0.06, bar_y - 0.032, f"Stop: {fiyat_fmt(stop)}", color="#f87171", fontsize=8.2, fontweight="bold", ha="left")
    ax_card.text(0.94, bar_y - 0.032, f"Hedef: {fiyat_fmt(hedef)}", color="#4ade80", fontsize=8.2, fontweight="bold", ha="right")

    # Seviye Listesi
    seviyeler = [
        ("Kırılım Eşiği:", f"{fiyat_fmt(boyun)} $", "#ffffff"),
        ("1. Hedef (İz Süren):", f"{fiyat_fmt(hedef)} $ ({hedef_isaret}%{hedef_pct:.2f})", "#4ade80"),
        (f"Stop (Max %{stop_yuzde_bilgi}):", f"{fiyat_fmt(stop)} $ ({stop_isaret}%{stop_pct:.2f})", "#f87171"),
    ]
    sy = 0.505
    for s_ad, s_val, s_col in seviyeler:
        ax_card.text(0.06, sy, s_ad, color="#94a3b8", fontsize=8.5, va="center")
        ax_card.text(0.94, sy, s_val, color=s_col, fontsize=8.5, fontweight="bold", ha="right", va="center")
        sy -= 0.052

    # Alt 2x2 Ölçüm Kutuları
    kutular = [
        (0.06, 0.24, "Risk / Ödül (R/R):", f"1:{rr}"),
        (0.51, 0.24, "Hacim Oranı:", f"{hacim_orani}x"),
        (0.06, 0.11, "RSI (14):", f"{rsi}"),
        (0.51, 0.11, "Piyasa / Yön:", f"BINANCE | {yon}"),
    ]
    for kx, ky, kad, kval in kutular:
        ax_card.add_patch(patches.FancyBboxPatch((kx, ky), 0.43, 0.105, boxstyle="round,pad=0.008", facecolor=bg_kutu, edgecolor=border_renk))
        ax_card.text(kx + 0.03, ky + 0.072, kad, color="#94a3b8", fontsize=7.8, va="center")
        ax_card.text(kx + 0.03, ky + 0.028, kval, color="#ffffff", fontsize=9.8, fontweight="bold", va="center")

    # Alt İmza
    zaman_damga = tr_simdi().strftime("%d.%m.%Y %H:%M")
    ax_card.text(0.06, 0.052, f"MSNGR • {zaman_damga}", color="#94a3b8", fontsize=7.8, va="center")
    ax_card.text(0.06, 0.025, "Yatırım tavsiyesi değildir.", color="#94a3b8", fontsize=7.8, va="center")

    fig.savefig(dosya, dpi=140, facecolor=bg_ana, bbox_inches="tight")
    plt.close(fig)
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
    for anahtar, kayit in list(aktifler.items()):
        sembol = kayit["sembol"]
        periyot = kayit["periyot"]
        yon = kayit["yon"]
        giris = float(kayit["giris"])
        hedef = float(kayit["hedef"])
        stop = float(kayit["stop"])
        msg_id = kayit.get("msg_id")
        etiket = PERIYOT_ETIKET.get(periyot, periyot)

        df = kline_cek(sembol, periyot, limit=15)
        if df is None:
            continue
        son = float(df["Close"].iloc[-1])

        if yon == "LONG":
            kar_pct = ((son - giris) / giris) * 100.0
            stop_oldu = son <= stop
            hedef_oldu = son >= hedef
        else:
            kar_pct = ((giris - son) / giris) * 100.0
            stop_oldu = son >= stop
            hedef_oldu = son <= hedef

        if stop_oldu:
            durum_yazi = "KÂR KORUMA İLE KAPANDI" if kar_pct > 0.5 else "STOP OLDU"
            ikon = "🎯" if kar_pct > 0.5 else "🛑"
            telegram_gonder(
                f"{ikon} *{sembol}* [{etiket}] • *{durum_yazi} (%{kar_pct:+.2f})*\n"
                f"• Yön: *{yon}* | Formasyon: *{kayit['formasyon']}* | Çıkış: *{fiyat_fmt(stop)} $*",
                reply_id=msg_id,
            )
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
        elif kar_pct >= 2.5 and not kayit.get("maliyete_cekildi"):
            kayit["maliyete_cekildi"] = True
            kayit["stop"] = giris
            telegram_gonder(
                f"🛡️ *{sembol}* [{etiket}] • *STOP MALİYETİNE ÇEKİLDİ*\n"
                f"• Yeni Stop: *{fiyat_fmt(giris)} $*",
                reply_id=msg_id,
            )

    for k in silinecekler:
        aktifler.pop(k, None)

def coin_tara(sembol):
    bulunanlar = []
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
        ok_f, durum_etiket = sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani)
        if not ok_f:
            continue

        _, _, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
        skor = 7 + (1 if "TAM KIRILIM" in durum_etiket else 0) + (1 if hacim_orani >= 1.8 else 0) + (1 if rr >= 2.2 else 0)
        bulunanlar.append({
            "sembol": sembol, "periyot": periyot, "formasyon": formasyon_ad,
            "boyun": boyun, "hedef": hedef, "stop": stop, "cizgiler": cizgiler,
            "yon": yon, "durum": durum_etiket, "rr": rr, "rsi": rsi,
            "hacim_orani": hacim_orani, "skor": min(skor, 10), "fiyat": fiyat, "df": df,
        })
    return bulunanlar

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
        yon_ikon = "🟢" if item["yon"] == "LONG" else "🔴"
        hedef_pct = abs((item["hedef"] - item["fiyat"]) / item["fiyat"]) * 100.0
        stop_pct = abs((item["fiyat"] - item["stop"]) / item["fiyat"]) * 100.0

        metin = (
            f"{yon_ikon} *{item['sembol']}* [{etiket}] • *{item['yon']} SİNYALİ* | ★ *{item['skor']}/10*\n"
            f"• Durum: *{item['durum']}*\n"
            f"• Strateji: *{item['formasyon']}*\n"
            f"• Fiyat: *{fiyat_fmt(item['fiyat'])} $* | Tetik: *{fiyat_fmt(item['boyun'])} $*\n"
            f"• 1. Hedef: *{fiyat_fmt(item['hedef'])} $* (%{hedef_pct:.2f}) | Stop: *{fiyat_fmt(item['stop'])} $* (%{stop_pct:.2f})\n"
            f"• R/R: *1:{item['rr']}* | RSI: *{item['rsi']}* | Hacim: *{item['hacim_orani']}x*"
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


def kripto_ozet_karne_gonder(aktifler, etiket="KRİPTO PİYASA & PORTFÖY ÖZETİ"):
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    data = binance_get("/api/v3/ticker/24hr")
    btc_str, eth_str, sol_str, bnb_str = "-", "-", "-", "-"
    btc_deg, eth_deg, sol_deg, bnb_deg = 0.0, 0.0, 0.0, 0.0
    usdt_list = []

    if isinstance(data, list):
        for item in data:
            sym = str(item.get("symbol", ""))
            if not sym.endswith("USDT") or sym in HARIC_STABLE:
                continue
            if any(sym.endswith(x) for x in ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")):
                continue
            try:
                fiyat = float(item.get("lastPrice", 0))
                deg = float(item.get("priceChangePercent", 0))
                hacim = float(item.get("quoteVolume", 0))
                if fiyat <= 0:
                    continue
                if sym == "BTCUSDT":
                    btc_str, btc_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
                elif sym == "ETHUSDT":
                    eth_str, eth_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
                elif sym == "SOLUSDT":
                    sol_str, sol_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
                elif sym == "BNBUSDT":
                    bnb_str, bnb_deg = f"{fiyat:,.2f} $ (%{deg:+.2f})", deg
                if hacim >= 2_000_000:
                    usdt_list.append((sym.replace("USDT", ""), fiyat, round(deg, 2)))
            except Exception:
                continue

    usdt_list.sort(key=lambda x: x[2], reverse=True)
    en_yukselenler = usdt_list[:5]
    en_dusenler = sorted(usdt_list, key=lambda x: x[2])[:5]

    long_list, short_list = [], []
    for _, v in aktifler.items():
        giris = float(v.get("giris", 0))
        df_s = kline_cek(v["sembol"], v["periyot"], limit=5)
        son = float(df_s["Close"].iloc[-1]) if df_s is not None else giris
        if v.get("yon") == "LONG":
            kz = ((son - giris) / giris * 100.0) if giris > 0 else 0.0
            long_list.append((v["sembol"].replace("USDT", ""), PERIYOT_ETIKET.get(v["periyot"], ""), v["formasyon"], round(kz, 2)))
        else:
            kz = ((giris - son) / giris * 100.0) if giris > 0 else 0.0
            short_list.append((v["sembol"].replace("USDT", ""), PERIYOT_ETIKET.get(v["periyot"], ""), v["formasyon"], round(kz, 2)))

    long_list.sort(key=lambda x: x[3], reverse=True)
    short_list.sort(key=lambda x: x[3], reverse=True)

    fig = plt.figure(figsize=(17.5, 10.5), facecolor="#060b19")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#060b19")
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0.0, 0.92), 1.0, 0.08, facecolor="#0f172a", edgecolor="none"))
    ax.text(0.025, 0.96, f"MSNGR PRO  •  {etiket}", color="#ffffff", fontsize=19, fontweight="bold", ha="left", va="center")
    ax.text(0.975, 0.96, simdi_str, color="#38bdf8", fontsize=14.5, fontweight="bold", ha="right", va="center")

    majors = [
        ("BTC", btc_str, btc_deg, 0.025),
        ("ETH", eth_str, eth_deg, 0.268),
        ("SOL", sol_str, sol_deg, 0.511),
        ("BNB", bnb_str, bnb_deg, 0.754),
    ]
    for m_ad, m_txt, m_deg, mx in majors:
        bg_c = "#15803d" if m_deg >= 0 else "#b91c1c"
        ec_c = "#4ade80" if m_deg >= 0 else "#f87171"
        ax.add_patch(patches.FancyBboxPatch((mx, 0.835), 0.221, 0.068, boxstyle="round,pad=0.005", facecolor=bg_c, edgecolor=ec_c, linewidth=1.2))
        ax.text(mx + 0.012, 0.869, f"{m_ad}: {m_txt}", color="#ffffff", fontsize=11.5, fontweight="bold", ha="left", va="center")

    for baslik_yd, liste_yd, renk_yd, rozet_yd, x_yd in [
        ("24S EN ÇOK YÜKSELENLER (İLK 5)", en_yukselenler, "#4ade80", "#16a34a", 0.025),
        ("24S EN ÇOK DÜŞENLER (İLK 5)", en_dusenler, "#f87171", "#dc2626", 0.51),
    ]:
        ax.add_patch(patches.FancyBboxPatch((x_yd, 0.51), 0.465, 0.305, boxstyle="round,pad=0.006", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
        ax.add_patch(plt.Rectangle((x_yd, 0.76), 0.465, 0.055, facecolor="#1e293b", edgecolor="none"))
        ax.text(x_yd + 0.018, 0.787, baslik_yd, color="#ffffff", fontsize=13.0, fontweight="bold", ha="left", va="center")
        y_row = 0.725
        for idx_y, (kod_h, fyt_h, deg_h) in enumerate(liste_yd):
            if idx_y % 2 == 0:
                ax.add_patch(plt.Rectangle((x_yd + 0.008, y_row - 0.021), 0.449, 0.042, facecolor="#131c31", edgecolor="none"))
            ax.text(x_yd + 0.018, y_row, kod_h, color="#ffffff", fontsize=12.5, fontweight="bold", ha="left", va="center")
            ax.text(x_yd + 0.25, y_row, f"{fiyat_fmt(fyt_h)} $", color="#e2e8f0", fontsize=12.0, fontweight="bold", ha="center", va="center")
            ax.text(x_yd + 0.448, y_row, f" %{deg_h:+.2f} ", color="#ffffff", fontsize=12.0, fontweight="bold", ha="right", va="center",
                     bbox=dict(boxstyle="round,pad=0.20", facecolor=rozet_yd, edgecolor="none"))
            y_row -= 0.048

    for baslik_p, liste_p, renk_p, x_p in [
        (f"AKTİF LONG POZİSYONLAR ({len(long_list)})", long_list, "#4ade80", 0.025),
        (f"AKTİF SHORT POZİSYONLAR ({len(short_list)})", short_list, "#f87171", 0.51),
    ]:
        ax.add_patch(patches.FancyBboxPatch((x_p, 0.065), 0.465, 0.425, boxstyle="round,pad=0.006", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
        ax.add_patch(plt.Rectangle((x_p, 0.435), 0.465, 0.055, facecolor="#1e293b", edgecolor="none"))
        ax.text(x_p + 0.018, 0.462, baslik_p, color=renk_p, fontsize=13.0, fontweight="bold", ha="left", va="center")
        yp = 0.40
        if not liste_p:
            ax.text(x_p + 0.018, yp, "Aktif sinyal bulunmuyor.", color="#94a3b8", fontsize=12.0, va="center")
        for idx_p, (s_ad, s_per, s_form, s_kz) in enumerate(liste_p[:7]):
            if idx_p % 2 == 0:
                ax.add_patch(plt.Rectangle((x_p + 0.008, yp - 0.021), 0.449, 0.042, facecolor="#131c31", edgecolor="none"))
            r_bg = "#16a34a" if s_kz >= 0 else "#dc2626"
            ax.text(x_p + 0.018, yp, f"{s_ad} ({s_per}) • {s_form}"[:34], color="#f8fafc", fontsize=12.0, fontweight="bold", ha="left", va="center")
            ax.text(x_p + 0.448, yp, f" %{s_kz:+.2f} ", color="#ffffff", fontsize=12.0, fontweight="bold", ha="right", va="center",
                     bbox=dict(boxstyle="round,pad=0.20", facecolor=r_bg, edgecolor="none"))
            yp -= 0.049

    ax.text(0.5, 0.028, "MSNGR PRO  •  Binance USDT Piyasa & Portföy Karnesi  •  Yatırım tavsiyesi değildir.", color="#cbd5e1", fontsize=12.0, fontweight="bold", ha="center", va="center")
    fig.savefig(KRIPTO_RAPOR_GORSEL, dpi=180, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig)

    if TOKEN and CHAT_ID and os.path.exists(KRIPTO_RAPOR_GORSEL):
        tg_doc = "https://" + "api.telegram.org/bot" + str(TOKEN) + "/sendDocument"
        with open(KRIPTO_RAPOR_GORSEL, "rb") as f:
            requests.post(
                tg_doc,
                data={"chat_id": CHAT_ID, "message_thread_id": int(TOPIC_KRIPTO_ID), "caption": f"📊 *{etiket}* — {simdi_str}"},
                files={"document": f},
                timeout=30,
            )
        os.remove(KRIPTO_RAPOR_GORSEL)
    
if __name__ == "__main__":
    ana_calistir()
