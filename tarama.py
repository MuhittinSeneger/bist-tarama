import json
import os
import re
import time
from datetime import datetime, timedelta, timezone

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
MIN_RR_ORANI = 1.5
MIN_HACIM_ORANI = 1.2             # Hacim en az 1.2x olmalı
KIRILIM_ALT_YAKINLIK_PCT = 0.025  # Direncin en fazla %2.5 altında olmalı
KIRILIM_UST_TOLERANS_PCT = 0.010  # Direnci en fazla %1.0 geçmiş olmalı

BAR_SAYISI = 120
PERIYOTLAR = ["1h", "1d", "1wk"]
PERIYOT_GECMIS = {"1h": "1mo", "1d": "1y", "1wk": "3y"}
PERIYOT_ETIKET = {"1h": "SAATLİK (1S)", "1d": "GÜNLÜK (G)", "1wk": "HAFTALIK (H)"}
PERIYOT_KISA = {"1h": "1S", "1d": "G", "1wk": "H"}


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
        if periyot == "1wk" and not (84.0 <= med_saat <= 336.0):
            return False
        return True
    except Exception:
        return True


def veri_cek(sembol, periyot):
    gecmis = PERIYOT_GECMIS.get(periyot, "1y")
    try:
        if sembol in ENDEKSLER or sembol in {"XBANK", "XUSIN"}:
            raw = bp.Index(sembol).history(period=gecmis, interval=periyot)
        else:
            raw = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
        df = df_normalize(raw)
        if df is None or not periyot_gercek_mi(df, periyot):
            return None
        return df.tail(BAR_SAYISI).copy()
    except Exception as e:
        print(f"[VERI-HATA] {sembol} {periyot}: {e}", flush=True)
        return None


def temel_veri_al(sembol):
    if sembol in ENDEKSLER:
        return "-", "-"
    try:
        info = getattr(bp.Ticker(sembol), "info", {}) or {}
        fk = info.get("trailingPE") or info.get("pe") or info.get("fk")
        pddd = info.get("priceToBook") or info.get("pb") or info.get("pddd")
        fk_str = f"{float(fk):.2f}" if fk else "-"
        pddd_str = f"{float(pddd):.2f}" if pddd else "-"
        return fk_str, pddd_str
    except Exception:
        return "-", "-"


def rsi_serisi_hesapla(close_series, periyot=14):
    delta = close_series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=periyot, min_periods=periyot).mean()
    avg_loss = loss.rolling(window=periyot, min_periods=periyot).mean()
    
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

        if float(np.min(low[-12:])) <= lo_val * 1.025 and tetik_0214 * 0.975 <= fiyat <= tetik_0214 * 1.01:
            hedef = round(hedef_0618 if hedef_0618 > fiyat * 1.05 else hedef_0786, 2)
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

        # 1) Golden Zone (0.50 - 0.618) Destek Dönüşü (YUKARI)
        if fib_0618 * 0.985 <= float(np.min(low[-6:])) <= fib_0500 * 1.015 and fib_0500 * 0.975 <= fiyat <= fib_0500 * 1.01:
            hedef = round(hi_val if hi_val > fiyat * 1.05 else hedef_ext_1272, 2)
            stop = round(fib_0618 * 0.975, 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[i_hi], fib_0500), (idx_str[-1], fib_0500)],
                ]
                return ("Fib Golden Zone AL", round(fib_0500, 2), hedef, stop, cizgiler, yon)

        # 2) Tepe Bölgesi Red / SAT (ASAGI)
        if float(np.max(high[-12:])) >= hi_val * 0.98 and fib_0382 * 0.99 <= fiyat <= fib_0382 * 1.025:
            hedef = round(fib_0786 if fib_0786 < fiyat * 0.95 else lo_val, 2)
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
def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon, durum_etiket, rr, rsi, hacim_orani):
    dosya = f"grafik_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
    hacim_var = bool("Volume" in df.columns and float(df["Volume"].fillna(0).sum()) > 0.0)

    fiyat = float(df["Close"].iloc[-1])
    onceki = float(df["Close"].iloc[-2]) if len(df) >= 2 else fiyat
    degisim_pct = ((fiyat - onceki) / onceki * 100.0) if onceki > 0 else 0.0
    fk_str, pddd_str = temel_veri_al(sembol)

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
            figsize=(14.2, 7.4),
            returnfig=True,
            **alines_kwargs,
        )

        fig_mpf.patch.set_facecolor(bg_ana)
        fig_mpf.subplots_adjust(left=0.055, right=0.695, top=0.90, bottom=0.08, hspace=0.08)

        ax_rsi = axes[-2] if hacim_var else axes[-1]
        ax_rsi.axhline(70, color="#ef4444", linestyle=":", linewidth=0.8, alpha=0.7)
        ax_rsi.axhline(30, color="#22c55e", linestyle=":", linewidth=0.8, alpha=0.7)
        ax_rsi.set_ylim(10, 90)
        ax_rsi.text(0.01, 0.82, f"RSI(14): {rsi}", transform=ax_rsi.transAxes, color="#cbd5e1", fontsize=8, fontweight="bold")

        fig_mpf.text(0.055, 0.945, f"{sembol}  |  {etiket}  |  {formasyon_ad} ({yon}) • {durum_etiket}", color="#f8fafc", fontsize=12.0, fontweight="bold")
        fig_mpf.text(0.695, 0.945, "[1S / G / H] MSNGR BOT", color="#38bdf8", fontsize=9.5, fontweight="bold", ha="right",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor="#334155"))

        # Arka Plan Şeffaf MSNGR Filigranı
        fig_mpf.text(0.37, 0.52, "MSNGR", fontsize=95, fontweight="bold", color="#ffffff", alpha=0.055, ha="center", va="center", rotation=22)

        # Sağ Panel: MSNGR SİNYAL KARTI
        ax_card = fig_mpf.add_axes([0.72, 0.08, 0.255, 0.82])
        ax_card.set_facecolor(bg_kart)
        ax_card.set_xticks([])
        ax_card.set_yticks([])
        for spine in ax_card.spines.values():
            spine.set_edgecolor(border_renk)
            spine.set_linewidth(1.2)

        ax_card.text(0.06, 0.945, "((•)) MSNGR SİNYAL KARTI", color="#f8fafc", fontsize=10.5, fontweight="bold", ha="left", va="center")

        hero_box = patches.FancyBboxPatch((0.05, 0.81), 0.90, 0.095, boxstyle="round,pad=0.01", facecolor=bg_kutu, edgecolor=border_renk, linewidth=1.0)
        ax_card.add_patch(hero_box)
        ax_card.text(0.09, 0.858, f"{fiyat:.2f} TL", color="#ffffff", fontsize=16, fontweight="bold", ha="left", va="center")

        deg_renk = "#22c55e" if degisim_pct >= 0 else "#ef4444"
        deg_bg = "#14532d" if degisim_pct >= 0 else "#7f1d1d"
        deg_ok = "▲" if degisim_pct >= 0 else "▼"
        ax_card.text(0.91, 0.858, f" %{degisim_pct:+.2f} {deg_ok} ", color=deg_renk, fontsize=9.5, fontweight="bold", ha="right", va="center",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=deg_bg, edgecolor="none"))

        durum_renk = "#22c55e" if "TAM KIRILIM" in durum_etiket else "#f59e0b"
        durum_bg = "#14532d" if "TAM KIRILIM" in durum_etiket else "#78350f"
        ax_card.text(0.06, 0.755, "Durum:", color="#94a3b8", fontsize=8.8, ha="left", va="center")
        ax_card.text(0.25, 0.755, f" ● {durum_etiket} ", color=durum_renk, fontsize=7.8, fontweight="bold", ha="left", va="center",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor=durum_bg, edgecolor="none"))

        ax_card.text(0.06, 0.70, "Formasyon:", color="#94a3b8", fontsize=8.8, ha="left", va="center")
        ax_card.text(0.34, 0.70, f"{formasyon_ad} ({yon})", color="#38bdf8", fontsize=8.8, fontweight="bold", ha="left", va="center")

        # Görsel Stop -> %85 Hedef -> Teorik Hedef İlerleme Çubuğu
        bar_y = 0.585
        ax_card.plot([0.07, 0.93], [bar_y, bar_y], color="#334155", linewidth=5.0, solid_capstyle="round")

        aralik = abs(hedef - stop) if abs(hedef - stop) > 1e-6 else 1.0
        oran = np.clip(abs(fiyat - stop) / aralik, 0.03, 0.97)
        fiyat_x = 0.07 + oran * 0.86
        hedef85_x = 0.07 + 0.85 * 0.86

        ax_card.plot([0.07, fiyat_x], [bar_y, bar_y], color="#22c55e", linewidth=5.0, solid_capstyle="round")
        ax_card.plot(fiyat_x, bar_y, marker="o", markersize=8, color="#ffffff", markeredgecolor="#22c55e", markeredgewidth=2)
        ax_card.plot([hedef85_x, hedef85_x], [bar_y - 0.02, bar_y + 0.02], color="#f59e0b", linewidth=1.5)

        hedef_85_val = stop + (hedef - stop) * 0.85
        if __name__ == "__main__":
    tara()
