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


def sembol_listesi_al():
    etiket_map = dict(FALLBACK_SEMBOL_ETIKET)
    try:
        if hasattr(bp, "index_components"):
            for endeks, etiket in [("XU030", "BIST30"), ("XU100", "BIST100")]:
                try:
                    liste = bp.index_components(endeks)
                    for s in liste:
                        sym = str(s).strip().upper()
                        if sym:
                            etiket_map.setdefault(sym, etiket)
                except Exception:
                    pass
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
    d.index = pd.to_datetime(d.index)
    d = d.sort_index()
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
        diffs = np.diff(idx.view("i8")) / 1e9
        if len(diffs) == 0:
            return False
        med_gun = float(np.median(diffs)) / 86400.0
        if periyot == "1d" and not (0.7 <= med_gun <= 4.5):
            return False
        if periyot == "1wk" and not (4.5 <= med_gun <= 12.0):
            return False
        return True
    except Exception:
        return True


def veri_cek(sembol, periyot):
    gecmis = PERIYOT_GECMIS.get(periyot, "1y")
    try:
        if sembol in ("XU100", "XU030"):
            raw = bp.Index(sembol).history(period=gecmis, interval=periyot)
        else:
            raw = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
        df = df_normalize(raw)
        if df is None:
            return None
        if not periyot_gercek_mi(df, periyot):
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
    ort = df["Volume"].iloc[-(periyot + 1):-1].mean()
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
    cizgiler: [ [(tarih_str, fiyat), (tarih_str, fiyat)], ... ]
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

    # 1. İkili Dip (Double Bottom)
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
                ok, yon, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[d1], v1), (idx_str[t_mid], boyun), (idx_str[d2], v2)],
                        [(idx_str[t_mid], boyun), (idx_str[-1], boyun)],
                    ]
                    return ("İkili Dip", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 2. İkili Tepe (Double Top)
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
                ok, yon, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[t1], v1), (idx_str[d_mid], boyun), (idx_str[t2], v2)],
                        [(idx_str[d_mid], boyun), (idx_str[-1], boyun)],
                    ]
                    return ("İkili Tepe", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 3. TOBO (Ters Omuz Baş Omuz)
    if len(dip_idx) >= 3:
        s1, bas, s2 = int(dip_idx[-3]), int(dip_idx[-2]), int(dip_idx[-1])
        v_s1, v_bas, v_s2 = float(low[s1]), float(low[bas]), float(low[s2])
        t_sol = [int(t) for t in tepe_idx if s1 < t < bas]
        t_sag = [int(t) for t in tepe_idx if bas < t < s2]
        if t_sol and t_sag and (s2 - s1) <= 100:
            p1, p2 = max(t_sol, key=lambda x: high[x]), max(t_sag, key=lambda x: high[x])
            boyun = (float(high[p1]) + float(high[p2])) / 2.0
            if v_bas < v_s1 * 0.96 and v_bas < v_s2 * 0.96 and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12:
                yukseklik = max(boyun - v_bas, fiyat * 0.04)
                hedef = round(boyun + yukseklik, 2)
                stop = round(min(v_s1, v_s2) * 0.98, 2)
                ok, yon, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)],
                        [(idx_str[p1], float(high[p1])), (idx_str[p2], float(high[p2]))],
                    ]
                    return ("TOBO", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 4. OBO (Omuz Baş Omuz)
    if len(tepe_idx) >= 3:
        s1, bas, s2 = int(tepe_idx[-3]), int(tepe_idx[-2]), int(tepe_idx[-1])
        v_s1, v_bas, v_s2 = float(high[s1]), float(high[bas]), float(high[s2])
        d_sol = [int(d) for d in dip_idx if s1 < d < bas]
        d_sag = [int(d) for d in dip_idx if bas < d < s2]
        if d_sol and d_sag and (s2 - s1) <= 100:
            k1, k2 = min(d_sol, key=lambda x: low[x]), min(d_sag, key=lambda x: low[x])
            boyun = (float(low[k1]) + float(low[k2])) / 2.0
            if v_bas > v_s1 * 1.04 and v_bas > v_s2 * 1.04 and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12:
                yukseklik = max(v_bas - boyun, fiyat * 0.04)
                hedef = round(boyun - yukseklik, 2)
                stop = round(max(v_s1, v_s2) * 1.02, 2)
                ok, yon, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)],
                        [(idx_str[k1], float(low[k1])), (idx_str[k2], float(low[k2]))],
                    ]
                    return ("OBO", round(boyun, 2), hedef, stop, cizgiler, yon)

    return None


# ==================== GRAFİK ÇİZİMİ ====================
def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon):
    dosya = f"grafik_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
    mc = mpf.make_marketcolors(up="#26a69a", down="#ef5350", edge="inherit", wick="inherit", volume="in")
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
            volume="Volume" in df.columns and df["Volume"].sum() > 0,
            title=f"{sembol} | {etiket} | {formasyon_ad} ({yon}) | Boyun:{boyun} Hedef:{hedef} Stop:{stop}",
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

    satirlar = []
    for item in basarili:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), "HEDEF (BAŞARILI)", str(item.get("fiyat", "-"))])
    for item in stop:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), "STOP", str(item.get("fiyat", "-"))])
    for item in iptal:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), "İPTAL", str(item.get("fiyat", "-"))])
    for item in yeni[:12]:
        satirlar.append([item.get("sembol", "-"), item.get("periyot", "-"), item.get("formasyon", "-"), f"YENİ ({item.get('yon', '')})", str(item.get("fiyat", "-"))])

    if not satirlar:
        satirlar.append(["-", "-", "Bugün yeni olay yok", "TAKİPTE", str(aktif_sayisi)])

    fig_h = max(4.2, 2.4 + len(satirlar) * 0.42)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")

    baslik = f"BIST GÜN SONU FORMASYON ÖZETİ ({tarih})"
    alt = f"Aktif Takip: {aktif_sayisi}  |  Yeni: {len(yeni)}  |  Başarılı: {len(basarili)}  |  Stop: {len(stop)}  |  İptal: {len(iptal)}"
    ax.text(0.5, 0.96, baslik, color="#f8fafc", fontsize=14, fontweight="bold", ha="center", va="top")
    ax.text(0.5, 0.90, alt, color="#94a3b8", fontsize=10, ha="center", va="top")

    kolonlar = ["Sembol", "Periyot", "Formasyon", "Durum", "Fiyat"]
    tablo = ax.table(cellText=satirlar, colLabels=kolonlar, cellLoc="center", loc="center", bbox=[0.03, 0.05, 0.94, 0.78])
    tablo.auto_set_font_size(False)
    tablo.set_fontsize(9.5)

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
            else:
                bg = "#1e293b" if r % 2 == 0 else "#0f172a"
            cell.set_facecolor(bg)
            cell.set_text_props(color="#f8fafc")

    try:
        plt.savefig(OZET_GORSEL_DOSYASI, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return OZET_GORSEL_DOSYASI if os.path.exists(OZET_GORSEL_DOSYASI) else None
    except Exception as e:
        plt.close(fig)
        print(f"[OZET-GORSEL-HATA] {e}", flush=True)
        return None


# ==================== TELEGRAM ====================
def telegram_foto_gonder(resim_yolu, mesaj):
    if not TOKEN or not CHAT_ID or not resim_yolu or not os.path.exists(resim_yolu):
        return None
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    try:
        with open(resim_yolu, "rb") as foto:
            yanit = requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": mesaj[:1024], "parse_mode": "Markdown"},
                files={"photo": foto},
                timeout=30,
            )
        if yanit.status_code == 200 and yanit.json().get("ok"):
            return yanit.json()["result"]["message_id"]
        print(f"[TG-FOTO-HATA] {yanit.text}", flush=True)
    except Exception as e:
        print(f"[TG-FOTO-BAGLANTI] {e}", flush=True)
    return None


def telegram_mesaj_gonder(mesaj, reply_to_message_id=None):
    if not TOKEN or not CHAT_ID:
        return None
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": mesaj, "parse_mode": "Markdown"}
    if reply_to_message_id:
        payload["reply_to_message_id"] = int(reply_to_message_id)
        payload["allow_sending_without_reply"] = True
    try:
        yanit = requests.post(url, data=payload, timeout=30)
        if yanit.status_code == 200 and yanit.json().get("ok"):
            return yanit.json()["result"]["message_id"]
        print(f"[TG-MESAJ-HATA] {yanit.text}", flush=True)
    except Exception as e:
        print(f"[TG-MESAJ-BAGLANTI] {e}", flush=True)
    return None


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
                baslik = "✅ *FORMASYON HEDEFİNE ULAŞTI*"
                ozet["basarili"].append({"sembol": sembol, "periyot": etiket_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})
            elif sonuc_durum == "STOP":
                baslik = "🛑 *FORMASYON STOP OLDU*"
                ozet["stop"].append({"sembol": sembol, "periyot": etiket_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})
            else:
                baslik = "⚠️ *FORMASYON İPTAL OLDU*"
                ozet["iptal"].append({"sembol": sembol, "periyot": etiket_tf, "formasyon": form_ad, "fiyat": round(son_fiyat, 2)})

            reply_msg = (
                f"{baslik}\n"
                f"• Sembol: *{sembol}* ({etiket_tf})\n"
                f"• Formasyon: *{form_ad}* ({yon})\n"
                f"• Son Fiyat: *{son_fiyat:.2f}* | Boyun: *{boyun:.2f}*\n"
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


# ==================== ANA TARAMA ====================
def tara():
    print(f"[BASLANGIC] {tr_simdi().strftime('%Y-%m-%d %H:%M:%S')} TSİ", flush=True)
    if not TOKEN or not CHAT_ID:
        print("[HATA] TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID eksik.", flush=True)
        return

    aktifler = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()

    # 1. Önce aktif formasyonların hedef / stop / iptal durumunu kontrol et (reply döner)
    aktif_formasyonlari_kontrol_et(aktifler, ozet)

    # 2. Yeni günlük ve haftalık formasyonları tara
    semboller, etiket_map = sembol_listesi_al()
    for sembol in semboller:
        for periyot in PERIYOTLAR:
            df = veri_cek(sembol, periyot)
            if df is None:
                continue

            sonuc = formasyon_bul(df)
            if not sonuc:
                continue

            formasyon_ad, boyun, hedef, stop, cizgiler, yon = sonuc
            fiyat = float(df["Close"].iloc[-1])
            _, _, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            anahtar = f"{sembol}_{periyot}_{formasyon_ad}_{yon}"

            # Devam eden formasyonu tekrar gönderme
            mevcut = aktifler.get(anahtar)
            if mevcut and mevcut.get("durum") == "AKTIF":
                continue

            rsi = rsi_hesapla(df["Close"])
            hacim_orani = hacim_orani_hesapla(df)
            etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)
            pazar_etiket = etiket_map.get(sembol, "BIST")

            grafik_yolu = grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon)
            mesaj = (
                f"📈 *{sembol}* ({pazar_etiket} | *{etiket_tf}*)\n"
                f"• Formasyon: *{formasyon_ad}* ({yon})\n"
                f"• Fiyat: *{fiyat:.2f}* | Boyun: *{boyun:.2f}*\n"
                f"• Hedef: *{hedef:.2f}* | Stop: *{stop:.2f}* | R/R: *{rr}*\n"
                f"• RSI(14): *{rsi}* | Hacim Oranı: *{hacim_orani}x*"
            )

            msg_id = telegram_foto_gonder(grafik_yolu, mesaj) if grafik_yolu else telegram_mesaj_gonder(mesaj)
            if msg_id:
                aktifler[anahtar] = {
                    "sembol": sembol,
                    "periyot": periyot,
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

    json_kaydet(TAKIP_DOSYASI, aktifler)
    json_kaydet(OZET_DOSYASI, ozet)

    # 3. Gün sonu tablo görselli özet raporu
    gun_sonu_raporu_gonder(aktifler, ozet)
    print("[BITIS] Tarama tamamlandı.", flush=True)


if __name__ == "__main__":
    tara()
