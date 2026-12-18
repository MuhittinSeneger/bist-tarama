import os
import json
import time
import requests
import numpy as np
import pandas as pd
import mplfinance as mpf
from scipy.signal import argrelextrema
from datetime import datetime, timedelta, timezone
import borsapy as bp

# ==================== AYARLAR ====================
TOKEN = os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")

TAKIP_DOSYASI = "aktif_formasyonlar.json"
OZET_DOSYASI = "gunluk_ozet.json"

MIN_RR_ORANI = 1.5
BAR_SAYISI = 120
PERIYOTLAR = ["15m", "60m", "240m", "1d", "1wk"]
PERIYOT_GECMIS = {
    "15m": "1mo",
    "60m": "3mo",
    "240m": "6mo",
    "1d": "1y",
    "1wk": "2y",
}
PERIYOT_ETIKET = {
    "15m": "15 DK",
    "60m": "1 SAAT",
    "240m": "4 SAAT",
    "1d": "GÜNLÜK",
    "1wk": "HAFTALIK",
}


# ==================== YARDIMCI FONKSİYONLAR ====================
def tr_simdi():
    return datetime.now(timezone(timedelta(hours=3)))


def json_yukle(dosya, varsayilan):
    if os.path.exists(dosya):
        try:
            with open(dosya, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARN] JSON yükleme hatası ({dosya}): {e}", flush=True)
    return varsayilan


def json_kaydet(dosya, veri):
    try:
        with open(dosya, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN] JSON kaydetme hatası ({dosya}): {e}", flush=True)


def ozet_yukle():
    bugun = tr_simdi().strftime("%Y-%m-%d")
    varsayilan = {
        "tarih": bugun,
        "rapor_gonderildi": False,
        "yeni": [],
        "basarili": [],
        "stop": [],
    }
    veri = json_yukle(OZET_DOSYASI, varsayilan)
    if veri.get("tarih") != bugun:
        return varsayilan
    return veri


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


def telegram_foto_gonder(resim_yolu, mesaj):
    if not TOKEN or not CHAT_ID:
        return None
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    try:
        with open(resim_yolu, "rb") as foto:
            yanit = requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": mesaj, "parse_mode": "Markdown"},
                files={"photo": foto},
                timeout=30,
            )
        if yanit.status_code == 200:
            data = yanit.json()
            if data.get("ok"):
                return data["result"]["message_id"]
        print("[WARN] Telegram gönderim hatası:", yanit.text, flush=True)
    except Exception as e:
        print("[WARN] Telegram bağlantı hatası:", e, flush=True)
    return None


def telegram_mesaj_gonder(mesaj, reply_to_message_id=None):
    if not TOKEN or not CHAT_ID:
        return None
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": mesaj,
        "parse_mode": "Markdown",
    }
    if reply_to_message_id:
        payload["reply_to_message_id"] = reply_to_message_id
    try:
        yanit = requests.post(url, data=payload, timeout=30)
        if yanit.status_code == 200:
            data = yanit.json()
            if data.get("ok"):
                return data["result"]["message_id"]
        print("[WARN] Telegram mesaj hatası:", yanit.text, flush=True)
    except Exception as e:
        print("[WARN] Telegram bağlantı hatası:", e, flush=True)
    return None


def hisse_ve_endeksleri_getir():
    semboller = ["XU100", "XU030"]
    etiket_map = {"XU100": "ENDEKS", "XU030": "ENDEKS"}

    for fn_name in ("ana_pazar", "yildiz_pazar", "bist_tickers", "tickers", "symbols"):
        fn = getattr(bp, fn_name, None)
        if callable(fn):
            try:
                liste = fn()
                if liste:
                    for s in liste:
                        kod = str(s).strip().upper()
                        if kod and kod not in etiket_map:
                            semboller.append(kod)
                            etiket_map[kod] = "BIST"
                    print(f"[INFO] Sembol listesi bp.{fn_name}() ile alındı: {len(semboller)}", flush=True)
                    return semboller, etiket_map
            except Exception as e:
                print(f"[WARN] bp.{fn_name}() hatası: {e}", flush=True)

    bist_fallback = [
        "AEFES", "AKBNK", "ALARK", "ARCLK", "ASELS", "ASTOR", "BIMAS", "BRSAN",
        "DOAS", "EKGYO", "ENKAI", "EREGL", "FROTO", "GARAN", "GUBRF", "HEKTS",
        "ISCTR", "KCHOL", "KONTR", "KOZAL", "KRDMD", "MGROS", "ODAS", "OYAKC",
        "PETKM", "PGSUS", "SAHOL", "SASA", "SISE", "SMRTG", "SOKM", "TAVHL",
        "TCELL", "THYAO", "TKFEN", "TOASO", "TSKB", "TTKOM", "TUPRS", "ULKER",
        "VAKBN", "VESTL", "YKBNK",
    ]
    for s in bist_fallback:
        if s not in etiket_map:
            semboller.append(s)
            etiket_map[s] = "BIST"
    print(f"[WARN] Dinamik pazar metodu bulunamadı, fallback kullanılıyor: {len(semboller)}", flush=True)
    return semboller, etiket_map


def veri_cek(sembol, periyot):
    gecmis = PERIYOT_GECMIS.get(periyot, "1y")
    try:
        if sembol in ("XU100", "XU030"):
            df = bp.Index(sembol).history(period=gecmis, interval=periyot)
        else:
            df = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
        if df is None or df.empty:
            return None

        if periyot in ("15m", "60m", "240m") and len(df) >= 3:
            idx = pd.to_datetime(df.index)
            diffs = idx.to_series().diff().dt.total_seconds().dropna()
            if not diffs.empty:
                med_sec = float(diffs.median())
                if med_sec >= 20 * 3600:
                    print(f"[WARN] {sembol} {periyot} sahte günlük veri atlandı (med_sec={med_sec})", flush=True)
                    return None

        return df.tail(BAR_SAYISI).copy()
    except Exception as e:
        print(f"[WARN] {sembol} {periyot} veri hatası: {e}", flush=True)
        return None


def formasyon_bul(df):
    # Mevcut çalışan formasyon_bul gövdeni buraya yerleştir.
    # Dönüş: (formasyon_adi, boyun, hedef, stop, cizgiler) veya None
    yuksekler = df["High"].to_numpy()
    dusukler = df["Low"].to_numpy()
    if len(yuksekler) < 30:
        return None
    _ = argrelextrema(yuksekler, np.greater, order=5)[0]
    _ = argrelextrema(dusukler, np.less, order=5)[0]
    return None


def tara():
    print(
        f"=== Tarama Başladı | TOKEN={bool(TOKEN)} CHAT_ID={bool(CHAT_ID)} "
        f"bp={getattr(bp, '__version__', '?')} ===",
        flush=True,
    )
    if not TOKEN or not CHAT_ID:
        print("[WARN] TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID eksik, çıkılıyor.", flush=True)
        return

    semboller, etiket_map = hisse_ve_endeksleri_getir()
    aktif = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()

    json_kaydet(TAKIP_DOSYASI, aktif)
    json_kaydet(OZET_DOSYASI, ozet)

    veri_sayisi = 0
    yeni_sayisi = 0

    for sembol in semboller:
        for periyot in PERIYOTLAR:
            df = veri_cek(sembol, periyot)
            if df is None or len(df) < 30:
                continue
            veri_sayisi += 1

            sonuc = formasyon_bul(df)
            if not sonuc:
                continue

            formasyon_adi, boyun, hedef, stop, cizgiler = sonuc
            son_fiyat = float(df["Close"].iloc[-1])
            risk = abs(son_fiyat - stop)
            odul = abs(hedef - son_fiyat)
            rr = (odul / risk) if risk > 0 else 0.0
            if rr < MIN_RR_ORANI:
                continue

            anahtar = f"{sembol}_{periyot}_{formasyon_adi}"
            if anahtar in aktif:
                continue

            rsi = rsi_hesapla(df["Close"])
            hacim = hacim_orani_hesapla(df)
            mesaj = (
                f"*{sembol}* ({etiket_map.get(sembol, 'BIST')}) - *{PERIYOT_ETIKET.get(periyot, periyot)}*\n"
                f"Formasyon: *{formasyon_adi}*\n"
                f"Fiyat: `{son_fiyat:.2f}` | Boyun: `{boyun:.2f}`\n"
                f"Hedef: `{hedef:.2f}` | Stop: `{stop:.2f}` | R/R: `{rr:.2f}`\n"
                f"RSI: `{rsi}` | Hacim Oranı: `{hacim}`"
            )
            msg_id = telegram_mesaj_gonder(mesaj)
            aktif[anahtar] = {
                "sembol": sembol,
                "periyot": periyot,
                "formasyon": formasyon_adi,
                "hedef": float(hedef),
                "stop": float(stop),
                "zaman": tr_simdi().isoformat(),
                "message_id": msg_id,
            }
            ozet["yeni"].append(anahtar)
            yeni_sayisi += 1
            time.sleep(0.2)

    json_kaydet(TAKIP_DOSYASI, aktif)
    json_kaydet(OZET_DOSYASI, ozet)
    print(
        f"Tarama Bitti | Veri: {veri_sayisi} | Yeni: {yeni_sayisi} | Aktif: {len(aktif)}",
        flush=True,
    )


if __name__ == "__main__":
    tara()
