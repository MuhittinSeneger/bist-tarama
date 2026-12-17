import os
import json
import time
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd
import borsapy as bp
import mplfinance as mpf
from scipy.signal import argrelextrema

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# AYARLAR
PERIYOTLAR = ["15m", "1h", "4h", "1d"]
PERIYOT_ETIKET = {
    "15m": "15dk",
    "1h": "1S",
    "4h": "4S",
    "1d": "G"
}
PERIYOT_GECMIS = {
    "15m": "1mo",
    "1h": "1mo",
    "4h": "3mo",
    "1d": "1y"
}
BAR_SAYISI = 90
MIN_RR_ORANI = 1.5
TAKIP_DOSYASI = "aktif_formasyonlar.json"
ISTATISTIK_DOSYASI = "istatistik.json"


def tr_simdi():
    return datetime.now(timezone(timedelta(hours=3)))


def json_yukle(dosya, varsayilan):
    if os.path.exists(dosya):
        try:
            with open(dosya, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"JSON yükleme hatası ({dosya}):", e)
            return varsayilan
    return varsayilan


def json_kaydet(dosya, veri):
    with open(dosya, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)


def telegram_foto_gonder(resim_yolu, mesaj):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    try:
        with open(resim_yolu, "rb") as img:
            resp = requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": mesaj, "parse_mode": "Markdown"},
                files={"photo": img},
                timeout=30
            )
        print(f"Telegram Foto Yanıtı ({resp.status_code}): {resp.text[:300]}")
        veri = resp.json()
        if veri.get("ok"):
            return veri["result"]["message_id"]
    except Exception as e:
        print("Telegram fotoğraf gönderme hatası:", e)
    return None


def telegram_mesaj_gonder(mesaj, mesaj_id=None):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": mesaj,
        "parse_mode": "Markdown"
    }
    if mesaj_id:
        payload["reply_to_message_id"] = mesaj_id
    try:
        resp = requests.post(url, data=payload, timeout=30)
        print(f"Telegram Mesaj Yanıtı ({resp.status_code}): {resp.text[:300]}")
    except Exception as e:
        print("Telegram mesaj gönderme hatası:", e)


def endeks_listesi_cek(kod):
    try:
        comps = bp.Index(kod).components
        if isinstance(comps, pd.DataFrame) and "symbol" in comps.columns:
            sonuc = set(comps["symbol"].tolist())
        else:
            sonuc = {c["symbol"] if isinstance(c, dict) else c for c in comps}
        print(f"Endeks {kod}: {len(sonuc)} hisse çekildi.")
        return sonuc
    except Exception as e:
        print(f"Endeks çekme hatası ({kod}):", e)
        return set()


def hisse_ve_endeksleri_getir():
    bist30 = endeks_listesi_cek("XU030")
    bist100 = endeks_listesi_cek("XU100")
    yildiz = endeks_listesi_cek("XYLDZ")
    ana = endeks_listesi_cek("XANA")

    tum_hisseler = sorted(list(yildiz | ana)) if (yildiz or ana) else sorted(list(bist100))
    etiket_map = {}
    for h in tum_hisseler:
        if h in bist30:
            etiket_map[h] = "BIST30"
        elif h in bist100:
            etiket_map[h] = "BIST100"
        else:
            etiket_map[h] = "BIST"

    for idx in ["XU030", "XU100"]:
        if idx not in tum_hisseler:
            tum_hisseler.insert(0, idx)
        etiket_map[idx] = "ENDEKS"

    print(f"Toplam taranacak sembol sayısı: {len(tum_hisseler)}")
    return tum_hisseler, etiket_map


def rsi_hesapla(seri, periyot=14):
    fark = seri.diff()
    kazanc = fark.clip(lower=0).ewm(alpha=1 / periyot, adjust=False).mean()
    kayip = (-fark.clip(upper=0)).ewm(alpha=1 / periyot, adjust=False).mean()
    rs = kazanc / kayip.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    son = rsi.iloc[-1]
    return round(float(son), 1) if pd.notna(son) else 50.0


def hacim_orani_hesapla(df):
    if "Volume" not in df.columns or len(df) < 21:
        return 1.0
    ort_hacim = df["Volume"].iloc[-21:-1].mean()
    son_hacim = df["Volume"].iloc[-1]
    if ort_hacim and ort_hacim > 0:
        return round(float(son_hacim / ort_hacim), 2)
    return 1.0


def formasyon_bul(df):
    fiyatlar = df["Close"].values
    yuksekler = df["High"].values
    dusukler = df["Low"].values
    n = len(df)
    son_fiyat = fiyatlar[-1]

    tepe_idx = argrelextrema(yuksekler, np.greater, order=5)[0]
    dip_idx = argrelextrema(dusukler, np.less, order=5)[0]

    if len(tepe_idx) < 3 or len(dip_idx) < 3:
        return None

    t1, t2, t3 = yuksekler[tepe_idx[-3]], yuksekler[tepe_idx[-2]], yuksekler[tepe_idx[-1]]
    d1, d2, d3 = dusukler[dip_idx[-3]], dusukler[dip_idx[-2]], dusukler[dip_idx[-1]]

    # TAZELİK FİLTRESİ: Son tepe veya dip en fazla son 10 mum içinde oluşmuş olmalı
    son_olay_yakin = (tepe_idx[-1] >= n - 10) or (dip_idx[-1] >= n - 10)
    if not son_olay_yakin:
        return None

    # 1. ÇİFT DİP
    if abs(d2 - d3) / d2 < 0.015 and dip_idx[-1] > dip_idx[-2]:
        aradaki_tepeler = [yuksekler[i] for i in tepe_idx if dip_idx[-2] < i < dip_idx[-1]]
        boyun = max(aradaki_tepeler) if aradaki_tepeler else t3
        dip_min = min(d2, d3)
        if boyun > dip_min and boyun * 0.985 <= son_fiyat <= boyun * 1.018:
            hedef = boyun + (boyun - dip_min)
            stop = dip_min * 0.985
            cizgiler = [[(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
            return ("ÇİFT DİP", boyun, hedef, stop, cizgiler)

    # 2. ÇİFT TEPE
    if abs(t2 - t3) / t2 < 0.015 and tepe_idx[-1] > tepe_idx[-2]:
        aradaki_dipler = [dusukler[i] for i in dip_idx if tepe_idx[-2] < i < tepe_idx[-1]]
        boyun = min(aradaki_dipler) if aradaki_dipler else d3
        tepe_max = max(t2, t3)
        if boyun < tepe_max and boyun * 0.982 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (tepe_max - boyun)
            stop = tepe_max * 1.015
            cizgiler = [[(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
            return ("ÇİFT TEPE", boyun, hedef, stop, cizgiler)

    # 3. TOBO
    if d2 < d1 and d2 < d3 and abs(d1 - d3) / d1 < 0.025:
        boyun = max(t2, t3)
        if boyun > d2 and boyun * 0.985 <= son_fiyat <= boyun * 1.018:
            hedef = boyun + (boyun - d2)
            stop = d3 * 0.985
            cizgiler = [[(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
            return ("TOBO FORMASYONU", boyun, hedef, stop, cizgiler)

    # 4. OBO
    if t2 > t1 and t2 > t3 and abs(t1 - t3) / t1 < 0.025:
        boyun = min(d2, d3)
        if boyun < t2 and boyun * 0.982 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (t2 - boyun)
            stop = t3 * 1.015
            cizgiler = [[(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
            return ("OBO FORMASYONU", boyun, hedef, stop, cizgiler)

    # 5. YÜKSELEN ÜÇGEN
    if abs(t2 - t3) / t2 < 0.012 and d1 < d2 < d3:
        boyun = max(t2, t3)
        if boyun > d1 and boyun * 0.985 <= son_fiyat <= boyun * 1.018:
            hedef = boyun + (boyun - d1)
            stop = d3 * 0.985
            cizgiler = [
                [(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
            ]
            return ("YÜKSELEN ÜÇGEN", boyun, hedef, stop, cizgiler)

    # 6. ALÇALAN ÜÇGEN
    if abs(d2 - d3) / d2 < 0.012 and t1 > t2 > t3:
        boyun = min(d2, d3)
        if boyun < t1 and boyun * 0.982 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (t1 - boyun)
            stop = t3 * 1.015
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]
            ]
            return ("ALÇALAN ÜÇGEN", boyun, hedef, stop, cizgiler)

    # 7. ALÇALAN TAKOZ
    if t1 > t2 > t3 and d1 > d2 > d3:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if tepe_egim < dip_egim and t1 > t3 and t3 * 0.99 <= son_fiyat <= t3 * 1.018:
            boyun = t3
            hedef = t1
            stop = d3 * 0.985
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
            ]
            return ("ALÇALAN TAKOZ", boyun, hedef, stop, cizgiler)

    # 8. YÜKSELEN TAKOZ
    if t1 < t2 < t3 and d1 < d2 < d3:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if dip_egim > tepe_egim and d1 < d3 and d3 * 0.982 <= son_fiyat <= d3 * 1.01:
            boyun = d3
            hedef = d1
            stop = t3 * 1.015
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
            ]
            return ("YÜKSELEN TAKOZ", boyun, hedef, stop, cizgiler)

    # 9. SİMETRİK ÜÇGEN
    if t1 > t2 > t3 and d1 < d2 < d3:
        boyun = t3 if son_fiyat >= (t3 + d3) / 2 else d3
        yukseklik = t1 - d1
        hedef = boyun + yukseklik if son_fiyat >= boyun else boyun - yukseklik
        stop = d3 * 0.985 if son_fiyat >= boyun else t3 * 1.015
        if boyun * 0.985 <= son_fiyat <= boyun * 1.018:
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
            ]
            return ("SİMETRİK ÜÇGEN", boyun, hedef, stop, cizgiler)

    # 10. FİNCAN KULP
    if abs(t1 - t2) / t1 < 0.02 and d2 < d1 and d2 < d3 and d3 > d2 + (t2 - d2) * 0.5:
        boyun = max(t1, t2)
        if boyun > d2 and boyun * 0.985 <= son_fiyat <= boyun * 1.018:
            hedef = boyun + (boyun - d2)
            stop = d3 * 0.985
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[dip_idx[-2]], d2), (df.index[tepe_idx[-2]], t2)],
                [(df.index[tepe_idx[-2]], t2), (df.index[dip_idx[-1]], d3), (df.index[-1], boyun)]
            ]
            return ("FİNCAN KULP", boyun, hedef, stop, cizgiler)

    # 11. BOĞA BAYRAĞI
    direk_bas = np.min(dusukler[-45:-20])
    direk_tepe = np.max(yuksekler[-25:-10])
    if (direk_tepe - direk_bas) / direk_bas > 0.12 and t2 > t3 and d2 > d3 and d3 > direk_bas + (direk_tepe - direk_bas) * 0.5:
        boyun = t3
        if boyun * 0.99 <= son_fiyat <= boyun * 1.018:
            hedef = boyun + (direk_tepe - direk_bas)
            stop = d3 * 0.985
            cizgiler = [
                [(df.index[-40], direk_bas), (df.index[tepe_idx[-2]], direk_tepe)],
                [(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]
            ]
            return ("BOĞA BAYRAĞI", boyun, hedef, stop, cizgiler)

    return None


def grafik_ciz(sembol, etiket, df, formasyon, boyun, hedef, stop, cizgiler):
    dosya = f"{sembol}_{etiket}.png"
    plot_df = df.tail(75)

    hlines = dict(
        hlines=[boyun, hedef, stop],
        colors=["#f39c12", "#2ecc71", "#e74c3c"],
        linestyle="--",
        linewidths=1.1
    )

    baslik = f"{sembol} ({etiket}) - {formasyon}"
    mpf.plot(
        plot_df,
        type="candle",
        style="charles",
        title=baslik,
        volume="Volume" in plot_df.columns,
        alines=dict(alines=cizgiler, colors="#2980b9", linewidths=1.5),
        hlines=hlines,
        savefig=dict(fname=dosya, dpi=120, bbox_inches="tight")
    )
    return dosya


def veri_cek(sembol, periyot):
    gecmis = PERIYOT_GECMIS.get(periyot, "3mo")
    try:
        if sembol in ["XU030", "XU100"]:
            df = bp.Index(sembol).history(period=gecmis, interval=periyot)
        else:
            df = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
        if df is not None and not df.empty:
            return df.tail(BAR_SAYISI).copy()
    except Exception as e:
        print(f"Veri çekme hatası ({sembol} - {periyot}):", e)
    return None


def tara():
    print(f"=== Tarama Başladı: {tr_simdi().strftime('%Y-%m-%d %H:%M:%S')} ===")
    if not TOKEN or not CHAT_ID:
        print("HATA: TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID ortam değişkeni boş!")
        return

    aktif_formasyonlar = json_yukle(TAKIP_DOSYASI, {})
    semboller, etiket_map = hisse_ve_endeksleri_getir()
    bulunan_sayisi = 0
    veri_alinan_sayisi = 0

    for sembol in semboller:
        for periyot in PERIYOTLAR:
            df = veri_cek(sembol, periyot)
            if df is None or len(df) < 50:
                continue
            veri_alinan_sayisi += 1

            sonuc = formasyon_bul(df)
            if not sonuc:
                continue

            formasyon, boyun, hedef, stop, cizgiler = sonuc
            son_fiyat = float(df["Close"].iloc[-1])

            risk = abs(son_fiyat - stop)
            odul = abs(hedef - son_fiyat)
            if risk <= 0:
                continue
            rr_orani = round(odul / risk, 2)
            if rr_orani < MIN_RR_ORANI:
                continue

            anahtar = f"{sembol}_{periyot}_{formasyon}"
            if anahtar in aktif_formasyonlar:
                continue

            etiket = PERIYOT_ETIKET.get(periyot, periyot)
            rsi = rsi_hesapla(df["Close"])
            hacim_orani = hacim_orani_hesapla(df)
            grup = etiket_map.get(sembol, "BIST")

            mesaj = (
                f"📊 *{sembol}* ({grup}) | *{etiket}*\n"
                f"📌 Formasyon: *{formasyon}*\n"
                f"💰 Fiyat: `{son_fiyat:.2f}`\n"
                f"🔑 Boyun/Kırılım: `{boyun:.2f}`\n"
                f"🎯 Hedef: `{hedef:.2f}`\n"
                f"🛑 Stop: `{stop:.2f}`\n"
                f"⚖️ R/R Oranı: `1:{rr_orani}`\n"
                f"📈 RSI(14): `{rsi}` | Hacim Oranı: `{hacim_orani}x`"
            )

            resim_yolu = None
            try:
                resim_yolu = grafik_ciz(sembol, etiket, df, formasyon, boyun, hedef, stop, cizgiler)
                mesaj_id = telegram_foto_gonder(resim_yolu, mesaj)
                if mesaj_id:
                    aktif_formasyonlar[anahtar] = {
                        "mesaj_id": mesaj_id,
                        "tarih": tr_simdi().isoformat(),
                        "hedef": float(hedef),
                        "stop": float(stop)
                    }
                    bulunan_sayisi += 1
            except Exception as e:
                print(f"Grafik/Gönderim hatası ({sembol} - {periyot}):", e)
            finally:
                if resim_yolu and os.path.exists(resim_yolu):
                    os.remove(resim_yolu)

            time.sleep(0.3)

    json_kaydet(TAKIP_DOSYASI, aktif_formasyonlar)
    print(f"=== Tarama Bitti | Başarılı veri çekimi: {veri_alinan_sayisi} | Gönderilen yeni formasyon: {bulunan_sayisi} ===")


if __name__ == "__main__":
    tara()
