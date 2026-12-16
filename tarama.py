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
        except Exception:
            return varsayilan
    return varsayilan


def json_kaydet(dosya, veri):
    with open(dosya, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)


def telegram_foto_gonder(resim_yolu, mesaj):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    with open(resim_yolu, "rb") as img:
        resp = requests.post(
            url,
            data={"chat_id": CHAT_ID, "caption": mesaj, "parse_mode": "Markdown"},
            files={"photo": img}
        )
    try:
        veri = resp.json()
        if veri.get("ok"):
            return veri["result"]["message_id"]
    except Exception:
        pass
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
    requests.post(url, data=payload)


def endeks_listesi_cek(kod):
    try:
        comps = bp.Index(kod).components
        if isinstance(comps, pd.DataFrame) and "symbol" in comps.columns:
            return set(comps["symbol"].tolist())
        return {c["symbol"] if isinstance(c, dict) else c for c in comps}
    except Exception:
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
        if boyun * 0.985 <= son_fiyat <= boyun * 1.018:
            hedef = boyun + (boyun - dip_min)
            stop = dip_min * 0.985
            cizgiler = [[(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
            return ("ÇİFT DİP", boyun, hedef, stop, cizgiler)

    # 2. ÇİFT TEPE
    if abs(t2 - t3) / t2 < 0.015 and tepe_idx[-1] > tepe_idx[-2]:
        aradaki_dipler = [dusukler[i] for i in dip_idx if tepe_idx[-2] < i < tepe_idx[-1]]
        boyun = min(aradaki_dipler) if aradaki_dipler else d3
        tepe_max = max(t2, t3)
        if boyun * 0.982 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (tepe_max - boyun)
            stop = tepe_max * 1.015
            cizgiler = [[(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
            return ("ÇİFT TEPE", boyun, hedef, stop, cizgiler)

    # 3. TOBO
    if d2 < d1 and d2 < d3 and abs(d1 - d3) / d1 < 0.025:
        boyun = max(t2, t3)
        if boyun * 0.985 <= son_fiyat <= boyun * 1.018:
            hedef = boyun + (boyun - d2)
            stop = d3 * 0.985
            cizgiler = [[(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
            return ("TOBO FORMASYONU", boyun, hedef, stop, cizgiler)

    # 4. OBO
    if t2 > t1 and t2 > t3 and abs(t1 - t3) / t1 < 0.025:
        boyun = min(d2, d3)
        if boyun * 0.982 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (t2 - boyun)
            stop = t3 * 1.015
            cizgiler = [[(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
            return ("OBO FORMASYONU", boyun, hedef, stop, cizgiler)

    # 5. YÜKSELEN ÜÇGEN
    if abs(t2 - t3) / t2 < 0.012 and d1 < d2 < d3:
        boyun = max(t2, t3)
        if boyun * 0.985 <= son_fiyat <= boyun * 1.018:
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
        if boyun * 0.982 <= son_fiyat <= boyun * 1.015:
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
        if tepe_egim < dip_egim and t3 * 0.99 <= son_fiyat <= t3 * 1.018:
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
        if dip_egim > tepe_egim and d3 * 0.982 <= son_fiyat <= d3 * 1.01:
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
        if boyun * 0.985 <= son_fiyat <= boyun * 1.018:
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
    stil = mpf.make_mpf_style(base_mpf_style="charles", rc={"font.size": 8})

    yatay_cizgiler = dict(
        hlines=[boyun, hedef, stop],
        colors=["#FF9800", "#00C853", "#FF1744"],
        linestyle=["--", "-.", ":"],
        linewidths=[1.4, 1.4, 1.2]
    )

    mpf.plot(
        plot_df,
        type="candle",
        volume=True,
        style=stil,
        title=f"\n{sembol} | {etiket} | {formasyon}\nBoyun: {boyun:.2f} | Hedef: {hedef:.2f} | Stop: {stop:.2f}",
        alines=dict(alines=cizgiler, colors=["#2962FF"] * len(cizgiler), linewidths=1.6),
        hlines=yatay_cizgiler,
        savefig=dict(fname=dosya, dpi=150, bbox_inches="tight")
    )
    return dosya


def hedefleri_kontrol_et(aktif_liste, son_fiyatlar, istatistik):
    kalanlar = []
    for kayit in aktif_liste:
        sembol = kayit["sembol"]
        if sembol not in son_fiyatlar:
            kalanlar.append(kayit)
            continue

        guncel_high = son_fiyatlar[sembol]["high"]
        guncel_low = son_fiyatlar[sembol]["low"]
        guncel_close = son_fiyatlar[sembol]["close"]
        hedef = kayit["hedef"]
        stop = kayit["stop"]
        yon = kayit["yon"]
        etiket = kayit["etiket"]
        formasyon = kayit["formasyon"]
        mesaj_id = kayit.get("message_id")

        if yon == "YUKARI":
            if guncel_high >= hedef:
                telegram_mesaj_gonder(
                    f"🎯 *HEDEF GERÇEKLEŞTİ!* ✅\n"
                    f"📊 *{sembol} ({etiket}) | {formasyon}*\n"
                    f"🟢 *Hedef:* {hedef:.2f} TL\n"
                    f"💰 *Güncel Fiyat:* {guncel_close:.2f} TL",
                    mesaj_id=mesaj_id
                )
                istatistik["hedef"] += 1
                continue
            elif guncel_low <= stop:
                telegram_mesaj_gonder(
                    f"🛑 *STOP OLDU* ❌\n"
                    f"📊 *{sembol} ({etiket}) | {formasyon}*\n"
                    f"🔴 *Stop:* {stop:.2f} TL\n"
                    f"💰 *Güncel Fiyat:* {guncel_close:.2f} TL",
                    mesaj_id=mesaj_id
                )
                istatistik["stop"] += 1
                continue
        else:
            if guncel_low <= hedef:
                telegram_mesaj_gonder(
                    f"🎯 *DÜŞÜŞ HEDEFİ GERÇEKLEŞTİ!* ✅\n"
                    f"📊 *{sembol} ({etiket}) | {formasyon}*\n"
                    f"🟢 *Hedef:* {hedef:.2f} TL\n"
                    f"💰 *Güncel Fiyat:* {guncel_close:.2f} TL",
                    mesaj_id=mesaj_id
                )
                istatistik["hedef"] += 1
                continue
            elif guncel_high >= stop:
                telegram_mesaj_gonder(
                    f"🛑 *STOP OLDU* ❌\n"
                    f"📊 *{sembol} ({etiket}) | {formasyon}*\n"
                    f"🔴 *Stop:* {stop:.2f} TL\n"
                    f"💰 *Güncel Fiyat:* {guncel_close:.2f} TL",
                    mesaj_id=mesaj_id
                )
                istatistik["stop"] += 1
                continue

        kalanlar.append(kayit)
    return kalanlar


def gun_sonu_ozeti_gonder(aktif_liste, istatistik):
    simdi = tr_simdi()
    bugun = simdi.strftime("%Y-%m-%d")
    if simdi.hour >= 18 and istatistik.get("son_ozet_tarihi") != bugun:
        hedef_sayisi = istatistik.get("hedef", 0)
        stop_sayisi = istatistik.get("stop", 0)
        toplam_kapanan = hedef_sayisi + stop_sayisi
        basari = (hedef_sayisi / toplam_kapanan * 100) if toplam_kapanan > 0 else 0.0

        ozet = (
            f"📋 *GÜN SONU FORMASYON PERFORMANSI ({simdi.strftime('%d.%m.%Y')})*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 *Hedefe Ulaşan:* {hedef_sayisi}\n"
            f"🛑 *Stop Olan:* {stop_sayisi}\n"
            f"⏳ *Takibi Süren Açık İşlem:* {len(aktif_liste)}\n"
            f"📈 *Başarı Oranı:* %{basari:.1f}"
        )
        telegram_mesaj_gonder(ozet)
        istatistik["son_ozet_tarihi"] = bugun


def main():
    hisseler, endeks_etiketleri = hisse_ve_endeksleri_getir()
    print(f"Taranan hisse sayısı: {len(hisseler)}")

    aktif_liste = json_yukle(TAKIP_DOSYASI, [])
    istatistik = json_yukle(ISTATISTIK_DOSYASI, {"hedef": 0, "stop": 0, "son_ozet_tarihi": ""})
    mevcut_anahtarlar = {f"{k['sembol']}_{k['etiket']}_{k['formasyon']}" for k in aktif_liste}
    son_fiyatlar = {}

    for periyot in PERIYOTLAR:
        etiket = PERIYOT_ETIKET[periyot]
        gecmis = PERIYOT_GECMIS[periyot]
        print(f"--- {etiket} ({periyot}) taraması başlıyor ---")

        for sembol in hisseler:
            try:
                df = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
                if df is None or len(df) < 60:
                    continue

                if periyot == "15m" or sembol not in son_fiyatlar:
                    son_fiyatlar[sembol] = {
                        "high": float(df["High"].iloc[-1]),
                        "low": float(df["Low"].iloc[-1]),
                        "close": float(df["Close"].iloc[-1])
                    }

                df = df.tail(BAR_SAYISI)
                sonuc = formasyon_bul(df)
                if sonuc:
                    formasyon, boyun, hedef, stop, cizgiler = sonuc
                    anahtar = f"{sembol}_{etiket}_{formasyon}"
                    if anahtar in mevcut_anahtarlar:
                        continue

                    son_fiyat = float(df["Close"].iloc[-1])
                    odul = abs(hedef - son_fiyat)
                    risk = abs(son_fiyat - stop)
                    if risk <= 0:
                        continue
                    rr_orani = odul / risk
                    if rr_orani < MIN_RR_ORANI:
                        continue

                    getiri_potansiyeli = ((hedef - son_fiyat) / son_fiyat) * 100
                    yon = "YUKARI" if hedef > boyun else "ASAGI"
                    durum = (
                        "Kırılım Onaylı ✅"
                        if (yon == "YUKARI" and son_fiyat > boyun) or (yon == "ASAGI" and son_fiyat < boyun)
                        else "Boyun Teması / Eşiğinde ⏳"
                    )

                    rsi_degeri = rsi_hesapla(df["Close"])
                    hacim_orani = hacim_orani_hesapla(df)
                    hacim_metni = f"🔥 {hacim_orani:.1f}x (Yüksek)" if hacim_orani >= 1.2 else f"{hacim_orani:.1f}x (Normal)"
                    endeks_etiket = endeks_etiketleri.get(sembol, "BIST")

                    resim = grafik_ciz(sembol, etiket, df, formasyon, boyun, hedef, stop, cizgiler)
                    mesaj = (
                        f"📊 *{sembol} ({etiket}) [{endeks_etiket}] | {formasyon}*\n"
                        f"📌 *Durum:* {durum}\n"
                        f"💰 *Son Fiyat:* {son_fiyat:.2f} TL\n"
                        f"🟠 *Boyun Çizgisi:* {boyun:.2f} TL\n"
                        f"🟢 *Formasyon Hedefi:* {hedef:.2f} TL (%{getiri_potansiyeli:+.1f})\n"
                        f"🔴 *Stop Seviyesi:* {stop:.2f} TL\n"
                        f"⚖️ *R:R Oranı:* 1 / {rr_orani:.1f} | *RSI:* {rsi_degeri}\n"
                        f"📶 *Hacim (20 Ort.):* {hacim_metni}"
                    )
                    mesaj_id = telegram_foto_gonder(resim, mesaj)
                    if os.path.exists(resim):
                        os.remove(resim)

                    aktif_liste.append({
                        "sembol": sembol,
                        "etiket": etiket,
                        "formasyon": formasyon,
                        "yon": yon,
                        "boyun": round(float(boyun), 2),
                        "hedef": round(float(hedef), 2),
                        "stop": round(float(stop), 2),
                        "message_id": mesaj_id
                    })
                    mevcut_anahtarlar.add(anahtar)

                time.sleep(0.25)
            except Exception:
                continue

    aktif_liste = hedefleri_kontrol_et(aktif_liste, son_fiyatlar, istatistik)
    gun_sonu_ozeti_gonder(aktif_liste, istatistik)

    json_kaydet(TAKIP_DOSYASI, aktif_liste)
    json_kaydet(ISTATISTIK_DOSYASI, istatistik)


if __name__ == "__main__":
    main()
