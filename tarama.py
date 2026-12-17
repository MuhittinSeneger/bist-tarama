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

### ==================== AYARLAR ====================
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
    "1wk": "2y"
}
PERIYOT_ETIKET = {
    "15m": "15 DK",
    "60m": "1 SAAT",
    "240m": "4 SAAT",
    "1d": "GÜNLÜK",
    "1wk": "HAFTALIK"
}

### ==================== YARDIMCI FONKSİYONLAR ====================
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

def json_kaydet(dosya, veri):
    try:
        with open(dosya, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"JSON kaydetme hatası ({dosya}):", e)

def ozet_yukle():
    bugun = tr_simdi().strftime("%Y-%m-%d")
    varsayilan = {
        "tarih": bugun,
        "rapor_gonderildi": False,
        "yeni": [],
        "basarili": [],
        "stop": []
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
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    try:
        with open(resim_yolu, "rb") as foto:
            yanit = requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": mesaj, "parse_mode": "Markdown"},
                files={"photo": foto},
                timeout=30
            )
            if yanit.status_code == 200:
                data = yanit.json()
                if data.get("ok"):
                    return data["result"]["message_id"]
            print("Telegram gönderim hatası:", yanit.text)
    except Exception as e:
        print("Telegram bağlantı hatası:", e)
    return None

def telegram_mesaj_gonder(mesaj, reply_to_message_id=None):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": mesaj,
        "parse_mode": "Markdown"
    }
    if reply_to_message_id:
        payload["reply_to_message_id"] = reply_to_message_id
    try:
        yanit = requests.post(url, data=payload, timeout=30)
        if yanit.status_code == 200:
            data = yanit.json()
            if data.get("ok"):
                return data["result"]["message_id"]
        print("Telegram mesaj hatası:", yanit.text)
    except Exception as e:
        print("Telegram bağlantı hatası:", e)
    return None

def hisse_ve_endeksleri_getir():
    semboller = ["XU100", "XU030"]
    etiket_map = {"XU100": "ENDEKS", "XU030": "ENDEKS"}
    bist50 = [
        "AEFES", "AKBNK", "ALARK", "ARCLK", "ASELS", "ASTOR", "BIMAS", "BRSAN",
        "DOAS", "EKGYO", "ENKAI", "EREGL", "FROTO", "GARAN", "GUBRF", "HEKTS",
        "ISCTR", "KCHOL", "KONTR", "KOZAL", "KRDMD", "MGROS", "ODAS", "OYAKC",
        "PETKM", "PGSUS", "SAHOL", "SASA", "SISE", "SMRTG", "SOKM", "TAVHL",
        "TCELL", "THYAO", "TKFEN", "TOASO", "TSKB", "TTKOM", "TUPRS", "ULKER",
        "VAKBN", "VESTL", "YKBNK"
    ]
    for s in bist50:
        if s not in semboller:
            semboller.append(s)
            etiket_map[s] = "BIST"
    return semboller, etiket_map

### ==================== FORMASYON TARAMA (ERKEN UYARI) ====================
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

    def hedef_stop_temiz(bas_idx, hedef, stop, yukari=True):
        if bas_idx >= n - 1:
            return True
        aralik_h = yuksekler[bas_idx:]
        aralik_l = dusukler[bas_idx:]
        if yukari:
            return np.max(aralik_h) < hedef and np.min(aralik_l) > stop
        else:
                    return np.min(aralik_l) > hedef and np.max(aralik_h) < stop

    # 1. ÇİFT DİP (ERKEN UYARI)
    if abs(d2 - d3) / d2 < 0.015 and dip_idx[-1] > dip_idx[-2] and dip_idx[-1] >= n - 10:
        aradaki_tepeler = [yuksekler[i] for i in tepe_idx if dip_idx[-2] < i < dip_idx[-1]]
        boyun = max(aradaki_tepeler) if aradaki_tepeler else t3
        dip_min = min(d2, d3)
        hedef = boyun + (boyun - dip_min)
        stop = dip_min * 0.985
        if boyun > dip_min and dip_min <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [[(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
                return ("ÇİFT DİP (Erken)", boyun, hedef, stop, cizgiler)

    # 2. ÇİFT TEPE (ERKEN UYARI)
    if abs(t2 - t3) / t2 < 0.015 and tepe_idx[-1] > tepe_idx[-2] and tepe_idx[-1] >= n - 10:
        aradaki_dipler = [dusukler[i] for i in dip_idx if tepe_idx[-2] < i < tepe_idx[-1]]
        boyun = min(aradaki_dipler) if aradaki_dipler else d3
        tepe_max = max(t2, t3)
        hedef = boyun - (tepe_max - boyun)
        stop = tepe_max * 1.015
        if boyun < tepe_max and boyun * 0.995 <= son_fiyat <= tepe_max:
            if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                cizgiler = [[(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
                return ("ÇİFT TEPE (Erken)", boyun, hedef, stop, cizgiler)

    # 3. TOBO (ERKEN UYARI)
    if d2 < d1 and d2 < d3 and abs(d1 - d3) / d1 < 0.025 and dip_idx[-1] >= n - 10:
        boyun = max(t2, t3)
        hedef = boyun + (boyun - d2)
        stop = d3 * 0.985
        if boyun > d2 and d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [[(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
                return ("TOBO (Sağ Omuz - Erken)", boyun, hedef, stop, cizgiler)

    # 4. OBO (ERKEN UYARI)
    if t2 > t1 and t2 > t3 and abs(t1 - t3) / t1 < 0.025 and tepe_idx[-1] >= n - 10:
        boyun = min(d2, d3)
        hedef = boyun - (t2 - boyun)
        stop = t3 * 1.015
        if boyun < t2 and boyun * 0.995 <= son_fiyat <= t3:
            if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                cizgiler = [[(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
                return ("OBO (Sağ Omuz - Erken)", boyun, hedef, stop, cizgiler)

    # 5. YÜKSELEN ÜÇGEN (ERKEN UYARI)
    if abs(t2 - t3) / t2 < 0.012 and d1 < d2 < d3 and dip_idx[-1] >= n - 10:
        boyun = max(t2, t3)
        hedef = boyun + (boyun - d1)
        stop = d3 * 0.985
        if boyun > d1 and d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [
                    [(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                ]
                return ("YÜKSELEN ÜÇGEN (Erken)", boyun, hedef, stop, cizgiler)

    # 6. ALÇALAN ÜÇGEN (ERKEN UYARI)
    if abs(d2 - d3) / d2 < 0.012 and t1 > t2 > t3 and tepe_idx[-1] >= n - 10:
        boyun = min(d2, d3)
        hedef = boyun - (t1 - boyun)
        stop = t3 * 1.015
        if boyun < t1 and boyun * 0.995 <= son_fiyat <= t3:
            if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                cizgiler = [
                    [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]
                ]
                return ("ALÇALAN ÜÇGEN (Erken)", boyun, hedef, stop, cizgiler)

    # 7. ALÇALAN TAKOZ (ERKEN UYARI)
    if t1 > t2 > t3 and d1 > d2 > d3 and dip_idx[-1] >= n - 10:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if tepe_egim < dip_egim and t1 > t3:
            boyun = t3
            hedef = t1
            stop = d3 * 0.985
            if d3 <= son_fiyat <= boyun * 1.005:
                if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                    cizgiler = [
                        [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                        [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                    ]
                    return ("ALÇALAN TAKOZ (Erken)", boyun, hedef, stop, cizgiler)

    # 8. YÜKSELEN TAKOZ (ERKEN UYARI)
    if t1 < t2 < t3 and d1 < d2 < d3 and tepe_idx[-1] >= n - 10:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if dip_egim > tepe_egim and d1 < d3:
            boyun = d3
            hedef = d1
            stop = t3 * 1.015
            if boyun * 0.995 <= son_fiyat <= t3:
                if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                    cizgiler = [
                        [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                        [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                    ]
                    return ("YÜKSELEN TAKOZ (Erken)", boyun, hedef, stop, cizgiler)

    # 9. SİMETRİK ÜÇGEN (ERKEN UYARI)
    if t1 > t2 > t3 and d1 < d2 < d3 and (tepe_idx[-1] >= n - 10 or dip_idx[-1] >= n - 10):
        yukari = son_fiyat >= (t3 + d3) / 2
        boyun = t3 if yukari else d3
        yukseklik = t1 - d1
        hedef = boyun + yukseklik if yukari else boyun - yukseklik
        stop = d3 * 0.985 if yukari else t3 * 1.015
        bas_idx = dip_idx[-1] if yukari else tepe_idx[-1]
        if (yukari and d3 <= son_fiyat <= boyun * 1.005) or (not yukari and boyun * 0.995 <= son_fiyat <= t3):
            if hedef_stop_temiz(bas_idx, hedef, stop, yukari=yukari):
                cizgiler = [
                    [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                ]
                return ("SİMETRİK ÜÇGEN (Erken)", boyun, hedef, stop, cizgiler)

    # 10. FİNCAN KULP (ERKEN UYARI)
    if abs(t1 - t2) / t1 < 0.02 and d2 < d1 and d2 < d3 and d3 > d2 + (t2 - d2) * 0.5 and dip_idx[-1] >= n - 10:
        boyun = max(t1, t2)
        hedef = boyun + (boyun - d2)
        stop = d3 * 0.985
        if boyun > d2 and d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [
                    [(df.index[tepe_idx[-3]], t1), (df.index[dip_idx[-2]], d2), (df.index[tepe_idx[-2]], t2)],
                    [(df.index[tepe_idx[-2]], t2), (df.index[dip_idx[-1]], d3), (df.index[-1], boyun)]
                ]
                return ("FİNCAN KULP (Erken)", boyun, hedef, stop, cizgiler)

    # 11. BOĞA BAYRAĞI (ERKEN UYARI)
    direk_bas = np.min(dusukler[-45:-20])
    direk_tepe = np.max(yuksekler[-25:-10])
    if (direk_tepe - direk_bas) / direk_bas > 0.12 and t2 > t3 and d2 > d3 and d3 > direk_bas + (direk_tepe - direk_bas) * 0.5 and dip_idx[-1] >= n - 10:
        boyun = t3
        hedef = boyun + (direk_tepe - direk_bas)
        stop = d3 * 0.985
        if d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [
                    [(df.index[-40], direk_bas), (df.index[tepe_idx[-2]], direk_tepe)],
                    [(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]
                ]
                return ("BOĞA BAYRAĞI (Erken)", boyun, hedef, stop, cizgiler)

    return None

### ==================== GRAFİK & VERİ ====================
def grafik_ciz(sembol, etiket, df, formasyon, boyun, hedef, stop, cizgiler):
    dosya = f"{sembol}_{etiket}.png".replace(" ", "_")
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

### ==================== HEDEF / STOP TAKİBİ ====================
def aktif_formasyonlari_kontrol_et(aktif_formasyonlar, ozet):
    kapanacak_anahtarlar = []

    for anahtar, kayit in list(aktif_formasyonlar.items()):
        parcalar = anahtar.split("_", 2)
        if len(parcalar) != 3:
            continue
        sembol, periyot, formasyon = parcalar
        hedef = float(kayit["hedef"])
        stop = float(kayit["stop"])
        giris = float(kayit.get("giris", 0))
        mesaj_id = kayit.get("mesaj_id")
        etiket = PERIYOT_ETIKET.get(periyot, periyot)

        df = veri_cek(sembol, periyot)
        if df is None or df.empty:
            continue

        son_high = float(df["High"].iloc[-1])
        son_low = float(df["Low"].iloc[-1])
        yukari = hedef > stop

        hedef_vuruldu = (son_high >= hedef) if yukari else (son_low <= hedef)
        stop_vuruldu = (son_low <= stop) if yukari else (son_high >= stop)

        if hedef_vuruldu:
            if giris > 0:
                kar_yuzde = ((hedef - giris) / giris * 100) if yukari else ((giris - hedef) / giris * 100)
            else:
                kar_yuzde = 0.0
            mesaj = (
                f"✅ *HEDEF GÖRÜLDÜ!*\n"
                f"*{sembol}* ({etiket}) | {formasyon}\n"
                f"• Giriş: `{giris:.2f}`\n"
                f"• Çıkış (Hedef): `{hedef:.2f}`\n"
                f"• Net Kâr: *+%{kar_yuzde:.2f}*"
            )
            telegram_mesaj_gonder(mesaj, reply_to_message_id=mesaj_id)
            ozet["basarili"].append({
                "sembol": sembol, "etiket": etiket, "formasyon": formasyon,
                "giris": giris, "cikis": hedef, "yuzde": round(kar_yuzde, 2)
            })
            kapanacak_anahtarlar.append(anahtar)

        elif stop_vuruldu:
            if giris > 0:
                zarar_yuzde = ((stop - giris) / giris * 100) if yukari else ((giris - stop) / giris * 100)
            else:
                zarar_yuzde = 0.0
            mesaj = (
                f"🛑 *STOP OLDU!*\n"
                f"*{sembol}* ({etiket}) | {formasyon}\n"
                f"• Giriş: `{giris:.2f}`\n"
                f"• Çıkış (Stop): `{stop:.2f}`\n"
                f"• Net Sonuç: *%{zarar_yuzde:.2f}*"
            )
            telegram_mesaj_gonder(mesaj, reply_to_message_id=mesaj_id)
            ozet["stop"].append({
                "sembol": sembol, "etiket": etiket, "formasyon": formasyon,
                "giris": giris, "cikis": stop, "yuzde": round(zarar_yuzde, 2)
            })
            kapanacak_anahtarlar.append(anahtar)

        time.sleep(0.2)

    for anahtar in kapanacak_anahtarlar:
        aktif_formasyonlar.pop(anahtar, None)

### ==================== GÜN SONU ÖZET RAPORU ====================
def gun_sonu_raporu_gonder(ozet, aktif_sayisi):
    simdi = tr_simdi()
    if not (simdi.hour > 18 or (simdi.hour == 18 and simdi.minute >= 15)):
        return
    if ozet.get("rapor_gonderildi"):
        return

    basarili = ozet.get("basarili", [])
    stop = ozet.get("stop", [])
    yeni = ozet.get("yeni", [])

    if not basarili and not stop and not yeni:
        return

    satirlar = [
        f"📊 *GÜN SONU FORMASYON & PERFORMANS RAPORU*",
        f"📅 Tarih: `{simdi.strftime('%d.%m.%Y')}` | Saat: `{simdi.strftime('%H:%M')}`\n"
    ]

    if basarili:
        satirlar.append(f"✅ *Hedefe Ulaşanlar ({len(basarili)})*")
        for b in basarili:
            satirlar.append(
                f"• *{b['sembol']}* ({b['etiket']}) - {b['formasyon']}\n"
                f"  Giriş: `{b['giris']:.2f}` → Hedef: `{b['cikis']:.2f}` (*+%{b['yuzde']:.2f}*)"
            )
        satirlar.append("")

    if stop:
        satirlar.append(f"🛑 *Stop Olanlar ({len(stop)})*")
        for s in stop:
            satirlar.append(
                f"• *{s['sembol']}* ({s['etiket']}) - {s['formasyon']}\n"
                f"  Giriş: `{s['giris']:.2f}` → Stop: `{s['cikis']:.2f}` (*%{s['yuzde']:.2f}*)"
            )
        satirlar.append("")

    if yeni:
        satirlar.append(f"🆕 *Bugün Tespit Edilen Yeni Formasyonlar ({len(yeni)})*")
        for y in yeni:
            satirlar.append(
                f"• *{y['sembol']}* ({y['etiket']}) - {y['formasyon']} | Fiyat: `{y['fiyat']:.2f}` | R/R: `1:{y['rr']}`"
            )
        satirlar.append("")

    toplam_kapanan = len(basarili) + len(stop)
    satirlar.append(f"📈 *Genel İstatistik & Aktif Takip*")
    satirlar.append(f"• Toplam Aktif Formasyon: *{aktif_sayisi}*")
    if toplam_kapanan > 0:
        oran = (len(basarili) / toplam_kapanan) * 100
        ort = sum([x["yuzde"] for x in basarili] + [x["yuzde"] for x in stop]) / toplam_kapanan
        isaret = "+" if ort >= 0 else ""
        satirlar.append(f"• Bugünkü Başarı Oranı: *%{oran:.1f}* ({len(basarili)} Başarılı / {len(stop)} Stop)")
        satirlar.append(f"• Günlük Net Ortalama: *{isaret}%{ort:.2f}*")

    if telegram_mesaj_gonder("\n".join(satirlar)):
        ozet["rapor_gonderildi"] = True

### ==================== ANA TARAMA ====================
def tara():
    print(f"=== Tarama Başladı: {tr_simdi().strftime('%Y-%m-%d %H:%M:%S')} ===")
    if not TOKEN or not CHAT_ID:
        print("HATA: TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID ortam değişkeni boş!")
        return

    aktif_formasyonlar = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()

    # 1. Açık formasyonların hedef / stop durumunu kontrol et
    aktif_formasyonlari_kontrol_et(aktif_formasyonlar, ozet)

    semboller, etiket_map = hisse_ve_endeksleri_getir()
    bulunan_sayisi = 0
    veri_alinan_sayisi = 0

    # 2. Yeni formasyonları tara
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
                        "giris": son_fiyat,
                        "hedef": float(hedef),
                        "stop": float(stop)
                    }
                    ozet["yeni"].append({
                        "sembol": sembol,
                        "etiket": etiket,
                        "formasyon": formasyon,
                        "fiyat": son_fiyat,
                        "rr": rr_orani
                    })
                    bulunan_sayisi += 1
            except Exception as e:
                print(f"Grafik/Gönderim hatası ({sembol} - {periyot}):", e)
            finally:
                if resim_yolu and os.path.exists(resim_yolu):
                    os.remove(resim_yolu)

            time.sleep(0.3)

    # 3. Gün sonu saati (18:15+) geldiyse özet raporunu gönder
    gun_sonu_raporu_gonder(ozet, len(aktif_formasyonlar))

    # 4. Dosyaları döngü dışında tek seferde kaydet
    json_kaydet(TAKIP_DOSYASI, aktif_formasyonlar)
    json_kaydet(OZET_DOSYASI, ozet)
    print(f"=== Tarama Bitti | Veri: {veri_alinan_sayisi} | Yeni: {bulunan_sayisi} | Aktif: {len(aktif_formasyonlar)} ===")

if __name__ == "__main__":
    tara()
