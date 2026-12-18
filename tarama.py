import json
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import mplfinance as mpf
from scipy.signal import argrelextrema
import borsapy as bp

TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

TAKIP_DOSYASI = "aktif_formasyonlar.json"
OZET_DOSYASI = "gunluk_ozet.json"
BAR_SAYISI = 160
MIN_RR_ORANI = 1.5

PERIYOTLAR = ["60m", "240m", "1d"]
PERIYOT_GECMIS = {"60m": "3mo", "240m": "6mo", "1d": "1y"}
PERIYOT_ETIKET = {"60m": "1 SAAT", "240m": "4 SAAT", "1d": "GÜNLÜK"}

FALLBACK_SEMBOL_ETIKET = {
    "XU030": "BIST30", "XU100": "BIST100",
    "THYAO": "YILDIZ/XU30", "ASELS": "YILDIZ/XU30", "KCHOL": "YILDIZ/XU30",
    "AKBNK": "YILDIZ/XU30", "GARAN": "YILDIZ/XU30", "ISCTR": "YILDIZ/XU30",
    "EREGL": "YILDIZ/XU30", "TUPRS": "YILDIZ/XU30", "SISE": "YILDIZ/XU30",
    "BIMAS": "YILDIZ/XU30", "SAHOL": "YILDIZ/XU30", "YKBNK": "YILDIZ/XU30",
}


def tr_simdi():
    return datetime.now(timezone(timedelta(hours=3)))


def json_yukle(yol, varsayilan):
    if not os.path.exists(yol):
        return varsayilan
    try:
        with open(yol, "r", encoding="utf-8") as f:
            veri = json.load(f)
            return veri if isinstance(veri, type(varsayilan)) else varsayilan
    except Exception:
        return varsayilan


def json_kaydet(yol, veri):
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)


def ozet_yukle():
    bugun = tr_simdi().strftime("%Y-%m-%d")
    varsayilan = {"tarih": bugun, "basarili": [], "stop": [], "yeni": [], "rapor_gonderildi": False}
    ozet = json_yukle(OZET_DOSYASI, varsayilan)
    if ozet.get("tarih") != bugun:
        return varsayilan
    return ozet


def sembol_listesi_al():
    etiket_map = dict(FALLBACK_SEMBOL_ETIKET)
    try:
        if hasattr(bp, "index_components"):
            for endeks, ad in [("XU030", "BIST30"), ("XU100", "BIST100")]:
                try:
                    liste = bp.index_components(endeks)
                    for s in liste:
                        etiket_map.setdefault(str(s).upper(), ad)
                except Exception:
                    pass
    except Exception:
        pass
    return list(etiket_map.keys()), etiket_map


def periyot_gercek_mi(df, periyot):
    if periyot not in ("60m", "240m") or df is None or len(df) < 10:
        return True
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(df.index))
        fark_sn = idx.to_series().diff().dropna().dt.total_seconds().median()
        if pd.isna(fark_sn):
            return True
        if periyot == "60m" and fark_sn > 14400:
            return False
        if periyot == "240m" and fark_sn > 43200:
            return False
    except Exception:
        return True
    return True


def veri_cek(sembol, periyot):
    gecmis = PERIYOT_GECMIS.get(periyot, "3mo")
    try:
        if sembol in ("XU030", "XU100"):
            df = bp.Index(sembol).history(period=gecmis, interval=periyot)
        else:
            df = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
        if df is None or df.empty:
            return None

        raw_len = len(df)
        df = df.tail(BAR_SAYISI).copy()
        if not periyot_gercek_mi(df, periyot):
            print(f"[SKIP-FAKE-TF] {sembol} {periyot} (rows={raw_len}) günlük/uyumsuz veri döndürdü", flush=True)
            return None
        return df
    except Exception as e:
        print(f"[VERI-HATA] {sembol} {periyot}: {e}", flush=True)
        return None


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


def rsi_hesapla(close, periyot=14):
    delta = close.diff()
    kazanc = delta.clip(lower=0).rolling(periyot).mean()
    kayip = (-delta.clip(upper=0)).rolling(periyot).mean().replace(0, np.nan)
    rs = kazanc / kayip
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 1) if pd.notna(val) else 0.0


def hacim_orani_hesapla(df):
    if "Volume" not in df.columns or len(df) < 21:
        return 0.0
    ort = df["Volume"].iloc[-21:-1].mean()
    if not ort or ort <= 0:
        return 0.0
    return round(float(df["Volume"].iloc[-1] / ort), 2)


def telegram_mesaj_gonder(metin, reply_to_message_id=None):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    for deneme in range(3):
        payload = {"chat_id": CHAT_ID, "text": metin, "parse_mode": "Markdown"}
        if reply_to_message_id:
            payload["reply_to_message_id"] = reply_to_message_id
        r = requests.post(url, json=payload, timeout=20)
        if r.status_code == 429:
            time.sleep(2 * (deneme + 1))
            continue
        if r.ok:
            return r.json().get("result", {}).get("message_id")
        print(f"[TG-ERR] {r.status_code}: {r.text[:200]}", flush=True)
        break
    return None


def telegram_foto_gonder(dosya_yolu, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    for deneme in range(3):
        with open(dosya_yolu, "rb") as f:
            r = requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "Markdown"},
                files={"photo": f},
                timeout=30,
            )
        if r.status_code == 429:
            time.sleep(2 * (deneme + 1))
            continue
        if r.ok:
            return r.json().get("result", {}).get("message_id")
        print(f"[TG-PHOTO-ERR] {r.status_code}: {r.text[:200]}", flush=True)
        break
    return None


def grafik_ciz(sembol, etiket, df, formasyon, boyun, hedef, stop, cizgiler):
    dosya = f"{sembol}_{etiket}.png".replace(" ", "_")
    plot_df = df.tail(75)
    kwargs = dict(
        type="candle",
        style="charles",
        title=f"{sembol} ({etiket}) - {formasyon}",
        volume="Volume" in plot_df.columns,
        hlines=dict(
            hlines=[boyun, hedef, stop],
            colors=["#f39c12", "#2ecc71", "#e74c3c"],
            linestyle="--",
            linewidths=1.1,
        ),
        savefig=dict(fname=dosya, dpi=120, bbox_inches="tight"),
    )
    if cizgiler:
        raw_lines = (
            cizgiler
            if isinstance(cizgiler[0], (list, tuple)) and isinstance(cizgiler[0][0], (list, tuple))
            else [cizgiler]
        )
        tarih_lines = []
        df_len = len(df)
        for segment in raw_lines:
            if len(segment) != 2:
                continue
            (i1, v1), (i2, v2) = segment
            i1 = max(0, min(df_len - 1, int(i1)))
            i2 = max(0, min(df_len - 1, int(i2)))
            t1, t2 = df.index[i1], df.index[i2]
            # Çizgi pencere dışına taşarsa plot_df sınırına çek
            if t1 < plot_df.index[0]:
                t1 = plot_df.index[0]
            if t2 < plot_df.index[0]:
                t2 = plot_df.index[0]
            tarih_lines.append([(t1, float(v1)), (t2, float(v2))])
        if tarih_lines:
            kwargs["alines"] = dict(alines=tarih_lines, colors="#2980b9", linewidths=1.5)
    mpf.plot(plot_df, **kwargs)
    return dosya


def _formasyon_paketle(ad, fiyat, boyun, hedef, stop, idx_sol, idx_sag, val_sol, val_sag):
    yon = "YUKARI" if hedef > fiyat else "ASAGI"
    cizgiler = [(int(idx_sol), float(val_sol)), (int(idx_sag), float(val_sag))]
    return ad, float(boyun), float(hedef), float(stop), cizgiler, yon


def formasyon_bul(df):
    if df is None or len(df) < 55:
        return None

    kapanis = df["Close"].astype(float).to_numpy()
    yuksek = df["High"].astype(float).to_numpy()
    dusuk = df["Low"].astype(float).to_numpy()
    n = len(kapanis)
    fiyat = float(kapanis[-1])

    if fiyat <= 0:
        return None

    order = 5
    dip_idx = argrelextrema(dusuk, np.less_equal, order=order)[0]
    tepe_idx = argrelextrema(yuksek, np.greater_equal, order=order)[0]

    # 1. ÇİFT DİP (Onaylı & Erken Uyarı)
    if len(dip_idx) >= 2:
        i1, i2 = int(dip_idx[-2]), int(dip_idx[-1])
        d1, d2 = float(dusuk[i1]), float(dusuk[i2])
        if (i2 - i1) >= 8 and abs(d1 - d2) / max(d1, 1e-9) <= 0.03:
            ara_tepe = float(np.max(yuksek[i1:i2 + 1])) if i2 > i1 else fiyat * 1.02
            dip_ort = (d1 + d2) / 2.0
            yukseklik = max(ara_tepe - dip_ort, fiyat * 0.03)
            stop = dip_ort * 0.975
            if fiyat >= ara_tepe * 0.985:
                hedef = ara_tepe + yukseklik
                return _formasyon_paketle("ÇİFT DİP", fiyat, ara_tepe, hedef, stop, i1, i2, d1, d2)
            if fiyat > dip_ort * 1.01:
                hedef = ara_tepe + yukseklik * 0.85
                return _formasyon_paketle("ÇİFT DİP (Erken)", fiyat, ara_tepe, hedef, stop, i1, i2, d1, d2)

    # 2. TOBO (Ters Omuz Baş Omuz)
    if len(dip_idx) >= 3:
        i1, i2, i3 = int(dip_idx[-3]), int(dip_idx[-2]), int(dip_idx[-1])
        sol_o, bas, sag_o = float(dusuk[i1]), float(dusuk[i2]), float(dusuk[i3])
        if (i3 - i1) >= 14 and bas < sol_o * 0.96 and bas < sag_o * 0.96:
            if abs(sol_o - sag_o) / max(sol_o, 1e-9) <= 0.045:
                boyun = float(np.max(yuksek[i1:i3 + 1]))
                yukseklik = max(boyun - bas, fiyat * 0.04)
                stop = min(sag_o, bas) * 0.98
                ad = "TOBO" if fiyat >= boyun * 0.985 else "TOBO (Erken)"
                hedef = boyun + yukseklik
                return _formasyon_paketle(ad, fiyat, boyun, hedef, stop, i1, i3, sol_o, sag_o)

    # 3. YÜKSELEN / ALÇALAN ÜÇGEN
    if len(tepe_idx) >= 2 and len(dip_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
        tv1, tv2 = float(yuksek[t1]), float(yuksek[t2])
        dv1, dv2 = float(dusuk[d1]), float(dusuk[d2])

        if (t2 - t1) >= 8 and abs(tv1 - tv2) / max(tv1, 1e-9) <= 0.025 and dv2 > dv1 * 1.02:
            direnc = (tv1 + tv2) / 2.0
            yukseklik = max(direnc - dv1, fiyat * 0.03)
            stop = dv2 * 0.98
            ad = "YÜKSELEN ÜÇGEN" if fiyat >= direnc * 0.99 else "YÜKSELEN ÜÇGEN (Erken)"
            return _formasyon_paketle(ad, fiyat, direnc, direnc + yukseklik, stop, d1, d2, dv1, dv2)

        if (d2 - d1) >= 8 and abs(dv1 - dv2) / max(dv1, 1e-9) <= 0.025 and tv2 < tv1 * 0.98:
            destek = (dv1 + dv2) / 2.0
            yukseklik = max(tv1 - destek, fiyat * 0.03)
            stop = tv2 * 1.02
            ad = "ALÇALAN ÜÇGEN" if fiyat <= destek * 1.01 else "ALÇALAN ÜÇGEN (Erken)"
            return _formasyon_paketle(ad, fiyat, destek, destek - yukseklik, stop, t1, t2, tv1, tv2)

    # 4. ALÇALAN / YÜKSELEN TAKOZ (Kama)
    if len(tepe_idx) >= 2 and len(dip_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
        tv1, tv2 = float(yuksek[t1]), float(yuksek[t2])
        dv1, dv2 = float(dusuk[d1]), float(dusuk[d2])

        if tv2 < tv1 * 0.97 and dv2 < dv1 * 0.97 and (tv1 - dv1) > (tv2 - dv2) * 1.15:
            boyun = tv2
            yukseklik = max(tv1 - dv2, fiyat * 0.04)
            stop = dv2 * 0.975
            ad = "ALÇALAN TAKOZ" if fiyat >= boyun * 0.99 else "ALÇALAN TAKOZ (Erken)"
            return _formasyon_paketle(ad, fiyat, boyun, boyun + yukseklik, stop, t1, t2, tv1, tv2)

        if tv2 > tv1 * 1.03 and dv2 > dv1 * 1.03 and (tv2 - dv2) < (tv1 - dv1) * 0.88:
            boyun = dv2
            yukseklik = max(tv2 - dv1, fiyat * 0.04)
            stop = tv2 * 1.025
            ad = "YÜKSELEN TAKOZ" if fiyat <= boyun * 1.01 else "YÜKSELEN TAKOZ (Erken)"
            return _formasyon_paketle(ad, fiyat, boyun, boyun - yukseklik, stop, d1, d2, dv1, dv2)

    # 5. BOĞA BAYRAĞI
    if n >= 35:
        direk_dip = float(np.min(dusuk[-35:-12]))
        direk_tepe = float(np.max(yuksek[-35:-12]))
        bayrak_dip = float(np.min(dusuk[-12:]))
        bayrak_tepe = float(np.max(yuksek[-12:]))
        direk_artis = (direk_tepe - direk_dip) / max(direk_dip, 1e-9)
        geri_cekilme = (direk_tepe - bayrak_dip) / max(direk_tepe - direk_dip, 1e-9)
        if direk_artis >= 0.12 and 0.15 <= geri_cekilme <= 0.55 and fiyat >= bayrak_tepe * 0.985:
            hedef = bayrak_tepe + (direk_tepe - direk_dip)
            stop = bayrak_dip * 0.98
            return _formasyon_paketle("BOĞA BAYRAĞI", fiyat, bayrak_tepe, hedef, stop, n - 25, n - 1, direk_dip, fiyat)

    return None


def aktif_formasyonlari_kontrol_et(aktif, ozet):
    kapanacak = []
    for anahtar, kayit in list(aktif.items()):
        sembol = kayit["sembol"]
        periyot = kayit["periyot"]
        formasyon = kayit["formasyon"]
        yon = kayit.get("yon", "YUKARI")
        giris = float(kayit["giris"])
        hedef = float(kayit["hedef"])
        stop = float(kayit["stop"])
        mesaj_id = kayit.get("mesaj_id")
        etiket = PERIYOT_ETIKET.get(periyot, periyot)

        df = veri_cek(sembol, periyot)
        if df is None or df.empty:
            continue

        high_val = float(df["High"].iloc[-1])
        low_val = float(df["Low"].iloc[-1])

        if yon == "YUKARI":
            hedef_vuruldu = high_val >= hedef
            stop_vuruldu = low_val <= stop
            kar_yuzde = ((hedef - giris) / giris) * 100
            zarar_yuzde = ((stop - giris) / giris) * 100
        else:
            hedef_vuruldu = low_val <= hedef
            stop_vuruldu = high_val >= stop
            kar_yuzde = ((giris - hedef) / giris) * 100
            zarar_yuzde = ((giris - stop) / giris) * 100

        if hedef_vuruldu:
            telegram_mesaj_gonder(
                f"✅ *HEDEF GÖRÜLDÜ!*\n*{sembol}* ({etiket}) | {formasyon}\n"
                f"• Giriş: `{giris:.2f}` → Hedef: `{hedef:.2f}` (*+%{kar_yuzde:.2f}*)",
                reply_to_message_id=mesaj_id,
            )
            ozet["basarili"].append({
                "sembol": sembol, "etiket": etiket, "formasyon": formasyon,
                "giris": giris, "cikis": hedef, "yuzde": round(kar_yuzde, 2),
            })
            kapanacak.append(anahtar)
        elif stop_vuruldu:
            telegram_mesaj_gonder(
                f"🛑 *STOP OLDU!*\n*{sembol}* ({etiket}) | {formasyon}\n"
                f"• Giriş: `{giris:.2f}` → Stop: `{stop:.2f}` (*%{zarar_yuzde:.2f}*)",
                reply_to_message_id=mesaj_id,
            )
            ozet["stop"].append({
                "sembol": sembol, "etiket": etiket, "formasyon": formasyon,
                "giris": giris, "cikis": stop, "yuzde": round(zarar_yuzde, 2),
            })
            kapanacak.append(anahtar)
        time.sleep(0.2)

    for k in kapanacak:
        aktif.pop(k, None)


def gun_sonu_raporu_gonder(ozet, aktif_sayisi):
    simdi = tr_simdi()
    if (simdi.hour, simdi.minute) < (18, 15) or ozet.get("rapor_gonderildi"):
        return
    if not (ozet["basarili"] or ozet["stop"] or ozet["yeni"]):
        return

    satirlar = [f"📊 *GÜN SONU ÖZET* (`{simdi.strftime('%d.%m.%Y %H:%M')}`)\n"]
    if ozet["basarili"]:
        satirlar.append(f"✅ *Hedefe Ulaşanlar ({len(ozet['basarili'])})*")
        for x in ozet["basarili"]:
            satirlar.append(
                f"• *{x['sembol']}* ({x['etiket']}) {x['formasyon']}: "
                f"`{x['giris']:.2f}`→`{x['cikis']:.2f}` (*+%{x['yuzde']:.2f}*)"
            )
    if ozet["stop"]:
        satirlar.append(f"\n🛑 *Stop Olanlar ({len(ozet['stop'])})*")
        for x in ozet["stop"]:
            satirlar.append(
                f"• *{x['sembol']}* ({x['etiket']}) {x['formasyon']}: "
                f"`{x['giris']:.2f}`→`{x['cikis']:.2f}` (*%{x['yuzde']:.2f}*)"
            )
    if ozet["yeni"]:
        satirlar.append(f"\n🆕 *Yeni Sinyaller ({len(ozet['yeni'])})*")
        for x in ozet["yeni"]:
            satirlar.append(
                f"• *{x['sembol']}* ({x['etiket']}) {x['formasyon']} | "
                f"`{x['fiyat']:.2f}` | R/R `1:{x['rr']}`"
            )

    kap = len(ozet["basarili"]) + len(ozet["stop"])
    satirlar.append(f"\n📈 *Açık Takip:* *{aktif_sayisi}*")
    if kap > 0:
        oran = len(ozet["basarili"]) / kap * 100
        satirlar.append(f"• Başarı Oranı: *%{oran:.1f}* ({len(ozet['basarili'])}/{kap})")

    if telegram_mesaj_gonder("\n".join(satirlar)[:4090]):
        ozet["rapor_gonderildi"] = True


def tara():
    print(f"=== Tarama Başladı: {tr_simdi().strftime('%Y-%m-%d %H:%M:%S')} ===", flush=True)
    if not TOKEN or not CHAT_ID:
        print("HATA: TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID eksik.", flush=True)
        return

    aktif = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()
    aktif_formasyonlari_kontrol_et(aktif, ozet)

    semboller, etiket_map = sembol_listesi_al()
    veri_sayisi = 0
    yeni_sayisi = 0

    for sembol in semboller:
        for periyot in PERIYOTLAR:
            df = veri_cek(sembol, periyot)
            if df is None or len(df) < 50:
                continue
            veri_sayisi += 1

            sonuc = formasyon_bul(df)
            if not sonuc:
                continue

            formasyon, boyun, hedef, stop, cizgiler, yon = sonuc
            fiyat = float(df["Close"].iloc[-1])
            gecerli, hesap_yon, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
            if not gecerli:
                continue
            yon = hesap_yon or yon

            anahtar = f"{sembol}_{periyot}_{formasyon}"
            if anahtar in aktif:
                continue

            etiket = PERIYOT_ETIKET.get(periyot, periyot)
            rsi = rsi_hesapla(df["Close"])
            hacim = hacim_orani_hesapla(df)
            grup = etiket_map.get(sembol, "BIST")
            hacim_notu = " ⚠️ Düşük Hacim" if hacim < 0.3 else ""

            caption = (
                f"📊 *{sembol}* ({grup}) | *{etiket}*\n"
                f"📌 Formasyon: *{formasyon}*\n"
                f"💰 Fiyat: `{fiyat:.2f}`\n"
                f"🔑 Boyun/Kırılım: `{boyun:.2f}`\n"
                f"🎯 Hedef: `{hedef:.2f}`\n"
                f"🛑 Stop: `{stop:.2f}`\n"
                f"⚖️ R/R: `1:{rr}` | Yön: `{yon}`\n"
                f"📈 RSI(14): `{rsi}` | Hacim: `{hacim}x`{hacim_notu}"
            )

            dosya = None
            try:
                dosya = grafik_ciz(sembol, etiket, df, formasyon, boyun, hedef, stop, cizgiler)
                msg_id = telegram_foto_gonder(dosya, caption)
                if msg_id:
                    aktif[anahtar] = {
                        "sembol": sembol, "periyot": periyot, "formasyon": formasyon,
                        "yon": yon, "mesaj_id": msg_id, "tarih": tr_simdi().isoformat(),
                        "giris": fiyat, "hedef": float(hedef), "stop": float(stop),
                    }
                    ozet["yeni"].append({
                        "sembol": sembol, "etiket": etiket, "formasyon": formasyon,
                        "fiyat": fiyat, "rr": rr,
                    })
                    yeni_sayisi += 1
            finally:
                if dosya and os.path.exists(dosya):
                    os.remove(dosya)
            time.sleep(0.25)

    gun_sonu_raporu_gonder(ozet, len(aktif))
    json_kaydet(TAKIP_DOSYASI, aktif)
    json_kaydet(OZET_DOSYASI, ozet)
    print(f"=== Bitti | Veri: {veri_sayisi} | Yeni: {yeni_sayisi} | Aktif: {len(aktif)} ===", flush=True)


if __name__ == "__main__":
    tara()
