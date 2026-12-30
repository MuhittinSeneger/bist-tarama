import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import borsapy as bp
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# ==================== AYARLAR ====================
TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN") or "").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
TOPIC_TEMEL_ID = 190  # BIST Temel Analiz & Bilanço Sekmesi ID'si

TEMEL_JSON_DOSYASI = "temel_onayli_hisseler.json"
HAFIZA_DOSYASI = "bilanco_tespit_hafiza.json"
GRUP_DOSYASI = "grup_haritasi.json"
EXCEL_DOSYASI = "BIST_Temel_Bilanco_Analizi.xlsx"
GORSEL_1 = "temel_aciklanan_liderler.png"
GORSEL_2 = "temel_beklenti_radari.png"

HAFIZA_LOCK = threading.Lock()

HARIC_FON_VE_KODLAR = {
    "GLDTR", "GMSTR", "ZGOLD", "USDTR", "DJIST", "XBANK", "XUSIN",
    "XU030", "XU050", "XU100", "XUTUM", "XUMAL", "XUHIZ", "XHOLD",
    "XULAS", "XUTEK", "XGMYO", "XELKT", "XGIDA"
}

VARSAYILAN_GRUP_HARITASI = {
    "Koç Grubu": {"ana": ["KCHOL"], "istirak": ["TUPRS", "FROTO", "TOASO", "ARCLK", "AYGAZ", "TTRAK", "OTKAR", "YKBNK", "MAALT"]},
    "Sabancı Grubu": {"ana": ["SAHOL"], "istirak": ["AKBNK", "ENJSA", "CIMSA", "AKCNS", "KORDS", "BRISA", "AGESA", "AKGRT"]},
    "Anadolu Grubu": {"ana": ["AGHOL"], "istirak": ["AEFES", "CCOLA", "MGROS", "ASUZU", "ADEL"]},
    "İş Bankası Grubu": {"ana": ["ISCTR"], "istirak": ["SISE", "TSKB", "ISMEN", "ISGYO", "ANSGR", "ANHYT", "ISFIN", "ISYAT", "ISGSY"]},
    "OYAK Grubu": {"ana": ["OYAKC"], "istirak": ["EREGL", "ISDMR", "HEKTS"]},
    "Doğan Grubu": {"ana": ["DOHOL"], "istirak": ["KAREL", "CELHA", "DITAS", "GWIND"]},
    "Alarko Grubu": {"ana": ["ALARK"], "istirak": ["ALCAR", "ALGYO"]},
    "Eczacıbaşı Grubu": {"ana": ["ECZYT"], "istirak": ["ECILC", "INTEM"]},
    "Zorlu Grubu": {"ana": ["ZOREN"], "istirak": ["VESTL", "VESBE"]},
    "Yıldız Holding": {"ana": ["ULKER"], "istirak": ["SOKM", "BIZIM", "KERVT", "GOZDE"]},
    "Ahlatcı Grubu": {"ana": ["AHGAZ"], "istirak": ["ENERY"]},
    "Reysaş Grubu": {"ana": ["RYSAS"], "istirak": ["RYGYO"]},
    "Güler Yatırım Grubu": {"ana": ["GLRYH"], "istirak": ["RTALB", "A1CAP"]},
    "Hedef Holding Grubu": {"ana": ["HEDEF"], "istirak": ["INFO", "IDEAS", "SEYKM"]},
    "İhlas Grubu": {"ana": ["IHLAS"], "istirak": ["IHEVA", "IHGZT", "IHYAY", "IHLGM"]},
}

def tr_simdi():
    return datetime.now(timezone(timedelta(hours=3)))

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

def grup_haritasi_al():
    if not os.path.exists(GRUP_DOSYASI):
        json_kaydet(GRUP_DOSYASI, VARSAYILAN_GRUP_HARITASI)
        return VARSAYILAN_GRUP_HARITASI
    yuklenen = json_yukle(GRUP_DOSYASI, VARSAYILAN_GRUP_HARITASI)
    return yuklenen if yuklenen else VARSAYILAN_GRUP_HARITASI

def sonraki_ceyrek_etiketi(son_donem_str):
    try:
        yil = int(str(son_donem_str)[:4])
        ay = int(str(son_donem_str)[5:7])
        if ay == 3:
            return f"{yil} 2Ç"
        elif ay == 6:
            return f"{yil} 3Ç"
        elif ay == 9:
            return f"{yil} 4Ç"
        elif ay == 12:
            return f"{yil + 1} 1Ç"
    except Exception:
        pass
    return "GELECEK ÇEYREK"

def tum_bist_hisseleri_al():
    for idx_kod in ("XUTUM", "XU100"):
        try:
            idx = bp.Index(idx_kod)
            if hasattr(idx, "components") and idx.components:
                liste = [
                    str(s).strip().upper()
                    for s in idx.components
                    if str(s).strip().upper() not in HARIC_FON_VE_KODLAR
                    and not str(s).strip().upper().endswith("R")
                ]
                if len(liste) >= 50:
                    return sorted(list(set(liste)))
        except Exception:
            continue

    try:
        if hasattr(bp, "companies"):
            df_c = bp.companies()
            if df_c is not None and not df_c.empty:
                kol = next((c for c in df_c.columns if str(c).lower() in ("ticker", "symbol", "kod", "sembol")), df_c.columns[0])
                liste = [str(x).strip().upper() for x in df_c[kol].dropna().tolist()]
                liste = [
                    s for s in liste
                    if s.isalnum()
                    and 4 <= len(s) <= 5
                    and s not in HARIC_FON_VE_KODLAR
                    and not s.endswith("F")
                ]
                if len(liste) >= 50:
                    return sorted(list(set(liste)))
    except Exception:
        pass
    return []

def xu100_20g_getiri_al():
    try:
        idx = bp.Index("XU100")
        hist = idx.history(period="3mo", interval="1d")
        if hist is not None and not hist.empty and len(hist) >= 20:
            c_col = next((c for c in hist.columns if str(c).lower() in ("close", "kapanis", "kapanış")), None)
            if c_col:
                closes = pd.to_numeric(hist[c_col], errors="coerce").dropna()
                if len(closes) >= 20 and float(closes.iloc[-20]) > 0:
                    return ((float(closes.iloc[-1]) - float(closes.iloc[-20])) / float(closes.iloc[-20])) * 100.0
    except Exception:
        pass
    return 0.0

def _tablo_al(ticker, attr_list):
    for attr in attr_list:
        try:
            obj = getattr(ticker, attr, None)
            if callable(obj):
                obj = obj()
            if isinstance(obj, pd.DataFrame) and not obj.empty:
                return obj
        except Exception:
            continue
    return None

def _kalem_serisi(df, anahtar_kelimeler):
    if df is None or df.empty:
        return []
    for idx_name in df.index:
        ad = (
            str(idx_name)
            .lower()
            .replace("ı", "i")
            .replace("ö", "o")
            .replace("ü", "u")
            .replace("ş", "s")
            .replace("ğ", "g")
            .replace("ç", "c")
        )
        if any(k in ad for k in anahtar_kelimeler):
            seri = pd.to_numeric(df.loc[idx_name], errors="coerce").dropna()
            if len(seri) > 0:
                return [float(x) for x in seri.tolist()]
    return []

def _haber_ve_bilanco_tara(tk, sembol, son_donem, hafiza_sozluk):
    bugun = tr_simdi().date()
    bulunan_tarih = None
    kap_yeni_is = False
    pay_devri_var = False

    try:
        haberler = getattr(tk, "news", None)
        if callable(haberler):
            haberler = haberler()

        kayitlar = []
        if isinstance(haberler, pd.DataFrame) and not haberler.empty:
            for _, row in haberler.iterrows():
                kayitlar.append((
                    str(row.get("title") or row.get("baslik") or row.get("subject") or "").lower(),
                    str(row.get("date") or row.get("tarih") or row.get("published") or "")[:10]
                ))
        elif isinstance(haberler, list):
            for h in haberler:
                kayitlar.append((
                    str(h.get("title") or h.get("baslik") or "").lower(),
                    str(h.get("date") or h.get("tarih") or "")[:10]
                ))

        for baslik, raw_t in kayitlar:
            gun_fark = 999
            if len(raw_t) == 10:
                try:
                    h_tarih = datetime.strptime(raw_t, "%Y-%m-%d").date()
                    gun_fark = (bugun - h_tarih).days
                except Exception:
                    gun_fark = 0

            if not bulunan_tarih and any(k in baslik for k in ("finansal rapor", "finansal tablo", "bilanço", "bilanco")):
                if len(raw_t) == 10:
                    try:
                        bulunan_tarih = datetime.strptime(raw_t, "%Y-%m-%d").date()
                    except Exception:
                        pass

            if gun_fark <= 45 and any(k in baslik for k in ("yeni iş", "yeni is", "sözleşme", "sozlesme", "ihale", "kapasite art", "yatırım teşvik", "yatirim tesvik", "sipariş", "siparis")):
                kap_yeni_is = True

            if gun_fark <= 60 and any(k in baslik for k in ("pay devri", "hisse devri", "bağlı ortaklık satışı", "bagli ortaklik satisi", "ortaklık yapısı değişikliği")):
                pay_devri_var = True
    except Exception:
        pass

    donem_kisa = str(son_donem)[:7]
    tarih_key = f"tarih_{sembol}_{donem_kisa}"
    with HAFIZA_LOCK:
        if bulunan_tarih:
            hafiza_sozluk[tarih_key] = bulunan_tarih.strftime("%Y-%m-%d")
        elif tarih_key in hafiza_sozluk:
            try:
                bulunan_tarih = datetime.strptime(hafiza_sozluk[tarih_key], "%Y-%m-%d").date()
            except Exception:
                bulunan_tarih = bugun
        else:
            hafiza_sozluk[tarih_key] = bugun.strftime("%Y-%m-%d")
            return "YENİ TESPİT", kap_yeni_is, pay_devri_var

    gun_farki = (bugun - bulunan_tarih).days
    if gun_farki <= 0:
        etiket = "BUGÜN"
    elif gun_farki == 1:
        etiket = "DÜN"
    else:
        etiket = f"{gun_farki}G ÖNCE"
    return etiket, kap_yeni_is, pay_devri_var

def hisse_analiz_et(sembol, hafiza_sozluk, xu100_20g=0.0):
    try:
        time.sleep(0.45)
        tk = bp.Ticker(sembol)
        info = {}
        try:
            raw_info = tk.info if isinstance(tk.info, dict) else (tk.fast_info if isinstance(tk.fast_info, dict) else {})
            info = raw_info or {}
        except Exception:
            info = {}

        # 1. Fiyat, Teknik Konum ve Akıllı Para (Hacim) Analizi
        hist = tk.history(period="3mo", interval="1d")
        if hist is None or hist.empty or len(hist) < 22:
            if sembol == "THYAO":
                print(f"[TESHIS-THYAO] hist bos veya kisa: {len(hist) if hist is not None else 'None'}", flush=True)
            return None

        c_col = next((c for c in hist.columns if str(c).lower() in ("close", "kapanis", "kapanış")), None)
        v_col = next((c for c in hist.columns if str(c).lower() in ("volume", "hacim")), None)
        if not c_col:
            if sembol == "THYAO":
                print(f"[TESHIS-THYAO] close kolonu yok: {list(hist.columns)}", flush=True)
            return None
        closes = pd.to_numeric(hist[c_col], errors="coerce").dropna()
        if len(closes) < 22:
            return None


        fiyat = float(closes.iloc[-1])
        if fiyat <= 0:
            return None

        ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        prim_20g = ((fiyat - float(closes.iloc[-20])) / float(closes.iloc[-20]) * 100.0) if len(closes) >= 20 else 0.0

        hacim_artis_pct = 0.0
        if v_col:
            vols = pd.to_numeric(hist[v_col], errors="coerce").dropna()
            if len(vols) >= 20 and float(vols.iloc[-20:].mean()) > 0:
                hacim_artis_pct = ((float(vols.iloc[-3:].mean()) - float(vols.iloc[-20:].mean())) / float(vols.iloc[-20:].mean())) * 100.0

        delta = closes.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_val = float((100 - (100 / (1 + rs))).fillna(50.0).iloc[-1])

        if prim_20g >= 24.0 or rsi_val >= 75.0 or fiyat > ema20 * 1.16:
            teknik_durum = "ÖNCEDEN FİYATLANMIŞ"
            teknik_ikon = "⚠️"
        elif ema20 * 0.96 <= fiyat <= ema20 * 1.07 and rsi_val < 65.0:
            teknik_durum = "DİPTE / ALIM BÖLGESİ"
            teknik_ikon = "🟢"
        elif fiyat > ema20 and rsi_val <= 75.0:
            teknik_durum = "TRENDDE (İZLE)"
            teknik_ikon = "🟡"
        else:
            teknik_durum = "DÜŞÜŞ / DİP ARAYIŞI"
            teknik_ikon = "⚪"

        # 2. Mali Tablolar (Çeyreklik)
        inc_df = _tablo_al(tk, ["quarterly_income_stmt", "quarterly_financials", "income_stmt", "financials"])
        bal_df = _tablo_al(tk, ["quarterly_balance_sheet", "balance_sheet"])
        cf_df = _tablo_al(tk, ["quarterly_cashflow", "cashflow"])

        if inc_df is None or bal_df is None:
            return None

        donem_cols = [str(c)[:10] for c in inc_df.columns]
        son_donem = donem_cols[0] if donem_cols else "Bilinmiyor"
        aciklanma_etiket, kap_yeni_is, pay_devri_var = _haber_ve_bilanco_tara(tk, sembol, son_donem, hafiza_sozluk)

        satislar = _kalem_serisi(inc_df, ["hasilat", "satis gelir", "revenue", "total revenue", "sales"])
        net_kar = _kalem_serisi(inc_df, ["donem net kar", "ana ortaklik", "net income", "net profit"])
        esas_faal_kar = _kalem_serisi(inc_df, ["esas faaliyet kar", "operating income", "ebit"])
        brut_kar = _kalem_serisi(inc_df, ["brut kar", "gross profit"])
        faal_gider = _kalem_serisi(inc_df, ["faaliyet gider", "operating expense", "genel yonetim"])
        favok = _kalem_serisi(inc_df, ["favok", "ebitda"])
        hbk = _kalem_serisi(inc_df, ["hisse basina", "eps", "basic eps"])

        ozkaynak = _kalem_serisi(bal_df, ["ozkaynak", "ozsermaye", "stockholders equity", "total equity"])
        odenmis_sermaye = _kalem_serisi(bal_df, ["odenmis sermaye", "common stock", "share capital"])
        kv_borc = _kalem_serisi(bal_df, ["kisa vadeli yukumluluk", "current liabilities"])
        nakit = _kalem_serisi(bal_df, ["nakit ve nakit benzer", "cash and cash equivalents"])
        toplam_borc = _kalem_serisi(bal_df, ["toplam borc", "finansal borc", "total debt"])

        isletme_nakit = _kalem_serisi(cf_df, ["isletme faaliyet", "operating cash flow"])
        yatirim_harcama = _kalem_serisi(cf_df, ["yatirim faaliyet", "capital expenditure", "capex"])

        if not net_kar or not ozkaynak or ozkaynak[0] <= 0:
            return None

        # 3. Eksik F/K ve PD/DD Otomatik Hesaplama + 3'lü Excel Puanlama
        fk = float(info.get("trailingPE") or info.get("peRatio") or 0)
        pddd = float(info.get("priceToBook") or info.get("pbRatio") or 0)
        sermaye_son = odenmis_sermaye[0] if (odenmis_sermaye and odenmis_sermaye[0] > 0) else float(info.get("sharesOutstanding") or 1)

        if pddd <= 0 and sermaye_son > 0:
            pddd = (fiyat * sermaye_son) / ozkaynak[0]

        yillik_net_kar_tahmin = sum(net_kar[:4]) if len(net_kar) >= 4 else (net_kar[0] * 4)
        ozsermaye_karliligi = (yillik_net_kar_tahmin / ozkaynak[0]) * 100.0
        hbk_son = hbk[0] if hbk else (yillik_net_kar_tahmin / sermaye_son if sermaye_son > 0 else 0)

        if fk <= 0 and hbk_son > 0:
            fk = fiyat / hbk_son

        puan_1 = (ozsermaye_karliligi / 10.0) - pddd
        puan_2 = ((yillik_net_kar_tahmin / sermaye_son) * 10.0 / fiyat) - 1.0 if sermaye_son > 0 else 0.0
        puan_3 = 2.0 + (hbk_son / fiyat)
        excel_toplam_puan = round(max(min(puan_1 + puan_2 + puan_3, 15.0), -10.0), 2)

        # 4. 12 Puanlık Bilanço Karnesi
        bilanco_puan = 0
        if len(ozkaynak) >= 2 and len(net_kar) >= 2 and ozkaynak[1] > 0:
            if (net_kar[0] / ozkaynak[0]) > (net_kar[1] / ozkaynak[1]):
                bilanco_puan += 1
        if len(net_kar) >= 2 and net_kar[0] > net_kar[1] and net_kar[0] > 0:
            bilanco_puan += 1
        if len(satislar) >= 2 and satislar[0] > satislar[1]:
            bilanco_puan += 1
        if len(hbk) >= 2 and hbk[0] > hbk[1]:
            bilanco_puan += 1
        elif len(net_kar) >= 2 and net_kar[0] > net_kar[1]:
            bilanco_puan += 1
        if len(kv_borc) >= 2 and kv_borc[0] < kv_borc[1]:
            bilanco_puan += 1
        if isletme_nakit and isletme_nakit[0] > 0:
            bilanco_puan += 1
        if sermaye_son > 0 and ((ozkaynak[0] - sermaye_son) / sermaye_son) >= 2.0:
            bilanco_puan += 1
        if len(favok) >= 2 and favok[0] > favok[1]:
            bilanco_puan += 1
        if len(yatirim_harcama) >= 2 and abs(yatirim_harcama[0]) > abs(yatirim_harcama[1]):
            bilanco_puan += 1
        if len(esas_faal_kar) >= 2 and esas_faal_kar[0] > esas_faal_kar[1]:
            bilanco_puan += 1
        if len(toplam_borc) >= 2 and len(nakit) >= 2:
            if (toplam_borc[0] - nakit[0]) < (toplam_borc[1] - nakit[1]):
                bilanco_puan += 1
        if len(favok) >= 2 and len(satislar) >= 2 and satislar[0] > 0 and satislar[1] > 0:
            if (favok[0] / satislar[0]) > (favok[1] / satislar[1]):
                bilanco_puan += 1

        # 5. Tek Seferlik Kâr Dedektörü & Faaliyet Kârı Senaryosu
        ebit_0 = esas_faal_kar[0] if esas_faal_kar else (brut_kar[0] - abs(faal_gider[0]) if (brut_kar and faal_gider) else 0)
        ebit_1 = esas_faal_kar[1] if len(esas_faal_kar) >= 2 else 0
        ebit_marj_0 = (ebit_0 / satislar[0] * 100.0) if (satislar and satislar[0] > 0) else 0.0
        ebit_marj_1 = (ebit_1 / satislar[1] * 100.0) if (len(satislar) >= 2 and satislar[1] > 0) else 0.0

        marj_artiyor = ebit_marj_0 > ebit_marj_1
        kar_var = net_kar[0] > 0
        tek_seferlik_mi = kar_var and (ebit_0 <= 0 or net_kar[0] > ebit_0 * 2.1)
        nakit_zayif_mi = kar_var and isletme_nakit and (isletme_nakit[0] < 0)

        if tek_seferlik_mi:
            marj_senaryo = "Tek Seferlik / Makyajlı Kâr"
            senaryo_bonus = -3.5
        elif kar_var and marj_artiyor and not nakit_zayif_mi:
            marj_senaryo = "Süper Büyüme (Kâr+Marj↑)"
            senaryo_bonus = 3.0
        elif kar_var and marj_artiyor and nakit_zayif_mi:
            marj_senaryo = "Kâr+Marj↑ (Nakit Zayıf)"
            senaryo_bonus = 1.0
        elif (not kar_var) and marj_artiyor:
            marj_senaryo = "Dönüşüm (Asıl Kâr Artıyor)"
            senaryo_bonus = 1.5
        elif kar_var and (not marj_artiyor):
            marj_senaryo = "Dikkat: Asıl Kâr Düşmüş"
            senaryo_bonus = -3.0
        else:
            marj_senaryo = "Zayıf Görünüm"
            senaryo_bonus = -4.0

        # 6. Dengeli F/K & PD/DD Puanlaması
        carpan_bonus = 0.0
        if 0 < fk <= 10.0 and 0 < pddd <= 2.0:
            carpan_bonus = 1.5
        elif "Dönüşüm" not in marj_senaryo and (fk > 45.0 or pddd > 10.0):
            carpan_bonus = -2.5

        # 7. Arka Plan Akıllı Katalizörler (Sıralama ve Excel Sebep-Sonuç İçin)
        katalizor_bonus = 0.0
        sebep_listesi = [marj_senaryo]
        net_borc_val = (toplam_borc[0] - nakit[0]) if (toplam_borc and nakit) else 0.0

        if hacim_artis_pct >= 35.0 and fiyat >= ema20 * 0.97:
            katalizor_bonus += 1.5
            sebep_listesi.append(f"Hacim Onaylı (+%{hacim_artis_pct:.0f} Akıllı Para)")

        if kap_yeni_is:
            katalizor_bonus += 1.5
            sebep_listesi.append("KAP Yeni İş / Yatırım Bildirimi")

        if net_borc_val < 0 and isletme_nakit and isletme_nakit[0] > 0:
            katalizor_bonus += 1.0
            sebep_listesi.append("Net Nakit / Döviz Kalkanı")

        if prim_20g > xu100_20g + 3.0:
            katalizor_bonus += 1.0
            sebep_listesi.append("Endeks Üstü Güç (RS+)")

        # 8. Gelecek Çeyrek Beklenti İvmesi + Yıl Sonu Temettü/Bedelsiz Gücü
        beklenti_puani = 0.0
        if len(net_kar) >= 3 and net_kar[0] > net_kar[1] > net_kar[2]:
            beklenti_puani += 3.0
        if len(satislar) >= 3 and satislar[0] > satislar[1] > satislar[2]:
            beklenti_puani += 2.0
        if len(net_kar) >= 5 and net_kar[4] > 0 and net_kar[0] > net_kar[4] * 1.25:
            beklenti_puani += 2.5
        if len(yatirim_harcama) >= 2 and abs(yatirim_harcama[0]) > abs(yatirim_harcama[1]):
            beklenti_puani += 1.5
        if marj_artiyor and not tek_seferlik_mi:
            beklenti_puani += 2.0
        if kap_yeni_is:
            beklenti_puani += 2.0

        bedelsiz_pct = round(max(((ozkaynak[0] - sermaye_son) / sermaye_son) * 100.0, 0.0), 1) if sermaye_son > 0 else 0.0
        if str(son_donem)[5:7] == "09" and bedelsiz_pct >= 500.0 and ozsermaye_karliligi >= 35.0 and not tek_seferlik_mi:
            beklenti_puani += 1.5
            sebep_listesi.append("Yıl Sonu Temettü/Bedelsiz Gücü")

        nedenler = []
        if kap_yeni_is:
            nedenler.append("KAP Yeni İş")
        if len(net_kar) >= 3 and net_kar[0] > net_kar[1] > net_kar[2]:
            nedenler.append("2Ç Kâr İvmesi")
        if len(net_kar) >= 5 and net_kar[4] > 0 and net_kar[0] > net_kar[4] * 1.25:
            nedenler.append("Mevsimsel ↑")
        if len(yatirim_harcama) >= 2 and abs(yatirim_harcama[0]) > abs(yatirim_harcama[1]):
            nedenler.append("Yatırım ↑")
        if marj_artiyor and not tek_seferlik_mi:
            nedenler.append("Marj ↑")
        beklenti_nedeni = " + ".join(nedenler[:2]) if nedenler else "Bilanço Gücü"

        # 9. 6'lı Bileşke Hedef Eder Fiyat (TL) ve Prim Potansiyeli (%) — Saf Bilanço Formülü
        degerlemeler = []
        ref_fk, ref_pddd = 8.5, 1.85
        if fk > 0:
            degerlemeler.append((ref_fk / fk) * fiyat)
        if pddd > 0:
            degerlemeler.append((ref_pddd / pddd) * fiyat)
        if ozsermaye_karliligi > 0 and pddd > 0:
            degerlemeler.append(((ozsermaye_karliligi / 10.0) / pddd) * fiyat)
        if sermaye_son > 0:
            if yillik_net_kar_tahmin > 0:
                degerlemeler.append((yillik_net_kar_tahmin * ref_fk) / sermaye_son)
            yillik_ebit = sum(esas_faal_kar[:4]) if len(esas_faal_kar) >= 4 else (ebit_0 * 4)
            if yillik_ebit > 0:
                degerlemeler.append(((yillik_ebit / sermaye_son) * ref_pddd) * fiyat / 10.0)
            yillik_favok = sum(favok[:4]) if len(favok) >= 4 else ((favok[0] * 4) if favok else 0)
            if yillik_favok > 0:
                favok_eder = ((yillik_favok * 7.5) - net_borc_val) / sermaye_son
                if favok_eder > 0:
                    degerlemeler.append(favok_eder)

        gecerli_deg = [min(max(d, fiyat * 0.25), fiyat * 3.5) for d in degerlemeler if d > 0]
        hedef_eder = round(sum(gecerli_deg) / len(gecerli_deg), 2) if gecerli_deg else fiyat
        potansiyel_pct = round(((hedef_eder - fiyat) / fiyat) * 100.0, 1) if fiyat > 0 else 0.0

        genel_skor = round(bilanco_puan + excel_toplam_puan + senaryo_bonus + carpan_bonus + katalizor_bonus, 2)

        if ("Süper Büyüme" in marj_senaryo or "Dönüşüm" in marj_senaryo) and bilanco_puan >= 6 and "ALIM BÖLGESİ" in teknik_durum and 0 < pddd <= 15.0:
            oncelik_grup = 1
            oncelik_etiket = "1. ÖNCELİKLİ ALIM"
        elif ("Süper Büyüme" in marj_senaryo or "Dönüşüm" in marj_senaryo) and bilanco_puan >= 6 and "ÖNCEDEN FİYATLANMIŞ" not in teknik_durum:
            oncelik_grup = 2
            oncelik_etiket = "2. İZLEME LİSTESİ"
        else:
            oncelik_grup = 3
            oncelik_etiket = "3. FİYATLANMIŞ / DİKKAT"

        return {
            "sembol": sembol,
            "son_donem": son_donem,
            "aciklanma_etiket": aciklanma_etiket,
            "fiyat": round(fiyat, 2),
            "hedef_eder": hedef_eder,
            "potansiyel_pct": potansiyel_pct,
            "bedelsiz_pct": bedelsiz_pct,
            "fk": round(fk, 1) if fk > 0 else 0.0,
            "pddd": round(pddd, 2),
            "roe": round(ozsermaye_karliligi, 1),
            "bilanco_puan": bilanco_puan,
            "excel_puan": excel_toplam_puan,
            "marj_senaryo": marj_senaryo,
            "beklenti_puani": round(beklenti_puani + bilanco_puan * 0.5, 1),
            "beklenti_nedeni": beklenti_nedeni,
            "genel_skor": genel_skor,
            "teknik_durum": teknik_durum,
            "teknik_ikon": teknik_ikon,
            "rsi": round(rsi_val, 1),
            "prim_20g": round(prim_20g, 1),
            "oncelik_grup": oncelik_grup,
            "oncelik_etiket": oncelik_etiket,
            "pay_devri_var": pay_devri_var,
            "grup_etkisi": "Bağımsız Şirket",
            "sebep_listesi": sebep_listesi,
        }
    except Exception as err:
        if sembol in ("THYAO", "KCHOL", "TUPRS", "ASELS"):
            print(f"[HATA-{sembol}] {type(err).__name__}: {err}", flush=True)
        return None


def istirak_etkisi_uygula(sonuclar, grup_haritasi):
    veri_map = {x["sembol"]: x for x in sonuclar}
    for grup_adi, uyeler in grup_haritasi.items():
        ana_kodlar = uyeler.get("ana", [])
        istirak_kodlar = uyeler.get("istirak", [])

        pozitif_ist = []
        negatif_ist = []
        for ik in istirak_kodlar:
            iv = veri_map.get(ik)
            if not iv:
                continue
            if iv.get("pay_devri_var"):
                iv["grup_etkisi"] = f"{grup_adi} (⚠️ Pay Devri KAP - Etki Pasif)"
                continue
            ana_str = ", ".join(ana_kodlar)
            iv["grup_etkisi"] = f"{grup_adi} İştiraki (Ana: {ana_str})"
            if iv["bilanco_puan"] >= 6 and ("Süper Büyüme" in iv["marj_senaryo"] or "Dönüşüm" in iv["marj_senaryo"]):
                pozitif_ist.append(ik)
            elif "Dikkat" in iv["marj_senaryo"] or "Zayıf" in iv["marj_senaryo"]:
                negatif_ist.append(ik)

        for ak in ana_kodlar:
            av = veri_map.get(ak)
            if not av:
                continue
            p_str = ", ".join(pozitif_ist) if pozitif_ist else "-"
            n_str = ", ".join(negatif_ist) if negatif_ist else "-"
            av["grup_etkisi"] = f"{grup_adi} | Pozitif: {p_str} • Negatif: {n_str}"
            if len(pozitif_ist) > len(negatif_ist):
                av["genel_skor"] = round(av["genel_skor"] + 1.0, 2)
                av["beklenti_puani"] = round(av["beklenti_puani"] + 1.5, 1)
                av["sebep_listesi"].append(f"İştirak Desteği (+{p_str})")
                if av["beklenti_nedeni"] == "Bilanço Gücü":
                    av["beklenti_nedeni"] = "İştirak İvmesi ↑"
            elif len(negatif_ist) > len(pozitif_ist):
                av["genel_skor"] = round(av["genel_skor"] - 1.0, 2)
                av["sebep_listesi"].append(f"İştirak Baskısı (-{n_str})")
def _kategori_rozet_bilgisi(senaryo_txt, teknik_txt):
    if "Süper Büyüme" in senaryo_txt:
        s_bg = "#15803d"
    elif "Dönüşüm" in senaryo_txt or "Nakit Zayıf" in senaryo_txt:
        s_bg = "#b45309"
    elif "Tek Seferlik" in senaryo_txt or "Dikkat" in senaryo_txt:
        s_bg = "#b91c1c"
    else:
        s_bg = "#475569"

    if "ALIM BÖLGESİ" in teknik_txt:
        t_bg = "#16a34a"
    elif "TRENDDE" in teknik_txt:
        t_bg = "#ca8a04"
    elif "ÖNCEDEN FİYATLANMIŞ" in teknik_txt:
        t_bg = "#dc2626"
    else:
        t_bg = "#334155"
    return s_bg, t_bg

def gorsel_tablo_ciz(baslik, alt_baslik, satirlar, kolon_basliklari, dosya_adi, simdi_str):
    satir_sayisi = max(len(satirlar), 5)
    fig_h = max(7.5, 2.8 + satir_sayisi * 0.45)
    fig = plt.figure(figsize=(20.0, fig_h), facecolor="#060b19")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#060b19")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0.0, 0.91), 1.0, 0.09, facecolor="#0f172a", edgecolor="none"))
    ax.text(0.022, 0.955, f"MSNGR PRO  •  {baslik}", color="#ffffff", fontsize=17.5, fontweight="bold", ha="left", va="center")
    ax.text(0.978, 0.955, simdi_str, color="#38bdf8", fontsize=13.5, fontweight="bold", ha="right", va="center")
    ax.text(0.022, 0.882, alt_baslik, color="#cbd5e1", fontsize=11.5, fontweight="bold", ha="left", va="center")

    ax.add_patch(patches.FancyBboxPatch((0.018, 0.065), 0.964, 0.785, boxstyle="round,pad=0.004", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
    ax.add_patch(patches.Rectangle((0.018, 0.795), 0.964, 0.055, facecolor="#1e293b", edgecolor="none"))

    x_konumlar = [0.030, 0.215, 0.340, 0.420, 0.565, 0.715, 0.855, 0.968]
    hizalar = ["left", "center", "center", "center", "center", "center", "center", "right"]

    for k_txt, kx, ha_val in zip(kolon_basliklari, x_konumlar, hizalar):
        ax.text(kx, 0.822, k_txt, color="#38bdf8", fontsize=10.5, fontweight="bold", ha=ha_val, va="center")

    satir_adimi = 0.715 / max(satir_sayisi, 1)
    yp = 0.765
    if not satirlar:
        ax.text(0.04, yp, "Kriterlere uygun kayıt bulunamadı.", color="#94a3b8", fontsize=12.0, va="center")
    else:
        for idx, row in enumerate(satirlar):
            if idx % 2 == 0:
                ax.add_patch(patches.Rectangle((0.022, yp - satir_adimi * 0.45), 0.956, satir_adimi * 0.90, facecolor="#131c31", edgecolor="none"))
            for (val_txt, val_col, badge_bg), kx, ha_val in zip(row, x_konumlar, hizalar):
                if badge_bg:
                    ax.text(
                        kx, yp, f" {val_txt} ", color="#ffffff", fontsize=9.2, fontweight="bold", ha=ha_val, va="center",
                        bbox=dict(boxstyle="round,pad=0.24", facecolor=badge_bg, edgecolor="none")
                    )
                else:
                    ax.text(kx, yp, str(val_txt), color=val_col, fontsize=10.2, fontweight="bold", ha=ha_val, va="center")
            yp -= satir_adimi

    ax.text(0.5, 0.028, "MSNGR Temel Analiz & Bilanço Radarı  •  Tespit -> Güncel Takip + Tek Seferlik Kâr Koruması  •  Yatırım tavsiyesi değildir.",
            color="#94a3b8", fontsize=10.5, fontweight="bold", ha="center", va="center")

    fig.savefig(dosya_adi, dpi=160, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig)

def _tespit_performans_hesapla(sembol, donem, guncel_fiyat, hafiza_sozluk):
    donem_kisa = str(donem)[:7]
    key = f"tespit_{sembol}_{donem_kisa}"
    bugun_str = tr_simdi().strftime("%d.%m.%Y")
    with HAFIZA_LOCK:
        if key not in hafiza_sozluk:
            hafiza_sozluk[key] = {"fiyat": guncel_fiyat, "tarih": bugun_str}
            return guncel_fiyat, 0.0, f"{guncel_fiyat:.2f} -> {guncel_fiyat:.2f} (YENİ)"
        tespit_fiyat = float(hafiza_sozluk[key].get("fiyat", guncel_fiyat))
        deg_pct = ((guncel_fiyat - tespit_fiyat) / tespit_fiyat * 100.0) if tespit_fiyat > 0 else 0.0
        return tespit_fiyat, round(deg_pct, 2), f"{tespit_fiyat:.2f} -> {guncel_fiyat:.2f} (%{deg_pct:+.1f})"

def renkli_excel_olustur(aciklanan_list, bekleyen_list, tum_list, beklenti_donem_str, dosya_yolu):
    def _df_hazirla(kaynak, beklenti_sayfasi=False):
        satirlar = []
        for x in kaynak:
            satir = {
                "Öncelik Kategorisi": x["oncelik_etiket"],
                "Hisse": x["sembol"],
                "Bilanço Dönemi": x["son_donem"][:7],
                "Açıklanma": x["aciklanma_etiket"],
                "Tespit Fiyatı (TL)": x["tespit_fiyat"],
                "Güncel Fiyat (TL)": x["fiyat"],
                "Radar Getiri (%)": x["radar_getiri"],
                "Hedef Eder (TL)": x["hedef_eder"],
                "Prim Potansiyeli (%)": x["potansiyel_pct"],
                "Bedelsiz Potansiyeli (%)": x["bedelsiz_pct"],
                "Bilanço Puanı (12)": x["bilanco_puan"],
            }
            if beklenti_sayfasi:
                satir["Beklenti Puanı"] = x["beklenti_puani"]
                satir["Beklenti Kaynağı"] = x.get("beklenti_nedeni", "Bilanço Gücü")
            satir.update({
                "Faaliyet Kâr Durumu": x["marj_senaryo"],
                "F/K": x["fk"] if x["fk"] > 0 else "-",
                "PD/DD": x["pddd"],
                "Özsermaye Kârlılığı (%)": x["roe"],
                "Teknik Konum": x["teknik_durum"],
                "RSI (14)": x["rsi"],
                "Toplam Skor": x["genel_skor"],
                "Grup & İştirak Etkisi": x.get("grup_etkisi", "Bağımsız Şirket"),
                "Sıralama Nedeni (Sebep-Sonuç)": " • ".join(x.get("sebep_listesi", [])),
            })
            satirlar.append(satir)
        return pd.DataFrame(satirlar)

    sayfa2_adi = f"2_{beklenti_donem_str.replace(' ', '_')}_Beklenti"[:31]

    with pd.ExcelWriter(dosya_yolu, engine="openpyxl") as writer:
        onayli_aciklanan = [x for x in aciklanan_list if x["oncelik_grup"] in (1, 2)]
        df1 = _df_hazirla(onayli_aciklanan, beklenti_sayfasi=False)
        df2 = _df_hazirla(bekleyen_list, beklenti_sayfasi=True)
        df3 = _df_hazirla(tum_list, beklenti_sayfasi=False)

        df1.to_excel(writer, sheet_name="1_Bilancosu_Aciklananlar", index=False)
        df2.to_excel(writer, sheet_name=sayfa2_adi, index=False)
        df3.to_excel(writer, sheet_name="3_Tum_BIST_Tam_Liste", index=False)

        header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        green_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
        yellow_fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
        red_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"

            for col_idx in range(1, ws.max_column + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            for row_idx in range(2, ws.max_row + 1):
                kat_val = str(ws.cell(row=row_idx, column=1).value or "")
                if "1. ÖNCELİKLİ" in kat_val:
                    row_fill = green_fill
                elif "2. İZLEME" in kat_val:
                    row_fill = yellow_fill
                else:
                    row_fill = red_fill

                for col_idx in range(1, ws.max_column + 1):
                    c = ws.cell(row=row_idx, column=col_idx)
                    c.fill = row_fill
                    if col_idx in (1, 2):
                        c.font = Font(bold=True)

            for col_idx in range(1, ws.max_column + 1):
                max_len = max(
                    len(str(ws.cell(row=r, column=col_idx).value or ""))
                    for r in range(1, ws.max_row + 1)
                )
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 48)

def telegram_dosya_gonder(dosya_yolu, caption):
    if not TOKEN or not CHAT_ID or not os.path.exists(dosya_yolu):
        return
    url = "https://" + "api.telegram.org/bot" + str(TOKEN) + "/sendDocument"
    try:
        with open(dosya_yolu, "rb") as f:
            requests.post(
                url,
                data={
                    "chat_id": CHAT_ID,
                    "message_thread_id": int(TOPIC_TEMEL_ID),
                    "caption": caption,
                    "parse_mode": "Markdown",
                },
                files={"document": f},
                timeout=35,
            )
    except Exception as e:
        print(f"[TG-TEMEL-HATA] {e}", flush=True)

def telegram_mesaj_gonder(metin):
    if not TOKEN or not CHAT_ID or not metin:
        return
    url = "https://" + "api.telegram.org/bot" + str(TOKEN) + "/sendMessage"
    try:
        requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "message_thread_id": int(TOPIC_TEMEL_ID),
                "text": metin,
                "parse_mode": "Markdown",
            },
            timeout=25,
        )
    except Exception as e:
        print(f"[TG-MSG-HATA] {e}", flush=True)

def main():
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    hafiza = json_yukle(HAFIZA_DOSYASI, {})
    eski_onaylilar = json_yukle(TEMEL_JSON_DOSYASI, {})
    grup_haritasi = grup_haritasi_al()

    hisseler = tum_bist_hisseleri_al()
    xu100_20g = xu100_20g_getiri_al()
    print(f"[TEMEL-TARAMA] Taranacak aktif BIST hisse sayısı: {len(hisseler)}", flush=True)

    sonuclar = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(hisse_analiz_et, s, hafiza, xu100_20g): s for s in hisseler}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                sonuclar.append(res)

    if not sonuclar:
        print("[TEMEL-TARAMA] Veri çekilemedi.", flush=True)
        return

    istirak_etkisi_uygula(sonuclar, grup_haritasi)

    donem_sayim = {}
    for s in sonuclar:
        d = s["son_donem"]
        donem_sayim[d] = donem_sayim.get(d, 0) + 1

    # Kronolojik olarak en ileri bilanço dönemini yakala (1 şirket bile açıklasa yakalar)
    en_yeni_donem = max(donem_sayim.keys())
    beklenti_donem_str = sonraki_ceyrek_etiketi(en_yeni_donem)

    yeni_gelen_bilancolar = []
    for x in sonuclar:
        donem_kisa = str(x["son_donem"])[:7]
        tespit_key = f"tespit_{x['sembol']}_{donem_kisa}"
        ilk_kez_mi = tespit_key not in hafiza
        t_fiyat, r_getiri, r_metin = _tespit_performans_hesapla(x["sembol"], x["son_donem"], x["fiyat"], hafiza)
        x["tespit_fiyat"] = t_fiyat
        x["radar_getiri"] = r_getiri
        x["radar_metin"] = r_metin

        if ilk_kez_mi and x["aciklanma_etiket"] in ("BUGÜN", "DÜN") and x["potansiyel_pct"] >= 20.0 and "Tek Seferlik" not in x["marj_senaryo"] and x["bilanco_puan"] >= 6:
            yeni_gelen_bilancolar.append(x)

    yeni_donem_sayisi = donem_sayim.get(en_yeni_donem, 0)
    yeni_donem_orani = yeni_donem_sayisi / max(len(sonuclar), 1)

    if yeni_donem_sayisi >= 1 and yeni_donem_orani <= 0.90:
        aciklananlar = [x for x in sonuclar if x["son_donem"] == en_yeni_donem]
        bekleyenler = [
            x for x in sonuclar
            if x["son_donem"] != en_yeni_donem
            and x["beklenti_puani"] >= 6.5
            and x["teknik_durum"] != "ÖNCEDEN FİYATLANMIŞ"
            and "Tek Seferlik" not in x["marj_senaryo"]
        ]
    else:
        aciklananlar = list(sonuclar)
        aciklananlar.sort(key=lambda x: (x["oncelik_grup"], -x["genel_skor"]))
        sayfa1_semboller = {x["sembol"] for x in aciklananlar[:18]}
        bekleyenler = [
            x for x in sonuclar
            if x["sembol"] not in sayfa1_semboller
            and x["beklenti_puani"] >= 7.0
            and x["teknik_durum"] != "ÖNCEDEN FİYATLANMIŞ"
            and "Tek Seferlik" not in x["marj_senaryo"]
        ]

    aciklananlar.sort(key=lambda x: (x["oncelik_grup"], -x["genel_skor"]))
    bekleyenler.sort(key=lambda x: (x["oncelik_grup"], -x["beklenti_puani"], -x["genel_skor"]))
    tum_sirali = sorted(sonuclar, key=lambda x: (x["oncelik_grup"], -x["genel_skor"]))

    top_aciklanan = [x for x in aciklananlar if x.get("potansiyel_pct", 0) > 0][:18]
    kolonlar_1 = ["HİSSE • AÇIKLANMA", "TESPİT -> GÜNCEL", "BİLANÇO", "F/K | PD/DD", "FAALİYET KÂR DURUMU", "HEDEF EDER (POT.)", "TEKNİK KONUM", "SKOR | RSI"]
    rows_1 = []
    for x in top_aciklanan:
        s_bg, t_bg = _kategori_rozet_bilgisi(x["marj_senaryo"], x["teknik_durum"])
        r_renk = "#4ade80" if x["radar_getiri"] > 0 else ("#f87171" if x["radar_getiri"] < 0 else "#cbd5e1")
        pot_renk = "#4ade80" if x["potansiyel_pct"] > 0 else "#f87171"
        fk_str = f"{x['fk']:.1f}" if x["fk"] > 0 else "-"
        rows_1.append([
            (f"{x['sembol']} ({x['son_donem'][:7]} • {x['aciklanma_etiket']})", "#ffffff", None),
            (x["radar_metin"], r_renk, None),
            (f"{x['bilanco_puan']}/12", "#38bdf8", None),
            (f"{fk_str} | {x['pddd']:.2f}", "#e2e8f0", None),
            (x["marj_senaryo"], "#ffffff", s_bg),
            (f"{x['hedef_eder']:.2f} TL (%{x['potansiyel_pct']:+.1f})", pot_renk, None),
            (f"{x['teknik_ikon']} {x['teknik_durum']}", "#ffffff", t_bg),
            (f"{x['genel_skor']:.1f} | {x['rsi']:.0f}", "#4ade80", None),
        ])

    gorsel_tablo_ciz(
        baslik="BİLANÇOSU AÇIKLANAN TEMEL ANALİZ LİDERLERİ (SAYFA 1/2)",
        alt_baslik=f"Referans Dönem: {en_yeni_donem}  •  Öncelikli Alımlardan Aşağıya Sıralı • Tespit Sonrası Canlı Getiri Takipli",
        satirlar=rows_1,
        kolon_basliklari=kolonlar_1,
        dosya_adi=GORSEL_1,
        simdi_str=simdi_str,
    )
    telegram_dosya_gonder(GORSEL_1, f"📊 *BIST BİLANÇOSU AÇIKLANAN LİDERLER* (Sayfa 1/2) | {simdi_str}")
    if os.path.exists(GORSEL_1):
        os.remove(GORSEL_1)

    time.sleep(1.0)

    top_bekleyen = bekleyenler[:18]
    kolonlar_2 = ["HİSSE • SON DÖNEM", "TESPİT -> GÜNCEL", "BİLANÇO", "BEKLENTİ", "FAALİYET KÂR DURUMU", "BEKLENTİ KAYNAĞI", "TEKNİK GİRİŞ DURUMU", "SKOR | RSI"]
    rows_2 = []
    for x in top_bekleyen:
        s_bg, t_bg = _kategori_rozet_bilgisi(x["marj_senaryo"], x["teknik_durum"])
        r_renk = "#4ade80" if x["radar_getiri"] > 0 else ("#f87171" if x["radar_getiri"] < 0 else "#cbd5e1")
        rows_2.append([
            (f"{x['sembol']} ({x['son_donem'][:7]})", "#ffffff", None),
            (x["radar_metin"], r_renk, None),
            (f"{x['bilanco_puan']}/12", "#38bdf8", None),
            (f"★ {x['beklenti_puani']:.1f}", "#facc15", None),
            (x["marj_senaryo"], "#ffffff", s_bg),
            (x.get("beklenti_nedeni", "İvme + Marj ↑"), "#38bdf8", None),
            (f"{x['teknik_ikon']} {x['teknik_durum']}", "#ffffff", t_bg),
            (f"{x['genel_skor']:.1f} | {x['rsi']:.0f}", "#c084fc", None),
        ])

    gorsel_tablo_ciz(
        baslik=f"BİLANÇO BEKLENTİ RADARI — {beklenti_donem_str} ÖNGÖRÜ LİSTESİ (SAYFA 2/2)",
        alt_baslik="Mevsimsellik + Son 2 Çeyrek İvmesi + Yatırım/KAP + İştirak Sinerjisi + Henüz Fiyatlanmamış Konum",
        satirlar=rows_2,
        kolon_basliklari=kolonlar_2,
        dosya_adi=GORSEL_2,
        simdi_str=simdi_str,
    )
    telegram_dosya_gonder(GORSEL_2, f"⏳ *BIST {beklenti_donem_str} BİLANÇO BEKLENTİ RADARI* (Sayfa 2/2) | {simdi_str}")
    if os.path.exists(GORSEL_2):
        os.remove(GORSEL_2)

    try:
        renkli_excel_olustur(aciklananlar, bekleyenler, tum_sirali, beklenti_donem_str, EXCEL_DOSYASI)
        telegram_dosya_gonder(EXCEL_DOSYASI, f"📑 *BIST Temel Analiz & {beklenti_donem_str} Beklenti Excel Raporu* | {simdi_str}")
        if os.path.exists(EXCEL_DOSYASI):
            os.remove(EXCEL_DOSYASI)
    except Exception as e:
        print(f"[EXCEL-HATA] {e}", flush=True)

    # Yönetici Özeti, Yeni Gelen Bilanço Kartı ve Bozulan Bilanço Uyarısı
    veri_map = {x["sembol"]: x for x in sonuclar}
    bozulanlar = []
    for eski_sembol in eski_onaylilar.keys():
        guncel_x = veri_map.get(eski_sembol)
        if guncel_x and guncel_x["oncelik_grup"] == 3 and ("Dikkat" in guncel_x["marj_senaryo"] or "Zayıf" in guncel_x["marj_senaryo"] or "Tek Seferlik" in guncel_x["marj_senaryo"]):
            bozulanlar.append(f"{eski_sembol} ({guncel_x['marj_senaryo']})")

    ozet_satirlar = [f"📌 *MSNGR YÖNETİCİ ÖZETİ* | {simdi_str}"]
    if yeni_gelen_bilancolar:
        yeni_gelen_bilancolar.sort(key=lambda x: -x["potansiyel_pct"])
        ozet_satirlar.append("\n🆕 *YENİ GELEN GÜÇLÜ BİLANÇOLAR:*")
        for y in yeni_gelen_bilancolar[:5]:
            ozet_satirlar.append(f"• *{y['sembol']}* ({y['son_donem'][:7]}): {y['fiyat']:.2f} TL -> Eder: *{y['hedef_eder']:.2f} TL* (*%{y['potansiyel_pct']:+.1f}*) | {y['marj_senaryo']}")

    if top_bekleyen:
        ozet_satirlar.append(f"\n🎯 *{beklenti_donem_str} BEKLENTİ LİDERLERİ (İLK 3):*")
        for b in top_bekleyen[:3]:
            ozet_satirlar.append(f"• *{b['sembol']}* (★ {b['beklenti_puani']:.1f}): {b['beklenti_nedeni']} | {b['teknik_durum']}")

    if bozulanlar:
        ozet_satirlar.append("\n⚠️ *LİSTEDEN DÜŞEN / BİLANÇOSU BOZULANLAR:*")
        ozet_satirlar.append("• " + ", ".join(bozulanlar[:6]))

    if len(ozet_satirlar) > 1:
        telegram_mesaj_gonder("\n".join(ozet_satirlar))

    onayli_sozluk = {
        x["sembol"]: {
            "bilanco_puan": x["bilanco_puan"],
            "excel_puan": x["excel_puan"],
            "marj_senaryo": x["marj_senaryo"],
            "teknik_durum": x["teknik_durum"],
            "oncelik_etiket": x["oncelik_etiket"],
        }
        for x in aciklananlar[:40]
        if x["oncelik_grup"] in (1, 2)
    }
    json_kaydet(TEMEL_JSON_DOSYASI, onayli_sozluk)
    json_kaydet(HAFIZA_DOSYASI, hafiza)
    print(f"[TEMEL-TARAMA] Tamamlandı. Kaydedilen temel onaylı hisse: {len(onayli_sozluk)}", flush=True)

if __name__ == "__main__":
    main()
