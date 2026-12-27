import json
import os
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
EXCEL_DOSYASI = "BIST_Temel_Bilanco_Analizi.xlsx"
GORSEL_1 = "temel_aciklanan_liderler.png"
GORSEL_2 = "temel_beklenti_radari.png"

HARIC_ENDEKS = {
    "XU030", "XU050", "XU100", "XBANK", "XUSIN", "XUMAL",
    "XUHIZ", "XHOLD", "XULAS", "XUTEK", "XGMYO", "XELKT", "XGIDA"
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

def tum_bist_hisseleri_al():
    try:
        if hasattr(bp, "companies"):
            df_c = bp.companies()
            if df_c is not None and not df_c.empty:
                kol = next((c for c in df_c.columns if str(c).lower() in ("ticker", "symbol", "kod", "sembol")), df_c.columns[0])
                liste = [str(x).strip().upper() for x in df_c[kol].dropna().tolist()]
                liste = [s for s in liste if s.isalnum() and 3 <= len(s) <= 6 and s not in HARIC_ENDEKS]
                if len(liste) >= 50:
                    return sorted(list(set(liste)))
    except Exception:
        pass

    for idx_kod in ("XUTUM", "XU100"):
        try:
            idx = bp.Index(idx_kod)
            if hasattr(idx, "components") and idx.components:
                return sorted([str(s).strip().upper() for s in idx.components if s not in HARIC_ENDEKS])
        except Exception:
            continue
    return []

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

def _bilanco_aciklanma_tarihi_bul(tk, sembol, son_donem, hafiza_sozluk):
    bugun = tr_simdi().date()
    bulunan_tarih = None

    try:
        haberler = getattr(tk, "news", None)
        if callable(haberler):
            haberler = haberler()
        if isinstance(haberler, pd.DataFrame) and not haberler.empty:
            for _, row in haberler.iterrows():
                baslik = str(row.get("title") or row.get("baslik") or row.get("subject") or "").lower()
                if any(k in baslik for k in ("finansal rapor", "finansal tablo", "bilanço", "bilanco")):
                    raw_t = str(row.get("date") or row.get("tarih") or row.get("published") or "")[:10]
                    if len(raw_t) == 10:
                        bulunan_tarih = datetime.strptime(raw_t, "%Y-%m-%d").date()
                        break
        elif isinstance(haberler, list):
            for h in haberler:
                baslik = str(h.get("title") or h.get("baslik") or "").lower()
                if any(k in baslik for k in ("finansal rapor", "finansal tablo", "bilanço", "bilanco")):
                    raw_t = str(h.get("date") or h.get("tarih") or "")[:10]
                    if len(raw_t) == 10:
                        bulunan_tarih = datetime.strptime(raw_t, "%Y-%m-%d").date()
                        break
    except Exception:
        pass

    tarih_key = f"tarih_{sembol}_{son_donem}"
    if bulunan_tarih:
        hafiza_sozluk[tarih_key] = bulunan_tarih.strftime("%Y-%m-%d")
    elif tarih_key in hafiza_sozluk:
        try:
            bulunan_tarih = datetime.strptime(hafiza_sozluk[tarih_key], "%Y-%m-%d").date()
        except Exception:
            bulunan_tarih = bugun
    else:
        hafiza_sozluk[tarih_key] = bugun.strftime("%Y-%m-%d")
        return "YENİ TESPİT"

    gun_farki = (bugun - bulunan_tarih).days
    if gun_farki <= 0:
        return "BUGÜN"
    elif gun_farki == 1:
        return "DÜN"
    else:
        return f"{gun_farki}G ÖNCE"

def hisse_analiz_et(sembol, hafiza_sozluk):
    try:
        tk = bp.Ticker(sembol)
        info = {}
        try:
            raw_info = tk.info if isinstance(tk.info, dict) else (tk.fast_info if isinstance(tk.fast_info, dict) else {})
            info = raw_info or {}
        except Exception:
            info = {}

        # 1. Fiyat ve Teknik Konum Analizi
        hist = tk.history(period="6mo", interval="1d")
        if hist is None or hist.empty or len(hist) < 30:
            return None

        c_col = next((c for c in hist.columns if str(c).lower() in ("close", "kapanis", "kapanış")), None)
        if not c_col:
            return None
        closes = pd.to_numeric(hist[c_col], errors="coerce").dropna()
        if len(closes) < 30:
            return None

        fiyat = float(closes.iloc[-1])
        if fiyat <= 0:
            return None

        ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        prim_20g = ((fiyat - float(closes.iloc[-20])) / float(closes.iloc[-20]) * 100.0) if len(closes) >= 20 else 0.0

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
        aciklanma_etiket = _bilanco_aciklanma_tarihi_bul(tk, sembol, son_donem, hafiza_sozluk)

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

        # 3. Videodaki 3'lü Excel Puanlama Formülü (+15 Tavan Sınırı)
        fk = float(info.get("trailingPE") or info.get("peRatio") or 0)
        pddd = float(info.get("priceToBook") or info.get("pbRatio") or 0)
        sermaye_son = odenmis_sermaye[0] if (odenmis_sermaye and odenmis_sermaye[0] > 0) else float(info.get("sharesOutstanding") or 1)

        if pddd <= 0 and sermaye_son > 0:
            pddd = (fiyat * sermaye_son) / ozkaynak[0]

        yillik_net_kar_tahmin = sum(net_kar[:4]) if len(net_kar) >= 4 else (net_kar[0] * 4)

def hisse_analiz_et(sembol):
    try:
        tk = bp.Ticker(sembol)
        info = {}
        try:
            raw_info = tk.info if isinstance(tk.info, dict) else (tk.fast_info if isinstance(tk.fast_info, dict) else {})
            info = raw_info or {}
        except Exception:
            info = {}

        # Fiyat ve Teknik Konum Analizi (Son 90 Gün)
        hist = tk.history(period="6mo", interval="1d")
        if hist is None or hist.empty or len(hist) < 30:
            return None

        c_col = next((c for c in hist.columns if str(c).lower() in ("close", "kapanis", "kapanış")), None)
        if not c_col:
            return None
        closes = pd.to_numeric(hist[c_col], errors="coerce").dropna()
        if len(closes) < 30:
            return None

        fiyat = float(closes.iloc[-1])
        if fiyat <= 0:
            return None

        ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        prim_20g = ((fiyat - float(closes.iloc[-20])) / float(closes.iloc[-20]) * 100.0) if len(closes) >= 20 else 0.0

        # RSI (14)
        delta = closes.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_val = float((100 - (100 / (1 + rs))).fillna(50.0).iloc[-1])

        # Teknik Durum Sınıflandırması (Önceden Fiyatlanmış mı?)
        if prim_20g >= 24.0 or rsi_val >= 75.0 or fiyat > ema20 * 1.16:
            teknik_durum = "ÖNCEDEN FİYATLANMIŞ"
            teknik_renk = "#f87171"
            teknik_ikon = "⚠️"
        elif fiyat >= ema20 * 0.96 and fiyat <= ema20 * 1.07 and rsi_val < 65.0:
            teknik_durum = "DİPTE / ALIM BÖLGESİ"
            teknik_renk = "#4ade80"
            teknik_ikon = "🟢"
        elif fiyat > ema20 and rsi_val <= 75.0:
            teknik_durum = "TRENDDE (İZLE)"
            teknik_renk = "#facc15"
            teknik_ikon = "🟡"
        else:
            teknik_durum = "DÜŞÜŞ / DİP ARAYIŞI"
            teknik_renk = "#94a3b8"
            teknik_ikon = "⚪"

        # Mali Tablolar (Çeyreklik)
        inc_df = _tablo_al(tk, ["quarterly_income_stmt", "quarterly_financials", "income_stmt", "financials"])
        bal_df = _tablo_al(tk, ["quarterly_balance_sheet", "balance_sheet"])
        cf_df = _tablo_al(tk, ["quarterly_cashflow", "cashflow"])

        if inc_df is None or bal_df is None:
            return None

        # Son Bilanço Dönemi Etiketi (Örn: 2026-09-30 veya 2026/9)
        donem_cols = [str(c)[:10] for c in inc_df.columns]
        son_donem = donem_cols[0] if donem_cols else "Bilinmiyor"

        # Temel Kalem Serileri (En yeniden eskiye [0] -> son çeyrek, [1] -> önceki çeyrek)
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

        # ==================== 1. VİDEODAKİ 3'LÜ EXCEL PUANLAMA FORMÜLÜ ====================
        fk = float(info.get("trailingPE") or info.get("peRatio") or 0)
        pddd = float(info.get("priceToBook") or info.get("pbRatio") or 0)
        sermaye_son = odenmis_sermaye[0] if (odenmis_sermaye and odenmis_sermaye[0] > 0) else float(info.get("sharesOutstanding") or 1)

        if pddd <= 0 and sermaye_son > 0:
            piyasa_degeri = fiyat * sermaye_son
            pddd = piyasa_degeri / ozkaynak[0]

        yillik_net_kar_tahmin = sum(net_kar[:4]) if len(net_kar) >= 4 else (net_kar[0] * 4)
        ozsermaye_karliligi = (yillik_net_kar_tahmin / ozkaynak[0]) * 100.0
        hbk_son = hbk[0] if hbk else (yillik_net_kar_tahmin / sermaye_son if sermaye_son > 0 else 0)

        puan_1 = (ozsermaye_karliligi / 10.0) - pddd
        puan_2 = ((yillik_net_kar_tahmin / sermaye_son) * 10.0 / fiyat) - 1.0 if sermaye_son > 0 else 0.0
        puan_3 = 2.0 + (hbk_son / fiyat)
        excel_toplam_puan = round(puan_1 + puan_2 + puan_3, 2)

        # ==================== 2. 12 PUANLIK BİLANÇO KARNELENDİRME ====================
        bilanco_puan = 0
        # 1. Özkaynak Kârlılığı Artışı
        if len(ozkaynak) >= 2 and len(net_kar) >= 2 and ozkaynak[1] > 0:
            if (net_kar[0] / ozkaynak[0]) > (net_kar[1] / ozkaynak[1]):
                bilanco_puan += 1
        # 2. Net Kâr Artışı
        if len(net_kar) >= 2 and net_kar[0] > net_kar[1] and net_kar[0] > 0:
            bilanco_puan += 1
        # 3. Satış Artışı
        if len(satislar) >= 2 and satislar[0] > satislar[1]:
            bilanco_puan += 1
        # 4. HBK Artışı
        if len(hbk) >= 2 and hbk[0] > hbk[1]:
            bilanco_puan += 1
        elif len(net_kar) >= 2 and net_kar[0] > net_kar[1]:
            bilanco_puan += 1
        # 5. Kısa Vadeli Borç Azalışı
        if len(kv_borc) >= 2 and kv_borc[0] < kv_borc[1]:
            bilanco_puan += 1
        # 6. Serbest Nakit Akışı Pozitif
        if isletme_nakit and isletme_nakit[0] > 0:
            bilanco_puan += 1
        # 7. Bedelsiz Potansiyeli Yüksek (> %200)
        if sermaye_son > 0 and ((ozkaynak[0] - sermaye_son) / sermaye_son) >= 2.0:
            bilanco_puan += 1
        # 8. FAVÖK Artışı
        if len(favok) >= 2 and favok[0] > favok[1]:
            bilanco_puan += 1
        # 9. Yatırımlarını Artıran
        if len(yatirim_harcama) >= 2 and abs(yatirim_harcama[0]) > abs(yatirim_harcama[1]):
            bilanco_puan += 1
        # 10. Esas Faaliyet Kârı Artışı
        if len(esas_faal_kar) >= 2 and esas_faal_kar[0] > esas_faal_kar[1]:
            bilanco_puan += 1
        # 11. Net Borcunu Azaltan
        if len(toplam_borc) >= 2 and len(nakit) >= 2:
            if (toplam_borc[0] - nakit[0]) < (toplam_borc[1] - nakit[1]):
                bilanco_puan += 1
        # 12. FAVÖK Marjı Artışı
        if len(favok) >= 2 and len(satislar) >= 2 and satislar[0] > 0 and satislar[1] > 0:
            if (favok[0] / satislar[0]) > (favok[1] / satislar[1]):
                bilanco_puan += 1

        # ==================== 3. EBIT MARJ SENARYOSU ====================
        ebit_0 = esas_faal_kar[0] if esas_faal_kar else (brut_kar[0] - abs(faal_gider[0]) if (brut_kar and faal_gider) else 0)
        ebit_1 = esas_faal_kar[1] if len(esas_faal_kar) >= 2 else 0
        ebit_marj_0 = (ebit_0 / satislar[0] * 100.0) if (satislar and satislar[0] > 0) else 0.0
        ebit_marj_1 = (ebit_1 / satislar[1] * 100.0) if (len(satislar) >= 2 and satislar[1] > 0) else 0.0

        marj_artiyor = ebit_marj_0 > ebit_marj_1
        kar_var = net_kar[0] > 0

        if kar_var and marj_artiyor:
            marj_senaryo = "S3: Compounder (Kâr+Marj↑)"
            senaryo_bonus = 2.0
        elif (not kar_var) and marj_artiyor:
            marj_senaryo = "S2: Dönüşüm (Marj İyileşiyor)"
            senaryo_bonus = 1.0
        elif kar_var and (not marj_artiyor):
            marj_senaryo = "S1: Dikkat (Marj Erimesi)"
            senaryo_bonus = -1.5
        else:
            marj_senaryo = "Zayıf Görünüm"
            senaryo_bonus = -2.0

        # ==================== 4. BİLANÇO BEKLENTİ İVMESİ ====================
        beklenti_puani = 0.0
        if len(net_kar) >= 3 and net_kar[0] > net_kar[1] > net_kar[2]:
            beklenti_puani += 3.0
        if len(satislar) >= 3 and satislar[0] > satislar[1] > satislar[2]:
            beklenti_puani += 2.0
        if len(net_kar) >= 5 and net_kar[0] > 0 and net_kar[0] > net_kar[4] * 1.25:
            beklenti_puani += 2.0
        if marj_artiyor:
            beklenti_puani += 2.0

        genel_skor = round(bilanco_puan + excel_toplam_puan + senaryo_bonus, 2)

        return {
            "sembol": sembol,
            "son_donem": son_donem,
            "fiyat": round(fiyat, 2),
            "pddd": round(pddd, 2),
            "roe": round(ozsermaye_karliligi, 1),
            "bilanco_puan": bilanco_puan,
            "excel_puan": excel_toplam_puan,
            "marj_senaryo": marj_senaryo,
            "beklenti_puani": round(beklenti_puani + bilanco_puan * 0.5, 1),
            "genel_skor": genel_skor,
            "teknik_durum": teknik_durum,
            "teknik_renk": teknik_renk,
            "teknik_ikon": teknik_ikon,
            "rsi": round(rsi_val, 1),
            "prim_20g": round(prim_20g, 1),
        }
    except Exception:
        return None

def gorsel_tablo_ciz(baslik, alt_baslik, satirlar, kolon_basliklari, dosya_adi, simdi_str):
    satir_sayisi = max(len(satirlar), 5)
    fig_h = max(7.2, 2.8 + satir_sayisi * 0.42)
    fig = plt.figure(figsize=(18.5, fig_h), facecolor="#060b19")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#060b19")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0.0, 0.91), 1.0, 0.09, facecolor="#0f172a", edgecolor="none"))
    ax.text(0.025, 0.955, f"MSNGR PRO  •  {baslik}", color="#ffffff", fontsize=17.5, fontweight="bold", ha="left", va="center")
    ax.text(0.975, 0.955, simdi_str, color="#38bdf8", fontsize=13.5, fontweight="bold", ha="right", va="center")
    ax.text(0.025, 0.882, alt_baslik, color="#cbd5e1", fontsize=11.5, fontweight="bold", ha="left", va="center")

    ax.add_patch(patches.FancyBboxPatch((0.02, 0.065), 0.96, 0.785, boxstyle="round,pad=0.004", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
    ax.add_patch(patches.Rectangle((0.02, 0.795), 0.96, 0.055, facecolor="#1e293b", edgecolor="none"))

    x_konumlar = [0.035, 0.165, 0.255, 0.345, 0.435, 0.655, 0.785, 0.965]
    hizalar = ["left", "center", "center", "center", "left", "center", "center", "right"]

    for k_txt, kx, ha_val in zip(kolon_basliklari, x_konumlar, hizalar):
        ax.text(kx, 0.822, k_txt, color="#38bdf8", fontsize=10.8, fontweight="bold", ha=ha_val, va="center")

    satir_adimi = 0.715 / max(satir_sayisi, 1)
    yp = 0.765
    if not satirlar:
        ax.text(0.04, yp, "Kriterlere uygun kayıt bulunamadı.", color="#94a3b8", fontsize=12.0, va="center")
    else:
        for idx, row in enumerate(satirlar):
            if idx % 2 == 0:
                ax.add_patch(patches.Rectangle((0.024, yp - satir_adimi * 0.45), 0.952, satir_adimi * 0.90, facecolor="#131c31", edgecolor="none"))
            for (val_txt, val_col), kx, ha_val in zip(row, x_konumlar, hizalar):
                ax.text(kx, yp, str(val_txt), color=val_col, fontsize=10.5, fontweight="bold", ha=ha_val, va="center")
            yp -= satir_adimi

    ax.text(0.5, 0.028, "MSNGR Temel Analiz & Bilanço Radarı  •  12 Puan Bilanço + Excel Değerleme + EBIT Marj + Teknik Konum  •  Yatırım tavsiyesi değildir.",
            color="#94a3b8", fontsize=10.5, fontweight="bold", ha="center", va="center")

    fig.savefig(dosya_adi, dpi=160, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig)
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

def main():
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    hisseler = tum_bist_hisseleri_al()
    print(f"[TEMEL-TARAMA] Taranacak BIST hisse sayısı: {len(hisseler)}", flush=True)

    sonuclar = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(hisse_analiz_et, s): s for s in hisseler}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                sonuclar.append(res)

    if not sonuclar:
        print("[TEMEL-TARAMA] Veri çekilemedi.", flush=True)
        return

    donem_sayim = {}
    for s in sonuclar:
        d = s["son_donem"]
        donem_sayim[d] = donem_sayim.get(d, 0) + 1
    en_yeni_donem = max(donem_sayim.items(), key=lambda x: x[1])[0]

    yeni_donem_orani = donem_sayim.get(en_yeni_donem, 0) / max(len(sonuclar), 1)
    if 0.08 <= yeni_donem_orani <= 0.80:
        aciklananlar = [x for x in sonuclar if x["son_donem"] == en_yeni_donem]
        bekleyenler = [x for x in sonuclar if x["son_donem"] != en_yeni_donem]
    else:
        aciklananlar = list(sonuclar)
        bekleyenler = [x for x in sonuclar if x["beklenti_puani"] >= 9.0 and x["teknik_durum"] != "ÖNCEDEN FİYATLANMIŞ"]

    aciklananlar.sort(key=lambda x: x["genel_skor"], reverse=True)
    top_aciklanan = aciklananlar[:18]

    kolonlar_1 = ["HİSSE / DÖNEM", "FİYAT", "BİLANÇO", "EXCEL SKOR", "EBIT MARJ SENARYOSU", "20G PRİM / RSI", "TEKNİK KONUM", "TOPLAM"]
    rows_1 = []
    for x in top_aciklanan:
        s_renk = "#4ade80" if "S3" in x["marj_senaryo"] else ("#facc15" if "S2" in x["marj_senaryo"] else "#f87171")
        rows_1.append([
            (f"{x['sembol']} ({x['son_donem'][:7]})", "#ffffff"),
            (f"{x['fiyat']:.2f} TL", "#e2e8f0"),
            (f"{x['bilanco_puan']}/12", "#38bdf8"),
            (f"{x['excel_puan']:+.2f}", "#c084fc"),
            (x["marj_senaryo"], s_renk),
            (f"%{x['prim_20g']:+.1f} | {x['rsi']}", "#cbd5e1"),
            (f"{x['teknik_ikon']} {x['teknik_durum']}", x["teknik_renk"]),
            (f"{x['genel_skor']:.1f}", "#4ade80"),
        ])

    gorsel_tablo_ciz(
        baslik="BİLANÇOSU AÇIKLANAN TEMEL ANALİZ LİDERLERİ (SAYFA 1/2)",
        alt_baslik=f"Referans Son Dönem: {en_yeni_donem}  •  12 Puan Bilanço + Excel Değerleme + EBIT Marj + Teknik Fiyatlama Kontrolü",
        satirlar=rows_1,
        kolon_basliklari=kolonlar_1,
        dosya_adi=GORSEL_1,
        simdi_str=simdi_str,
    )
    telegram_dosya_gonder(GORSEL_1, f"📊 *BIST BİLANÇOSU AÇIKLANAN LİDERLER* (Sayfa 1/2) | {simdi_str}")
    if os.path.exists(GORSEL_1):
        os.remove(GORSEL_1)

    time.sleep(1.0)

    bekleyenler.sort(key=lambda x: (x["beklenti_puani"], x["excel_puan"]), reverse=True)
    top_bekleyen = bekleyenler[:18]

    kolonlar_2 = ["HİSSE / SON DÖNEM", "FİYAT", "BİLANÇO", "BEKLENTİ", "EBIT MARJ SENARYOSU", "20G PRİM / RSI", "TEKNİK GİRİŞ DURUMU", "EXCEL"]
    rows_2 = []
    for x in top_bekleyen:
        s_renk = "#4ade80" if "S3" in x["marj_senaryo"] else ("#facc15" if "S2" in x["marj_senaryo"] else "#f87171")
        rows_2.append([
            (f"{x['sembol']} ({x['son_donem'][:7]})", "#ffffff"),
            (f"{x['fiyat']:.2f} TL", "#e2e8f0"),
            (f"{x['bilanco_puan']}/12", "#38bdf8"),
            (f"★ {x['beklenti_puani']:.1f}", "#facc15"),
            (x["marj_senaryo"], s_renk),
            (f"%{x['prim_20g']:+.1f} | {x['rsi']}", "#cbd5e1"),
            (f"{x['teknik_ikon']} {x['teknik_durum']}", x["teknik_renk"]),
            (f"{x['excel_puan']:+.2f}", "#c084fc"),
        ])

    gorsel_tablo_ciz(
        baslik="BİLANÇO BEKLENTİ RADARI — HENÜZ AÇIKLAMAYAN ADAYLAR (SAYFA 2/2)",
        alt_baslik="Son 2 Çeyrek Büyüme İvmesi + Mevsimsellik + Henüz Fiyatlanmamış Teknik Konum Taraması",
        satirlar=rows_2,
        kolon_basliklari=kolonlar_2,
        dosya_adi=GORSEL_2,
        simdi_str=simdi_str,
    )
    telegram_dosya_gonder(GORSEL_2, f"⏳ *BIST BİLANÇO BEKLENTİ RADARI* (Sayfa 2/2) | {simdi_str}")
    if os.path.exists(GORSEL_2):
        os.remove(GORSEL_2)

    try:
        with pd.ExcelWriter(EXCEL_DOSYASI, engine="openpyxl") as writer:
            pd.DataFrame(aciklananlar).to_excel(writer, sheet_name="Aciklanan_Bilancolar", index=False)
            pd.DataFrame(bekleyenler).to_excel(writer, sheet_name="Bilanco_Beklenti_Radari", index=False)
        telegram_dosya_gonder(EXCEL_DOSYASI, f"📑 *BIST Temel Analiz & Bilanço Tam Excel Raporu* | {simdi_str}")
        if os.path.exists(EXCEL_DOSYASI):
            os.remove(EXCEL_DOSYASI)
    except Exception as e:
        print(f"[EXCEL-HATA] {e}", flush=True)

    onayli_sozluk = {
        x["sembol"]: {
            "bilanco_puan": x["bilanco_puan"],
            "excel_puan": x["excel_puan"],
            "marj_senaryo": x["marj_senaryo"],
            "teknik_durum": x["teknik_durum"],
        }
        for x in aciklananlar[:35]
        if x["bilanco_puan"] >= 7
    }
    json_kaydet(TEMEL_JSON_DOSYASI, onayli_sozluk)
    print(f"[TEMEL-TARAMA] Tamamlandı. Kaydedilen temel onaylı hisse: {len(onayli_sozluk)}", flush=True)

if __name__ == "__main__":
    main()
