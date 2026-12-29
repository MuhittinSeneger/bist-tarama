import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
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
BIST_KONU_ID = 3         # Telegram grubundaki "BIST Formasyon..." sekmesinin Topic ID'si
TARAMALAR_KONU_ID = 298  # Telegram grubundaki yeni "Taramalar" sekmesinin Topic ID'si

TAKIP_DOSYASI = "aktif_formasyonlar.json"
OZET_DOSYASI = "gunluk_ozet.json"
TARAMA_TAKIP_DOSYASI = "tarama_takip.json"
SABAH_GORSEL_1 = "sabah_bulteni_1.png"
SABAH_GORSEL_2 = "sabah_bulteni_2_kap.png"
ACILIS_GORSEL = "acilis_yol_haritasi.png"
ARSIV_DOSYASI = "islem_arsivi.json"
PERYODIK_GORSEL_DOSYASI = "periyodik_performans.png"

ENDEKSLER = ["XU030", "XU100"]

MIN_RR_ORANI = 2.50
MIN_HACIM_ORANI = 1.35
KIRILIM_ALT_YAKINLIK_PCT = 0.006
KIRILIM_UST_TOLERANS_PCT = 0.012
PERIYOT_MAX_STOP = {"1h": 0.020, "4h": 0.030, "1d": 0.040}
PERIYOT_MIN_HEDEF_PCT = {"1h": 0.040, "4h": 0.060, "1d": 0.080}

MIN_GUNLUK_TL_HACIM = 30_000_000
MAX_PDDD = 20.0
BAR_SAYISI = 120

PERIYOTLAR = ["1h", "4h", "1d"]
PERIYOT_GECMIS = {"1h": "3mo", "4h": "3mo", "1d": "1y"}
PERIYOT_ETIKET = {"1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}
PERIYOT_KISA = {"1h": "1 SAAT", "4h": "4 SAAT", "1d": "GÜNLÜK"}

# ==================== KAZANAN KOMBİNASYON & OTOMATİK EXCEL MODÜLÜ ====================
def _atr_seviyeleri_hesapla(df: pd.DataFrame, giris_fiyati: float, periyot: int = 14) -> dict:
    if df is None or len(df) < periyot + 1:
        atr = giris_fiyati * 0.012
    else:
        high = df["High"].astype(float)
        low = df["Low"].astype(float)
        close = df["Close"].astype(float)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr_val = tr.rolling(window=periyot).mean().iloc[-1]
        atr = float(atr_val) if (pd.notna(atr_val) and atr_val > 0) else giris_fiyati * 0.012

    stop = round(giris_fiyati - (1.5 * atr), 2)
    tp1 = round(giris_fiyati + (2.0 * atr), 2)
    tp2 = round(giris_fiyati + (3.5 * atr), 2)
    return {
        "atr": round(atr, 2),
        "stop": stop,
        "stop_pct": round(((stop - giris_fiyati) / giris_fiyati) * 100.0, 2),
        "tp1": tp1,
        "tp1_pct": round(((tp1 - giris_fiyati) / giris_fiyati) * 100.0, 2),
        "tp2": tp2,
        "tp2_pct": round(((tp2 - giris_fiyati) / giris_fiyati) * 100.0, 2),
    }

def _kazanan_kombinasyon_gecer_mi(detay: dict, etiket_listesi: list, kapanis_sonrasi: bool = False) -> bool:
    hacim = float(detay.get("hacim", 0))
    degisim = float(detay.get("degisim", 0))
    if not (1.8 <= hacim <= 6.5):
        return False
    if not kapanis_sonrasi and not (0.5 <= degisim <= 4.0):
        return False
    if len(etiket_listesi) < 3:
        return False
    ust_periyot_var = any(("[4h]" in e or "[1d]" in e) for e in etiket_listesi)
    return ust_periyot_var

def _tarama_excel_olustur_ve_gonder(takip: dict, yarin_izleme_listesi: list):
    if not TOKEN or not CHAT_ID:
        return
    tarih_etiket = tr_simdi().strftime("%d_%m_%Y")
    dosya_adi = f"MSNGR_Tarama_Raporu_{tarih_etiket}.xlsx"
    try:
        rows_gun = []
        for k in takip.get("kayitlar", {}).values():
            if not k.get("kart_gonderildi"):
                continue
            g = float(k["giris_fiyat"])
            z = float(k["zirve_fiyat"])
            s = float(k["son_fiyat"])
            z_pct = ((z - g) / g) if g > 0 else 0.0
            s_pct = ((s - g) / g) if g > 0 else 0.0
            rows_gun.append({
                "Tarama Saati": k.get("saat", ""),
                "Hisse Kodu": k.get("sembol", ""),
                "Onaylar": k.get("strateji", ""),
                "Giris Fiyati": round(g, 2),
                "Gun Ici Zirve": round(z, 2),
                "Giris -> Zirve (% Kar)": round(z_pct, 4),
                "Kapanis Fiyati": round(s, 2),
                "Giris -> Kapanis (% Kar/Zarar)": round(s_pct, 4),
                "Zirve - Kapanis Farki": round(s_pct - z_pct, 4),
                "Hacim Carpani": k.get("hacim", 0),
            })

        df_gun = pd.DataFrame(rows_gun)
        if not df_gun.empty:
            ort_satir = {
                "Tarama Saati": "GENEL ORTALAMA",
                "Hisse Kodu": f"{len(df_gun)} Sinyal",
                "Onaylar": "",
                "Giris Fiyati": "",
                "Gun Ici Zirve": "",
                "Giris -> Zirve (% Kar)": round(df_gun["Giris -> Zirve (% Kar)"].mean(), 4),
                "Kapanis Fiyati": "",
                "Giris -> Kapanis (% Kar/Zarar)": round(df_gun["Giris -> Kapanis (% Kar/Zarar)"].mean(), 4),
                "Zirve - Kapanis Farki": round(df_gun["Zirve - Kapanis Farki"].mean(), 4),
                "Hacim Carpani": "",
            }
            df_gun = pd.concat([df_gun, pd.DataFrame([ort_satir])], ignore_index=True)

        df_yarin = pd.DataFrame(yarin_izleme_listesi)

        with pd.ExcelWriter(dosya_adi, engine="openpyxl") as writer:
            (df_gun if not df_gun.empty else pd.DataFrame([{"Bilgi": "Bugun filtreye uyan gun ici sinyal yok"}])).to_excel(
                writer, sheet_name="Gun Ici Tekil Sinyaller", index=False
            )
            (df_yarin if not df_yarin.empty else pd.DataFrame([{"Bilgi": "Kapanis taramasinda aday yok"}])).to_excel(
                writer, sheet_name="Yarin Izleme Listesi", index=False
            )

        if os.path.exists(dosya_adi):
            url = f"https://telegram.org{TOKEN}/sendDocument"
            with open(dosya_adi, "rb") as f:
                requests.post(
                    url,
                    data={
                        "chat_id": CHAT_ID,
                        "message_thread_id": TARAMALAR_KONU_ID,
                        "caption": f"📊 *MSNGR GÜNLÜK TARAMA & KÂR/ZARAR EXCEL RAPORU* — {tr_simdi().strftime('%d.%m.%Y')}",
                        "parse_mode": "Markdown",
                    },
                    files={"document": f},
                    timeout=35,
                )
            os.remove(dosya_adi)
    except Exception as e:
        print(f"[EXCEL-RAPOR-HATA] {e}", flush=True)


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
        "acilis_gonderildi": False,
        "rapor_gonderildi": False,
        "haftalik_gonderildi": False,
        "aylik_gonderildi": False,
        "yeni": [],
        "basarili": [],
        "stop": [],
        "iptal": [],
        "uyarilar": [],
    }
    veri = json_yukle(OZET_DOSYASI, varsayilan)
    if veri.get("tarih") != bugun:
        return varsayilan
    for k, v in varsayilan.items():
        veri.setdefault(k, v)
    return veri

def _kod_gecerli_mi(kod: str) -> bool:
    s = str(kod or "").strip().upper()
    haric = {"XU100", "XU030", "XUTUM", "XBANK", "XUSIN", "XYILDIZ", "XUHIZ", "XHOLD", "XULAS", "XGMYO", "XUTEK", "XSGRT", "XGIDA", "XELKT", "XILTM"}
    if not s or s in haric:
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
    try:
        fn = getattr(bp, "vbts", None) or getattr(bp, "tedbirli_hisseler", None)
        if callable(fn):
            _kodlari_topla(fn(), tedbirliler)
    except Exception:
        pass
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
    if getattr(d.index, "tz", None) is not None:
        d.index = d.index.tz_localize(None)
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
        return True
    except Exception:
        return True

def veri_cek(sembol, periyot, deneme=2, tail_limit=BAR_SAYISI):
    gecmis = PERIYOT_GECMIS.get(periyot, "1y")
    for i in range(deneme):
        try:
            time.sleep(0.04)
            if sembol.startswith("X") and len(sembol) <= 6:
                raw = bp.Index(sembol).history(period=gecmis, interval=periyot)
            else:
                raw = bp.Ticker(sembol).history(period=gecmis, interval=periyot)
            df = df_normalize(raw)
            if df is None or not periyot_gercek_mi(df, periyot):
                return None
            return df.tail(tail_limit).copy() if tail_limit else df.copy()
        except Exception as e:
            if "429" in str(e) and i < deneme - 1:
                time.sleep(1.0 * (i + 1))
                continue
            return None
    return None

def saatlikten_4s_uret(df_1h_tam):
    if df_1h_tam is None or len(df_1h_tam) < 80:
        return None
    df_4h = df_1h_tam.resample("4h", offset="2h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    return df_4h.tail(BAR_SAYISI).copy() if len(df_4h) >= 50 else None

def temel_veri_al(sembol):
    if sembol in ENDEKSLER:
        return "-", "-", None, None
    try:
        info = getattr(bp.Ticker(sembol), "info", {}) or {}
        fk = info.get("trailingPE") or info.get("pe") or info.get("fk")
        pddd = info.get("priceToBook") or info.get("pb") or info.get("pddd")
        hasilat = info.get("totalRevenue") or info.get("revenue") or info.get("satislar")
        fk_str = f"{float(fk):.2f}" if fk else "-"
        pddd_val = float(pddd) if pddd is not None else None
        pddd_str = f"{pddd_val:.2f}" if pddd_val is not None else "-"
        hasilat_val = float(hasilat) if hasilat else None
        return fk_str, pddd_str, pddd_val, hasilat_val
    except Exception:
        return "-", "-", None, None

def spek_veya_sig_mi(df_1d, pddd_val=None):
    if df_1d is None or len(df_1d) < 20:
        return True
    if pddd_val is not None and (pddd_val <= 0 or pddd_val > MAX_PDDD):
        return True
    son20 = df_1d.tail(20)
    tl_hacim = (son20["Close"] * son20["Volume"]).mean()
    if tl_hacim < MIN_GUNLUK_TL_HACIM:
        return True
    gunluk_degisim = son20["Close"].pct_change().abs()
    if (gunluk_degisim >= 0.095).sum() >= 2:
        return True
    gunluk_marj = ((son20["High"] - son20["Low"]) / son20["Low"].replace(0, np.nan)).mean()
    if pd.notna(gunluk_marj) and gunluk_marj > 0.065:
        return True
    return False

def kuresel_ve_kur_bilgisi_al():
    sonuc = {
        "USD/TRY": ("-", 0.0),
        "EUR/TRY": ("-", 0.0),
        "GRAM ALTIN": ("-", 0.0),
        "ONS ALTIN": ("-", 0.0),
        "BRENT": ("-", 0.0),
        "S&P 500": ("-", 0.0),
        "NASDAQ": ("-", 0.0),
        "VIX": ("-", 0.0),
    }
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    bp_map = [
        ("USD/TRY", ["USD", "USDTRY"]),
        ("EUR/TRY", ["EUR", "EURTRY"]),
        ("GRAM ALTIN", ["GA", "GRAM-ALTIN", "XAU"]),
        ("ONS ALTIN", ["ONS", "XAUUSD"]),
        ("BRENT", ["BRENT"]),
    ]
    for etiket, kodlar in bp_map:
        for kod in kodlar:
            try:
                if hasattr(bp, "FX"):
                    df_fx = df_normalize(bp.FX(kod).history(period="5d", interval="1d"))
                    if df_fx is not None and len(df_fx) >= 2:
                        son = float(df_fx["Close"].iloc[-1])
                        onc = float(df_fx["Close"].iloc[-2])
                        deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
                        sonuc[etiket] = (f"{son:,.2f}", round(deg, 2))
                        break
            except Exception:
                continue

    sembol_map = [
        ("USD/TRY", "USDTRY=X"),
        ("EUR/TRY", "EURTRY=X"),
        ("ONS ALTIN", "GC=F"),
        ("BRENT", "BZ=F"),
        ("S&P 500", "%5EGSPC"),
        ("NASDAQ", "%5EIXIC"),
        ("VIX", "%5EVIX"),
    ]
    for etiket, kod in sembol_map:
        if sonuc[etiket][0] != "-":
            continue
        try:
            url = f"https://yahoo.com{kod}?range=5d&interval=1d"
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.ok:
                res = resp.json()["chart"]["result"][0]
                meta = res["meta"]
                closes = [c for c in res["indicators"]["quote"][0]["close"] if c is not None]
                son = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0))
                onc = float(closes[-2]) if len(closes) >= 2 else float(meta.get("previousClose") or son)
                if son > 0:
                    deg = ((son - onc) / onc * 100.0) if onc > 0 else 0.0
                    sonuc[etiket] = (f"{son:,.2f}", round(deg, 2))
        except Exception:
            continue

    try:
        r_fx = requests.get("https://er-api.com", headers=headers, timeout=10)
        if r_fx.ok:
            rates = r_fx.json().get("rates", {})
            try_rate = float(rates.get("TRY", 0))
            eur_rate = float(rates.get("EUR", 0))
            if try_rate > 0 and sonuc["USD/TRY"][0] == "-":
                sonuc["USD/TRY"] = (f"{try_rate:,.2f}", 0.0)
            if try_rate > 0 and eur_rate > 0 and sonuc["EUR/TRY"][0] == "-":
                sonuc["EUR/TRY"] = (f"{(try_rate / eur_rate):,.2f}", 0.0)
    except Exception:
        pass

    try:
        if sonuc["GRAM ALTIN"][0] == "-" and sonuc["ONS ALTIN"][0] != "-" and sonuc["USD/TRY"][0] != "-":
            ons_v = float(sonuc["ONS ALTIN"][0].replace(",", ""))
            usd_v = float(sonuc["USD/TRY"][0].replace(",", ""))
            gram_hesap = (ons_v * usd_v) / 31.1034768
            sonuc["GRAM ALTIN"] = (f"{gram_hesap:,.2f}", sonuc["ONS ALTIN"][1])
        elif sonuc["ONS ALTIN"][0] == "-" and sonuc["GRAM ALTIN"][0] != "-" and sonuc["USD/TRY"][0] != "-":
            g_v = float(sonuc["GRAM ALTIN"][0].replace(",", ""))
            u_v = float(sonuc["USD/TRY"][0].replace(",", ""))
            sonuc["ONS ALTIN"] = (f"{(g_v * 31.1034768 / u_v):,.2f}", sonuc["GRAM ALTIN"][1])
    except Exception:
        pass

    return sonuc

def kap_bildirimleri_al():
    bildirimler = []
    try:
        fn = getattr(bp, "kap_news", None) or getattr(bp, "news", None)
        if callable(fn):
            haberler = fn() or []
            for h in haberler[:40]:
                baslik = str(h.get("title") or h.get("baslik") or "")
                kod = str(h.get("symbol") or h.get("ticker") or h.get("kod") or "").strip().upper()
                if not _kod_gecerli_mi(kod):
                    continue
                if any(k in baslik.lower() for k in ("yeni iş", "sözleşme", "ihale", "sipariş")):
                    tur = "YENİ İŞ İLİŞKİSİ"
                elif any(k in baslik.lower() for k in ("sermaye", "bedelsiz", "bedelli", "temettü")):
                    tur = "SERMAYE / TEMETTÜ"
                elif any(k in baslik.lower() for k in ("geri alım", "pay alım")):
                    tur = "PAY ALIMI"
                else:
                    continue

                oran_str = ""
                m_oran = re.search(r"%\s*(\d+(?:[.,]\d+)?)", baslik)
                if m_oran:
                    oran_str = f"Yıllık Satışa Oranı: %{m_oran.group(1)}"
                elif tur == "YENİ İŞ İLİŞKİSİ":
                    m_tutar = re.search(r"(\d[\d.,]*)\s*(milyon|milyar|tl|usd|eur)", baslik.lower())
                    if m_tutar:
                        _, _, _, hasilat = temel_veri_al(kod)
                        if hasilat and hasilat > 0:
                            sayi = float(m_tutar.group(1).replace(".", "").replace(",", "."))
                            birim = m_tutar.group(2)
                            carpan = 1e9 if "milyar" in birim else (1e6 if "milyon" in birim else 1.0)
                            if "usd" in birim:
                                carpan *= 51.6
                            elif "eur" in birim:
                                carpan *= 55.3
                            hesap_oran = (sayi * carpan / hasilat) * 100.0
                            if 0.1 <= hesap_oran <= 500:
                                oran_str = f"Yıllık Satışa Oranı: ~%{hesap_oran:.1f}"

                bildirimler.append({
                    "sembol": kod,
                    "tur": tur,
                    "baslik": baslik[:95],
                    "oran": oran_str,
                })
                if len(bildirimler) >= 8:
                    break
    except Exception as e:
        print(f"[INFO] KAP akışı pas geçildi: {e}", flush=True)
    return bildirimler
# ==================== TEKNİK İNDİKATÖRLER & KOMPOZİT TEYİT ====================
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
    return round(float(son), 2) if pd.notna(son) else 0.0

def hacim_orani_hesapla(df, periyot=20):
    if "Volume" not in df.columns or len(df) < periyot + 1:
        return 0.0
    ort = df["Volume"].iloc[-(periyot + 1):-1].mean()
    son = df["Volume"].iloc[-1]
    return round(float(son / ort), 2) if (ort and ort > 0) else 0.0

# ==================== 11 STRATEJİ TARAMA MOTORU (%6 PRİM SINIRLI) ====================
def _ema(ser, span):
    return ser.ewm(span=span, adjust=False).mean()

def _hma(ser, length):
    half = max(1, int(length // 2))
    sqrt_l = max(1, int(round(np.sqrt(length))))
    wma_half = ser.rolling(half).apply(lambda x: np.dot(x, np.arange(1, len(x)+1)) / np.arange(1, len(x)+1).sum(), raw=True)
    wma_full = ser.rolling(length).apply(lambda x: np.dot(x, np.arange(1, len(x)+1)) / np.arange(1, len(x)+1).sum(), raw=True)
    diff = 2.0 * wma_half - wma_full
    return diff.rolling(sqrt_l).apply(lambda x: np.dot(x, np.arange(1, len(x)+1)) / np.arange(1, len(x)+1).sum(), raw=True)

def _toma(close, period=2, pct=2.0):
    ema_v = _ema(close, period).to_numpy()
    n = len(ema_v)
    toma = np.copy(ema_v)
    dir_arr = np.ones(n, dtype=int)
    for i in range(1, n):
        fark = ema_v[i] * (pct / 100.0)
        alt = ema_v[i] - fark
        ust = ema_v[i] + fark
        if dir_arr[i-1] == 1:
            if ema_v[i] < toma[i-1]:
                dir_arr[i] = -1
                toma[i] = ust
            else:
                toma[i] = max(alt, toma[i-1])
        else:
            if ema_v[i] > toma[i-1]:
                dir_arr[i] = 1
                toma[i] = alt
            else:
                toma[i] = min(ust, toma[i-1])
    return pd.Series(toma, index=close.index)

def strateji_taramalarini_calistir(df, periyot):
    """
    Tum 11 stratejiyi tek geciste hesaplar.
    Ortak Kural: Yesil mum, Volume > 0 ve %0.5 <= Degisim <= %6.0 (tavan/sismis hisse korumasi).
    """
    bulunanlar = []
    if df is None or len(df) < 55:
        return bulunanlar
    try:
        high = df["High"].astype(float)
        low = df["Low"].astype(float)
        close = df["Close"].astype(float)
        open_p = df["Open"].astype(float)
        vol = df["Volume"].astype(float)

        if float(vol.iloc[-1]) <= 0.0:
            return bulunanlar

        fiyat = float(close.iloc[-1])
        onceki = float(close.iloc[-2])
        degisim = ((fiyat - onceki) / onceki * 100.0) if onceki > 0 else 0.0

        # %6 prim tavani ve pozitif kapanis korumasi
        if fiyat <= float(open_p.iloc[-1]) or not (0.5 <= degisim <= 6.0):
            return bulunanlar

        ort20_v = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else 0.0
        ort100_v = float(vol.iloc[-101:-1].mean()) if len(vol) >= 101 else ort20_v
        hacim_kat = (float(vol.iloc[-1]) / ort20_v) if ort20_v > 0 else 1.0

        # Ortak Indikatorler
        ema9 = _ema(close, 9)
        ema20 = _ema(close, 20)
        ema21 = _ema(close, 21)
        ema50 = _ema(close, 50)
        ema100 = _ema(close, 100)
        ema200 = _ema(close, 200)

        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        rsi_ser = (100.0 - (100.0 / (1.0 + (gain / loss.replace(0, np.nan))))).fillna(50.0)
        rsi_0, rsi_1 = float(rsi_ser.iloc[-1]), float(rsi_ser.iloc[-2])

        tp = (high + low + close) / 3.0
        rmf = tp * vol
        pos_mf = rmf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
        neg_mf = rmf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
        mfi_ser = (100.0 - (100.0 / (1.0 + (pos_mf / neg_mf.replace(0, np.nan))))).fillna(50.0)
        mfi_0, mfi_1 = float(mfi_ser.iloc[-1]), float(mfi_ser.iloc[-2])

        macd_line = _ema(close, 12) - _ema(close, 26)
        macd_sig = _ema(macd_line, 9)
        macd_ok = float(macd_line.iloc[-1]) > float(macd_sig.iloc[-1])

        mf_mult = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
        cmf_val = float((mf_mult.fillna(0.0) * vol).rolling(20).sum().iloc[-1] / vol.rolling(20).sum().replace(0, np.nan).iloc[-1])

        tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
        up_m, dn_m = high.diff(), -low.diff()
        p_dm = up_m.where((up_m > dn_m) & (up_m > 0), 0.0)
        m_dm = dn_m.where((dn_m > up_m) & (dn_m > 0), 0.0)
        p_di = 100.0 * (p_dm.ewm(alpha=1/14, adjust=False).mean() / atr14.replace(0, np.nan))
        m_di = 100.0 * (m_dm.ewm(alpha=1/14, adjust=False).mean() / atr14.replace(0, np.nan))
        dx = 100.0 * ((p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan))
        adx_val = float(dx.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
        di_0 = float(p_di.iloc[-1]) > float(m_di.iloc[-1])
        di_1 = float(p_di.iloc[-2]) > float(m_di.iloc[-2])

        # Supertrend (10,3)
        atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
        hl2 = (high + low) / 2.0
        upper = (hl2 + 3.0 * atr10).to_numpy()
        lower = (hl2 - 3.0 * atr10).to_numpy()
        c_arr = close.to_numpy()
        n = len(c_arr)
        f_up, f_lo, st_dir = np.copy(upper), np.copy(lower), np.ones(n, dtype=int)
        for i in range(1, n):
            f_up[i] = upper[i] if (upper[i] < f_up[i-1] or c_arr[i-1] > f_up[i-1]) else f_up[i-1]
            f_lo[i] = lower[i] if (lower[i] > f_lo[i-1] or c_arr[i-1] < f_lo[i-1]) else f_lo[i-1]
            st_dir[i] = (-1 if c_arr[i] < f_lo[i] else 1) if st_dir[i-1] == 1 else (1 if c_arr[i] > f_up[i] else -1)
        st_0, st_1 = (st_dir[-1] == 1), (st_dir[-2] == 1)

        tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2.0
        kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2.0
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2.0).shift(26)
        ich_0 = float(tenkan.iloc[-1]) > float(kijun.iloc[-1])
        ich_1 = float(tenkan.iloc[-2]) > float(kijun.iloc[-2])
        bulut_ustu = fiyat > max(float(senkou_a.iloc[-1] or 0), float(senkou_b.iloc[-1] or 0))

        hma20 = _hma(close, 20)
        toma2 = _toma(close, 2, 2.0)
        hull_toma_ok = (fiyat > float(hma20.iloc[-1])) and (fiyat > float(toma2.iloc[-1]))

        detay = {"fiyat": round(fiyat, 2), "degisim": round(degisim, 2), "hacim": round(hacim_kat, 2), "rsi": round(rsi_0, 1)}

        # 1. TREND RADAR (Sahmeran)
        if st_0 and di_0 and mfi_0 > 55 and ich_0 and rsi_0 > 55 and not (st_1 and di_1 and mfi_1 > 55 and ich_1 and rsi_1 > 55):
            bulunanlar.append(("TREND RADAR", detay))

        # 2. HACİMLİ TREND BAŞLANGICI (Vira Bismillah)
        if fiyat > float(ema20.iloc[-1]) and st_0 and (ort100_v > 0 and float(vol.iloc[-1]) > ort100_v) and cmf_val > 0 and float(close.iloc[-2]) <= float(ema20.iloc[-2]):
            bulunanlar.append(("HACİMLİ TREND BAŞLANGICI", detay))

        # 3. DÜŞEN TREND KIRILIMI (Duseni Kiran)
        cci = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True))
        son20_max = float(high.iloc[-21:-1].max())
        if fiyat > son20_max and float(close.iloc[-2]) <= son20_max and float(cci.iloc[-1]) > 50 and rsi_0 > 50:
            bulunanlar.append(("DÜŞEN TREND KIRILIMI", detay))

        # 4. DİNAMİK TREND TAKİP (41 Burada)
        st_k = ((rsi_ser - rsi_ser.rolling(14).min()) / (rsi_ser.rolling(14).max() - rsi_ser.rolling(14).min()).replace(0, np.nan)) * 100.0
        if float(ema20.iloc[-1]) > float(ema50.iloc[-1]) and (45 <= rsi_0 <= 65) and float(st_k.iloc[-1]) > float(st_k.iloc[-2]) and hull_toma_ok:
            bulunanlar.append(("DİNAMİK TREND TAKİP", detay))

        # 5. SEANS İÇİ MOMENTUM (Day Trade - 1h)
        if periyot == "1h" and hacim_kat > 1.4 and float(ema9.iloc[-1]) > float(ema21.iloc[-1]) and (50 <= rsi_0 <= 68) and mfi_0 > 50 and macd_ok:
            bulunanlar.append(("SEANS İÇİ MOMENTUM", detay))

        # 6. YÜKSEK HACİMLİ RALLİ (Frida Kahlo - 1h/4h)
        if periyot in ("1h", "4h") and hacim_kat > 1.8 and float(ema50.iloc[-1]) > float(ema100.iloc[-1]) and macd_ok and mfi_0 > 50 and (55 <= rsi_0 <= 68):
            bulunanlar.append(("YÜKSEK HACİMLİ RALLİ", detay))

        # 7. AŞIRI SATIM DİP TEPKİSİ (RSI Dip - 1d)
        if periyot == "1d" and (30 <= rsi_0 <= 42) and rsi_0 > rsi_1 and hacim_kat >= 0.9 and adx_val > 14:
            bulunanlar.append(("AŞIRI SATIM DİP TEPKİSİ", detay))

        # 8. RSI POZİTİF UYUMSUZLUK (4h/1d)
        if periyot in ("4h", "1d") and float(low.iloc[-1]) <= float(low.iloc[-15:-2].min()) * 1.01 and rsi_0 > float(rsi_ser.iloc[-15:-2].min()) + 3.0:
            bulunanlar.append(("RSI POZİTİF UYUMSUZLUK", detay))

        # 9. ZİRVE KIRILIM ADAYI 52H (1d)
        if periyot == "1d" and len(high) >= 200:
            zirve_52h = float(high.iloc[-252:].max())
            if zirve_52h * 0.95 <= fiyat <= zirve_52h:
                bulunanlar.append(("ZİRVE KIRILIM ADAYI (52H)", detay))

        # 10. ALTIN KESİŞİM & EMA21 (Komando)
        if float(ema50.iloc[-1]) > float(ema200.iloc[-1]) and fiyat > float(ema21.iloc[-1]) and float(close.iloc[-2]) <= float(ema21.iloc[-2]) and macd_ok and rsi_0 > 50:
            bulunanlar.append(("ALTIN KESİŞİM & EMA21", detay))

        # 11. ULTRA KOMPOZİT SKOR (MasterXX)
        if hacim_kat > 1.8 and float(ema9.iloc[-1]) > float(ema21.iloc[-1]) > float(ema50.iloc[-1]) and hull_toma_ok and adx_val > 20 and cmf_val > 0.1 and rsi_0 > 55 and mfi_0 > 55 and macd_ok and bulut_ustu:
            bulunanlar.append(("ULTRA KOMPOZİT SKOR", detay))

    except Exception:
        pass
    return bulunanlar

def xu100_kompozit_kontrol(df, periyot="1d", df_xu100=None):
    try:
        if df is None or len(df) < 35:
            return False, ""
        pozitif_uyumsuzluk = False
        sub = df.tail(35)
        lows = sub["Low"].to_numpy(dtype=float)
        rsi_vals = rsi_serisi_hesapla(sub["Close"], 14).to_numpy(dtype=float)
        dip_noktalar = argrelextrema(lows, np.less_equal, order=3)[0]
        if len(dip_noktalar) >= 2:
            d1, d2 = int(dip_noktalar[-2]), int(dip_noktalar[-1])
            if (d2 - d1) >= 5 and d2 >= len(sub) - 8:
                if lows[d2] <= lows[d1] * 1.005 and rsi_vals[d2] > rsi_vals[d1] + 2.5:
                    pozitif_uyumsuzluk = True

        kompozit_guclu = False
        if df_xu100 is not None and len(df_xu100) >= 25:
            ortak = pd.DataFrame({
                "hisse": df["Close"],
                "xu": df_xu100["Close"]
            }).dropna()
            if len(ortak) >= 25:
                rs_seri = ortak["hisse"] / ortak["xu"]
                rs_ema21 = rs_seri.ewm(span=21, adjust=False).mean()
                if float(rs_seri.iloc[-1]) > float(rs_ema21.iloc[-1]) and float(rs_seri.iloc[-1]) > float(rs_seri.iloc[-5]):
                    kompozit_guclu = True

        notlar = []
        if kompozit_guclu:
            notlar.append("XU100 Kompozit Güçlü")
        if pozitif_uyumsuzluk:
            notlar.append("Pozitif Uyumsuzluk")

        if notlar:
            return True, " + ".join(notlar)
        return False, ""
    except Exception:
        return False, ""

def yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot="1d"):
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

    hedef_pct = odul / fiyat
    min_hedef = PERIYOT_MIN_HEDEF_PCT.get(periyot, 0.060)
    if hedef_pct < min_hedef:
        return False, None, None

    rr = round(odul / risk, 2)
    return rr >= MIN_RR_ORANI, yon, rr

def sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani, sembol=""):
    if sembol not in ENDEKSLER and MIN_HACIM_ORANI > 0:
        if hacim_orani < MIN_HACIM_ORANI:
            return False, ""
    if boyun <= 0 or df is None or len(df) < 2:
        return False, ""
    son_acilis = float(df["Open"].iloc[-1])
    son_kapanis = float(df["Close"].iloc[-1])
    if yon == "YUKARI":
        if son_kapanis <= son_acilis:
            return False, ""
        alt_sinir = boyun * (1.0 - KIRILIM_ALT_YAKINLIK_PCT)
        ust_sinir = boyun * (1.0 + KIRILIM_UST_TOLERANS_PCT)
        if not (alt_sinir <= fiyat <= ust_sinir):
            return False, ""
        durum_etiket = "KIRILIMA ÇOK YAKIN" if fiyat < boyun else "TAM KIRILIM ANINDA"
        return True, durum_etiket
    elif yon == "ASAGI":
        if son_kapanis >= son_acilis:
            return False, ""
        ust_sinir = boyun * (1.0 + KIRILIM_ALT_YAKINLIK_PCT)
        alt_sinir = boyun * (1.0 - KIRILIM_UST_TOLERANS_PCT)
        if not (alt_sinir <= fiyat <= ust_sinir):
            return False, ""
        durum_etiket = "KIRILIMA ÇOK YAKIN" if fiyat > boyun else "TAM KIRILIM ANINDA"
        return True, durum_etiket
    return False, ""
# ==================== ORİJİNAL 8 FORMASYON TESPİTİ ====================
def formasyon_bul(df, periyot="1d"):
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.030)
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in df.index]
    n = len(df)
    if n < 50:
        return None
    fiyat = float(close[-1])
    order = 5
    tepe_idx = argrelextrema(high, np.greater_equal, order=order)[0]
    dip_idx = argrelextrema(low, np.less_equal, order=order)[0]
    if len(tepe_idx) < 2 or len(dip_idx) < 2:
        return None

    # 1. İkili Dip
    if len(dip_idx) >= 2:
        d1, d2 = int(dip_idx[-2]), int(dip_idx[-1])
        v1, v2 = float(low[d1]), float(low[d2])
        ara_tepeler = [int(t) for t in tepe_idx if d1 < t < d2]
        if ara_tepeler and 8 <= (d2 - d1) <= 85:
            t_mid = max(ara_tepeler, key=lambda x: high[x])
            boyun = float(high[t_mid])
            fark_pct = abs(v1 - v2) / max(v1, v2)
            if fark_pct <= 0.045 and boyun * 0.992 <= fiyat <= boyun * 1.012:
                yukseklik = max(boyun - min(v1, v2), fiyat * 0.055)
                hedef = round(boyun + yukseklik, 2)
                stop = round(max(min(v1, v2) * 0.985, fiyat * (1.0 - max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[d1], v1), (idx_str[t_mid], boyun), (idx_str[d2], v2)],
                        [(idx_str[t_mid], boyun), (idx_str[-1], boyun)],
                    ]
                    return ("İkili Dip", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 2. İkili Tepe
    if len(tepe_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        v1, v2 = float(high[t1]), float(high[t2])
        ara_dipler = [int(d) for d in dip_idx if t1 < d < t2]
        if ara_dipler and 8 <= (t2 - t1) <= 85:
            d_mid = min(ara_dipler, key=lambda x: low[x])
            boyun = float(low[d_mid])
            fark_pct = abs(v1 - v2) / max(v1, v2)
            if fark_pct <= 0.045 and boyun * 0.988 <= fiyat <= boyun * 1.008:
                yukseklik = max(max(v1, v2) - boyun, fiyat * 0.055)
                hedef = round(boyun - yukseklik, 2)
                stop = round(min(max(v1, v2) * 1.015, fiyat * (1.0 + max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[t1], v1), (idx_str[d_mid], boyun), (idx_str[t2], v2)],
                        [(idx_str[d_mid], boyun), (idx_str[-1], boyun)],
                    ]
                    return ("İkili Tepe", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 3. TOBO
    if len(dip_idx) >= 3:
        s1, bas, s2 = int(dip_idx[-3]), int(dip_idx[-2]), int(dip_idx[-1])
        v_s1, v_bas, v_s2 = float(low[s1]), float(low[bas]), float(low[s2])
        t_sol = [int(t) for t in tepe_idx if s1 < t < bas]
        t_sag = [int(t) for t in tepe_idx if bas < t < s2]
        if t_sol and t_sag and (s2 - s1) <= 100:
            p1, p2 = max(t_sol, key=lambda x: high[x]), max(t_sag, key=lambda x: high[x])
            boyun = (float(high[p1]) + float(high[p2])) / 2.0
            if (
                v_bas < v_s1 * 0.96
                and v_bas < v_s2 * 0.96
                and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12
                and boyun * 0.992 <= fiyat <= boyun * 1.012
            ):
                yukseklik = max(boyun - v_bas, fiyat * 0.055)
                hedef = round(boyun + yukseklik, 2)
                stop = round(max(min(v_s1, v_s2) * 0.98, fiyat * (1.0 - max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)],
                        [(idx_str[p1], float(high[p1])), (idx_str[p2], float(high[p2]))],
                    ]
                    return ("TOBO", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 4. OBO
    if len(tepe_idx) >= 3:
        s1, bas, s2 = int(tepe_idx[-3]), int(tepe_idx[-2]), int(tepe_idx[-1])
        v_s1, v_bas, v_s2 = float(high[s1]), float(high[bas]), float(high[s2])
        d_sol = [int(d) for d in dip_idx if s1 < d < bas]
        d_sag = [int(d) for d in dip_idx if bas < d < s2]
        if d_sol and d_sag and (s2 - s1) <= 100:
            k1, k2 = min(d_sol, key=lambda x: low[x]), min(d_sag, key=lambda x: low[x])
            boyun = (float(low[k1]) + float(low[k2])) / 2.0
            if (
                v_bas > v_s1 * 1.04
                and v_bas > v_s2 * 1.04
                and abs(v_s1 - v_s2) / max(v_s1, v_s2) <= 0.12
                and boyun * 0.988 <= fiyat <= boyun * 1.008
            ):
                yukseklik = max(v_bas - boyun, fiyat * 0.055)
                hedef = round(boyun - yukseklik, 2)
                stop = round(min(max(v_s1, v_s2) * 1.02, fiyat * (1.0 + max_stop_pct)), 2)
                ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                if ok:
                    cizgiler = [
                        [(idx_str[s1], v_s1), (idx_str[bas], v_bas), (idx_str[s2], v_s2)],
                        [(idx_str[k1], float(low[k1])), (idx_str[k2], float(low[k2]))],
                    ]
                    return ("OBO", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 5. Fincan Kulp (YUKARI)
    if n >= 70:
        pencere = min(n, 110)
        sub_h, sub_l = high[-pencere:], low[-pencere:]
        kulp_bar = min(18, max(5, pencere // 7))
        govde_h, govde_l = sub_h[:-kulp_bar], sub_l[:-kulp_bar]
        kulp_h, kulp_l = sub_h[-kulp_bar:], sub_l[-kulp_bar:]
        if len(govde_h) >= 40:
            sol_idx = int(np.argmax(govde_h[: len(govde_h) // 2]))
            sag_offset = len(govde_h) // 2
            sag_idx = int(np.argmax(govde_h[sag_offset:])) + sag_offset
            sol_dudak, sag_dudak = float(govde_h[sol_idx]), float(govde_h[sag_idx])
            boyun = (sol_dudak + sag_dudak) / 2.0
            dip_bas, dip_son = min(sol_idx, sag_idx), max(sol_idx, sag_idx)
            if dip_son - dip_bas >= 15:
                fincan_dip = float(np.min(govde_l[dip_bas : dip_son + 1]))
                kulp_dip, kulp_tepe = float(np.min(kulp_l)), float(np.max(kulp_h))
                dudak_fark = abs(sol_dudak - sag_dudak) / max(boyun, 1e-9)
                derinlik = (boyun - fincan_dip) / max(boyun, 1e-9)
                kulp_derinlik = (kulp_tepe - kulp_dip) / max(boyun, 1e-9)
                if (
                    dudak_fark <= 0.05
                    and 0.10 <= derinlik <= 0.45
                    and 0.02 <= kulp_derinlik <= min(derinlik * 0.55, 0.15)
                    and kulp_dip > fincan_dip * 1.03
                    and boyun * 0.994 <= fiyat <= boyun * 1.012
                ):
                    yukseklik = max(boyun - fincan_dip, fiyat * 0.055)
                    hedef = round(boyun + yukseklik, 2)
                    stop = round(max(kulp_dip * 0.98, fiyat * (1.0 - max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        abs_sol = n - pencere + sol_idx
                        abs_dip = n - pencere + dip_bas + int(np.argmin(govde_l[dip_bas : dip_son + 1]))
                        abs_sag = n - pencere + sag_idx
                        cizgiler = [
                            [(idx_str[abs_sol], sol_dudak), (idx_str[abs_dip], fincan_dip), (idx_str[abs_sag], sag_dudak)],
                            [(idx_str[abs_sol], boyun), (idx_str[-1], boyun)],
                        ]
                        return ("Fincan Kulp", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 6. Ters Fincan Kulp (ASAGI)
    if n >= 70:
        pencere = min(n, 110)
        sub_h, sub_l = high[-pencere:], low[-pencere:]
        kulp_bar = min(18, max(5, pencere // 7))
        govde_h, govde_l = sub_h[:-kulp_bar], sub_l[:-kulp_bar]
        kulp_h, kulp_l = sub_h[-kulp_bar:], sub_l[-kulp_bar:]
        if len(govde_l) >= 40:
            sol_idx = int(np.argmin(govde_l[: len(govde_l) // 2]))
            sag_offset = len(govde_l) // 2
            sag_idx = int(np.argmin(govde_l[sag_offset:])) + sag_offset
            sol_taban, sag_taban = float(govde_l[sol_idx]), float(govde_l[sag_idx])
            boyun = (sol_taban + sag_taban) / 2.0
            tepe_bas, tepe_son = min(sol_idx, sag_idx), max(sol_idx, sag_idx)
            if tepe_son - tepe_bas >= 15:
                fincan_tepe = float(np.max(govde_h[tepe_bas : tepe_son + 1]))
                kulp_tepe, kulp_dip = float(np.max(kulp_h)), float(np.min(kulp_l))
                taban_fark = abs(sol_taban - sag_taban) / max(boyun, 1e-9)
                yukseklik_pct = (fincan_tepe - boyun) / max(boyun, 1e-9)
                kulp_yukseklik_pct = (kulp_tepe - kulp_dip) / max(boyun, 1e-9)
                if (
                    taban_fark <= 0.05
                    and 0.10 <= yukseklik_pct <= 0.45
                    and 0.02 <= kulp_yukseklik_pct <= min(yukseklik_pct * 0.55, 0.15)
                    and kulp_tepe < fincan_tepe * 0.97
                    and boyun * 0.988 <= fiyat <= boyun * 1.006
                ):
                    yukseklik = max(fincan_tepe - boyun, fiyat * 0.055)
                    hedef = round(boyun - yukseklik, 2)
                    stop = round(min(kulp_tepe * 1.02, fiyat * (1.0 + max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        abs_sol = n - pencere + sol_idx
                        abs_tepe = n - pencere + tepe_bas + int(np.argmax(govde_h[tepe_bas : tepe_son + 1]))
                        abs_sag = n - pencere + sag_idx
                        cizgiler = [
                            [(idx_str[abs_sol], sol_taban), (idx_str[abs_tepe], fincan_tepe), (idx_str[abs_sag], sag_taban)],
                            [(idx_str[abs_sol], boyun), (idx_str[-1], boyun)],
                        ]
                        return ("Ters Fincan Kulp", round(boyun, 2), hedef, stop, cizgiler, yon)

    # 7. Üçgen ve Kama Formasyonları
    if len(tepe_idx) >= 2 and len(dip_idx) >= 2:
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
                    form_ad, boyun_seviye, yon_aday = "Yükselen Üçgen", ust_guncel, "YUKARI"
                elif alt_yatay and ust_egim < 0 and alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                    form_ad, boyun_seviye, yon_aday = "Alçalan Üçgen", alt_guncel, "ASAGI"
                elif ust_egim < 0 and alt_egim > 0:
                    if ust_guncel * 0.994 <= fiyat <= ust_guncel * 1.012:
                        form_ad, boyun_seviye, yon_aday = "Simetrik Üçgen", ust_guncel, "YUKARI"
                    elif alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                        form_ad, boyun_seviye, yon_aday = "Simetrik Üçgen", alt_guncel, "ASAGI"
                elif ust_egim < 0 and alt_egim < 0 and abs(ust_egim) > abs(alt_egim) * 1.15:
                    if ust_guncel * 0.994 <= fiyat <= ust_guncel * 1.012:
                        form_ad, boyun_seviye, yon_aday = "Alçalan Kama", ust_guncel, "YUKARI"
                elif ust_egim > 0 and alt_egim > 0 and alt_egim > ust_egim * 1.15:
                    if alt_guncel * 0.988 <= fiyat <= alt_guncel * 1.006:
                        form_ad, boyun_seviye, yon_aday = "Yükselen Kama", alt_guncel, "ASAGI"
                if form_ad and boyun_seviye:
                    yukseklik = max(genislik_bas * 0.85, fiyat * 0.055)
                    if yon_aday == "YUKARI":
                        hedef = round(boyun_seviye + yukseklik, 2)
                        stop = round(max(min(ld2, alt_guncel) * 0.985, fiyat * (1.0 - max_stop_pct)), 2)
                    else:
                        hedef = round(boyun_seviye - yukseklik, 2)
                        stop = round(min(max(ht2, ust_guncel) * 1.015, fiyat * (1.0 + max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        cizgiler = [
                            [(idx_str[t1], ht1), (idx_str[-1], round(ust_guncel, 2))],
                            [(idx_str[d1], ld1), (idx_str[-1], round(alt_guncel, 2))],
                        ]
                        return (form_ad, round(boyun_seviye, 2), hedef, stop, cizgiler, yon)

    # 8. Düşen Trend Kırılımı (YUKARI)
    if len(tepe_idx) >= 2:
        t1, t2 = int(tepe_idx[-2]), int(tepe_idx[-1])
        ht1, ht2 = float(high[t1]), float(high[t2])
        if 8 <= (t2 - t1) <= 95 and ht1 > ht2 * 1.03 and t2 < (n - 2):
            egim = (ht2 - ht1) / float(t2 - t1)
            ihlal_var = False
            for k in range(t1 + 1, t2):
                cizgi_k = ht1 + egim * (k - t1)
                if float(close[k]) > cizgi_k * 1.008:
                    ihlal_var = True
                    break
            if not ihlal_var:
                kirilim_seviye = ht1 + egim * ((n - 1) - t1)
                if kirilim_seviye > 0 and kirilim_seviye * 0.994 <= fiyat <= kirilim_seviye * 1.012:
                    ara_dipler = [float(low[d]) for d in dip_idx if t1 <= d < n]
                    son_dip = min(ara_dipler) if ara_dipler else float(np.min(low[t1:]))
                    hedef = round(max(ht1, kirilim_seviye + (ht1 - son_dip) * 0.65), 2)
                    stop = round(max(son_dip * 0.98, fiyat * (1.0 - max_stop_pct)), 2)
                    ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop)
                    if ok:
                        cizgiler = [
                            [(idx_str[t1], ht1), (idx_str[-1], round(kirilim_seviye, 2))],
                        ]
                        return ("Düşen Trend Kırılımı", round(kirilim_seviye, 2), hedef, stop, cizgiler, yon)
    return None

# ==================== ORİJİNAL FİBONACCİ SİNYAL TESPİTİ ====================
def fib_sinyal_bul(df, pencere=80, periyot="1d"):
    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.030)
    if df is None or len(df) < pencere:
        return None
    sub = df.tail(pencere)
    high = sub["High"].to_numpy(dtype=float)
    low = sub["Low"].to_numpy(dtype=float)
    close = sub["Close"].to_numpy(dtype=float)
    idx_str = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in sub.index]
    fiyat = float(close[-1])
    onceki_fiyat = float(close[-2])

    # SENARYO 0: FİBO AYNA (-21.4 / -38.2) DİP DÖNÜŞÜ
    if len(sub) >= 35:
        ana_sub = sub.iloc[:-12]
        a_high = ana_sub["High"].to_numpy(dtype=float)
        a_low = ana_sub["Low"].to_numpy(dtype=float)
        i_tepe = int(np.argmax(a_high))
        i_dip0 = int(np.argmin(a_low))
        if i_tepe < i_dip0:
            seviye_100 = float(a_high[i_tepe])
            seviye_0 = float(a_low[i_dip0])
            dalga_boyu = seviye_100 - seviye_0
            if dalga_boyu > 0:
                ayna_214 = seviye_0 - dalga_boyu * 0.214
                ayna_382 = seviye_0 - dalga_boyu * 0.382
                hedef_382 = seviye_0 + dalga_boyu * 0.382
                hedef_618 = seviye_0 + dalga_boyu * 0.618
                son_dip = float(np.min(low[-12:]))
                if ayna_382 * 0.985 <= son_dip <= ayna_214 * 1.015:
                    tetik_seviye = ayna_214 if fiyat < seviye_0 else seviye_0
                    if tetik_seviye * 0.992 <= fiyat <= tetik_seviye * 1.020 and fiyat > onceki_fiyat:
                        hedef = round(hedef_382 if hedef_382 > fiyat * 1.055 else hedef_618, 2)
                        stop = round(max(son_dip * 0.985, fiyat * (1.0 - max_stop_pct)), 2)
                        ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
                        if ok:
                            cizgiler = [
                                [(idx_str[i_tepe], seviye_100), (idx_str[i_dip0], seviye_0)],
                                [(idx_str[i_dip0], seviye_0), (idx_str[-1], seviye_0)],
                                [(idx_str[-6], ayna_214), (idx_str[-1], ayna_214)],
                            ]
                            return ("Fib Ayna (-21.4) AL", round(tetik_seviye, 2), hedef, stop, cizgiler, yon)

    i_hi = int(np.argmax(high))
    i_lo = int(np.argmin(low))

    # SENARYO A: Düşüş Bacağına Çekilen Fib -> Dip Bölgesi Dönüşü (+21.4 -> 38.2 / 61.8)
    if i_hi < i_lo:
        hi_val = float(high[i_hi])
        lo_val = float(low[i_lo])
        fark = hi_val - lo_val
        if fark <= 0:
            return None
        tetik_0214 = lo_val + fark * 0.214
        hedef_0382 = lo_val + fark * 0.382
        hedef_0618 = lo_val + fark * 0.618
        if float(np.min(low[-12:])) <= lo_val * 1.025 and tetik_0214 * 0.994 <= fiyat <= tetik_0214 * 1.012:
            hedef = round(hedef_0382 if hedef_0382 > fiyat * 1.055 else hedef_0618, 2)
            stop = round(max(lo_val * 0.975, fiyat * (1.0 - max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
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

        if fib_0618 * 0.985 <= float(np.min(low[-6:])) <= fib_0500 * 1.015 and fib_0500 * 0.994 <= fiyat <= fib_0500 * 1.012:
            hedef = round(hi_val, 2)
            stop = round(max(fib_0618 * 0.975, fiyat * (1.0 - max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[-6], fib_0500), (idx_str[-1], fib_0500)],
                ]
                return ("Fib Golden Zone AL", round(fib_0500, 2), hedef, stop, cizgiler, yon)

        if float(np.max(high[-12:])) >= hi_val * 0.98 and fib_0382 * 0.988 <= fiyat <= fib_0382 * 1.006:
            hedef = round(hi_val - fark * 0.786, 2)
            stop = round(min(hi_val * 1.02, fiyat * (1.0 + max_stop_pct)), 2)
            ok, yon, _ = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
            if ok:
                cizgiler = [
                    [(idx_str[i_lo], lo_val), (idx_str[i_hi], hi_val)],
                    [(idx_str[-6], fib_0382), (idx_str[-1], fib_0382)],
                ]
                return ("Fib Tepe Reddi SAT", round(fib_0382, 2), hedef, stop, cizgiler, yon)

    return None

# ==================== ORİJİNAL KOYU TERMİNAL + MSNGR SİNYAL KARTI GRAFİK ====================
def grafik_ciz(df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon, durum_etiket, rr, rsi, hacim_orani, skor=7, fk_str="-", pddd_str="-"):
    dosya = f"grafik_{sembol}_{periyot}.png"
    etiket = PERIYOT_ETIKET.get(periyot, periyot)
    stop_yuzde_bilgi = int(round(PERIYOT_MAX_STOP.get(periyot, 0.030) * 100))
    hacim_var = bool("Volume" in df.columns and float(df["Volume"].fillna(0).sum()) > 0.0)
    fiyat = float(df["Close"].iloc[-1])
    onceki = float(df["Close"].iloc[-2]) if len(df) >= 2 else fiyat
    degisim_pct = ((fiyat - onceki) / onceki * 100.0) if onceki > 0 else 0.0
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
            xlim=(-1, len(df) + 5),
            figsize=(14.2, 7.4),
            returnfig=True,
            **alines_kwargs,
        )
        fig_mpf.patch.set_facecolor(bg_ana)
        for ax_sub in axes:
            pos = ax_sub.get_position()
            ax_sub.set_position([0.065, pos.y0, 0.625, pos.height])
            ax_sub.set_xlim(-1, len(df) + 7)
        ax_rsi = axes[-2] if hacim_var else axes[-1]
        ax_rsi.axhline(70, color="#ef4444", linestyle=":", linewidth=0.8, alpha=0.7)
        ax_rsi.axhline(30, color="#22c55e", linestyle=":", linewidth=0.8, alpha=0.7)
        ax_rsi.set_ylim(10, 90)
        ax_rsi.text(0.01, 0.82, f"RSI(14): {rsi}", transform=ax_rsi.transAxes, color="#ffffff", fontsize=8, fontweight="bold")
        fig_mpf.text(0.055, 0.945, f"{sembol}  |  {etiket}  |  {formasyon_ad} ({yon}) • {durum_etiket}", color="#ffffff", fontsize=10.5, fontweight="bold")
        fig_mpf.text(0.675, 0.945, "[1 SAAT / 4 SAAT / GÜNLÜK] MSNGR BOT", color="#ffffff", fontsize=9.2, fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor="#38bdf8"))
        fig_mpf.text(0.37, 0.52, "MSNGR", fontsize=95, fontweight="bold", color="#ffffff", alpha=0.055, ha="center", va="center", rotation=22)
        ax_card = fig_mpf.add_axes([0.72, 0.08, 0.255, 0.82])
        ax_card.set_facecolor(bg_kart)
        ax_card.set_xticks([])
        ax_card.set_yticks([])
        for spine in ax_card.spines.values():
            spine.set_edgecolor(border_renk)
            spine.set_linewidth(1.2)
        ax_card.text(0.06, 0.945, "((•)) MSNGR SİNYAL KARTI", color="#ffffff", fontsize=10.5, fontweight="bold", ha="left", va="center")
        skor_bg = "#15803d" if skor >= 8 else ("#b45309" if skor >= 6 else "#475569")
        ax_card.text(0.94, 0.945, f" ★ {skor}/10 ", color="#ffffff", fontsize=9.0, fontweight="bold", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.25", facecolor=skor_bg, edgecolor="none"))
        hero_box = patches.FancyBboxPatch((0.05, 0.81), 0.90, 0.095, boxstyle="round,pad=0.01", facecolor=bg_kutu, edgecolor=border_renk, linewidth=1.0)
        ax_card.add_patch(hero_box)
        ax_card.text(0.09, 0.858, f"{fiyat:.2f} TL", color="#ffffff", fontsize=16, fontweight="bold", ha="left", va="center")
        deg_bg = "#16a34a" if degisim_pct >= 0 else "#dc2626"
        deg_ok = "▲" if degisim_pct >= 0 else "▼"
        ax_card.text(0.91, 0.858, f" %{degisim_pct:+.2f} {deg_ok} ", color="#ffffff", fontsize=9.5, fontweight="bold", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.32", facecolor=deg_bg, edgecolor="none"))
        durum_bg = "#16a34a" if "TAM KIRILIM" in durum_etiket else "#d97706"
        ax_card.text(0.06, 0.755, "Durum:", color="#cbd5e1", fontsize=9.0, ha="left", va="center")
        ax_card.text(0.24, 0.755, f" ● {durum_etiket} ", color="#ffffff", fontsize=7.8, fontweight="bold", ha="left", va="center", bbox=dict(boxstyle="round,pad=0.28", facecolor=durum_bg, edgecolor="none"))
        ax_card.text(0.06, 0.70, "Formasyon:", color="#cbd5e1", fontsize=9.0, ha="left", va="center")
        ax_card.text(0.34, 0.70, f"{formasyon_ad} ({yon})", color="#38bdf8", fontsize=9.0, fontweight="bold", ha="left", va="center")
        bar_y = 0.585
        ax_card.plot([0.07, 0.93], [bar_y, bar_y], color="#334155", linewidth=5.0, solid_capstyle="round")
        aralik = abs(hedef - stop) if abs(hedef - stop) > 1e-6 else 1.0
        oran = np.clip(abs(fiyat - stop) / aralik, 0.05, 0.95)
        fiyat_x = 0.07 + oran * 0.86
        ax_card.plot([0.07, fiyat_x], [bar_y, bar_y], color="#22c55e", linewidth=5.0, solid_capstyle="round")
        ax_card.plot(fiyat_x, bar_y, marker="o", markersize=8, color="#ffffff", markeredgecolor="#22c55e", markeredgewidth=2)
        ax_card.text(fiyat_x, bar_y + 0.035, f"Giriş: {fiyat:.2f}", color="#ffffff", fontsize=8.8, fontweight="bold", ha="center")
        ax_card.text(0.07, bar_y - 0.04, f"Stop: {stop:.2f}", color="#ef4444", fontsize=8.5, fontweight="bold", ha="left")
        ax_card.text(0.93, bar_y - 0.04, f"Hedef: {hedef:.2f}", color="#22c55e", fontsize=8.5, fontweight="bold", ha="right")
        hedef_pct = ((hedef - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
        stop_pct = ((stop - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
        seviyeler = [
            ("Kırılım Eşiği:", f"{boyun:.2f} TL", "#ffffff", 0.475),
            ("1. Hedef (İz Süren):", f"{hedef:.2f} TL (%{hedef_pct:+.2f})", "#22c55e", 0.420),
            (f"Stop (Max %{stop_yuzde_bilgi}):", f"{stop:.2f} TL (%{stop_pct:+.2f})", "#ef4444", 0.365),
        ]
        for lbl, val, clr, yp in seviyeler:
            ax_card.text(0.06, yp, lbl, color="#cbd5e1", fontsize=9.0, ha="left", va="center")
            ax_card.text(0.94, yp, val, color=clr, fontsize=9.0, fontweight="bold", ha="right", va="center")
            ax_card.plot([0.06, 0.94], [yp - 0.025, yp - 0.025], color="#1e293b", linewidth=0.9)
        kutular = [
            ("Risk / Ödül (R/R):", f"{rr}", 0.06, 0.215),
            ("Hacim Oranı:", f"{hacim_orani}x", 0.52, 0.215),
            ("RSI (14):", f"{rsi}", 0.06, 0.105),
            ("F/K | PD/DD:", f"{fk_str} | {pddd_str}", 0.52, 0.105),
        ]
        for k_baslik, k_deger, kx, ky in kutular:
            box = patches.FancyBboxPatch((kx, ky), 0.42, 0.088, boxstyle="round,pad=0.008", facecolor=bg_kutu, edgecolor=border_renk, linewidth=0.9)
            ax_card.add_patch(box)
            ax_card.text(kx + 0.03, ky + 0.062, k_baslik, color="#cbd5e1", fontsize=8.0, ha="left", va="center")
            ax_card.text(kx + 0.03, ky + 0.025, k_deger, color="#ffffff", fontsize=10.8, fontweight="bold", ha="left", va="center")
        ax_card.text(0.06, 0.04, f"MSNGR • {tr_simdi().strftime('%d.%m.%Y %H:%M')}\nYatırım tavsiyesi değildir.", color="#ffffff", fontsize=7.8, ha="left", va="center")
        fig_mpf.savefig(dosya, dpi=150, bbox_inches="tight", facecolor=bg_ana)
        plt.close(fig_mpf)
        return dosya if os.path.exists(dosya) else None
    except Exception as e:
        print(f"[GRAFIK-HATA] {sembol} {periyot}: {e}", flush=True)
        return None
# ==================== 1. SABAH 07:35 MAKRO, TAKVİM & KAP BÜLTENİ ====================
def sabah_makro_bulteni_gonder(aktifler, ozet):
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    kuresel = kuresel_ve_kur_bilgisi_al()
    kap_listesi = kap_bildirimleri_al()

    sp_deg = kuresel["S&P 500"][1]
    nq_deg = kuresel["NASDAQ"][1]
    if sp_deg > 0.25 and nq_deg > 0.25:
        kuresel_ton = "POZİTİF RİSK İŞTAHI (ABD Alıcılı)"
        ton_renk = "#22c55e"
    elif sp_deg < -0.25 or nq_deg < -0.25:
        kuresel_ton = "TEMKİNLİ / BASKILI (ABD Satıcılı)"
        ton_renk = "#ef4444"
    else:
        kuresel_ton = "YATAY / DENGELİ AÇILIŞ BEKLENTİSİ"
        ton_renk = "#38bdf8"

    fig = plt.figure(figsize=(16, 9.2), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    fig.text(0.5, 0.48, "MSNGR", fontsize=120, fontweight="bold", color="#ffffff", alpha=0.04, ha="center", va="center", rotation=22)
    ax.text(0.03, 0.945, "MSNGR • SABAH MAKRO, KÜRESEL PİYASALAR & KAP BÜLTENİ", color="#ffffff", fontsize=17.5, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.945, simdi_str, color="#38bdf8", fontsize=13.5, fontweight="bold", ha="right", va="center")

    ust_kartlar = [
        ("USD/TRY", f"{kuresel['USD/TRY'][0]} TL", "#1e3a8a"),
        ("EUR/TRY", f"{kuresel['EUR/TRY'][0]} TL", "#1e3a8a"),
        ("GRAM ALTIN", f"{kuresel['GRAM ALTIN'][0]} TL", "#b45309"),
        ("ONS ALTIN", f"{kuresel['ONS ALTIN'][0]} USD", "#b45309"),
        ("BRENT", f"{kuresel['BRENT'][0]} USD", "#0f766e"),
    ]
    xp = 0.03
    for ad, val, bg in ust_kartlar:
        ax.text(xp, 0.878, f" {ad}: {val} ", color="#ffffff", fontsize=11.5, fontweight="bold", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.45", facecolor=bg, edgecolor="#334155"))
        xp += 0.19

    kuresel_bant = (
        f"KÜRESEL GÖRÜNÜM:   S&P 500: {kuresel['S&P 500'][0]} (%{sp_deg:+.2f})   |   "
        f"NASDAQ: {kuresel['NASDAQ'][0]} (%{nq_deg:+.2f})   |   VIX: {kuresel['VIX'][0]}   |   "
        f"BIST AÇILIŞ TONU: {kuresel_ton}"
    )
    ax.add_patch(patches.FancyBboxPatch((0.03, 0.802), 0.94, 0.046, boxstyle="round,pad=0.005", facecolor="#1e293b", edgecolor="#334155"))
    ax.text(0.045, 0.825, kuresel_bant, color=ton_renk, fontsize=10.8, fontweight="bold", ha="left", va="center")

    sutun1 = [
        ("► ABD Endeksleri:", f"S&P %{sp_deg:+.2f}  |  Nasdaq %{nq_deg:+.2f}", ton_renk),
        ("► Döviz Sepeti:", f"USD {kuresel['USD/TRY'][0]}  |  EUR {kuresel['EUR/TRY'][0]}", "#e2e8f0"),
        ("► Altın Cephesi:", f"Gram {kuresel['GRAM ALTIN'][0]} TL  |  Ons {kuresel['ONS ALTIN'][0]}", "#facc15"),
        ("► Enerji / Petrol:", f"Brent {kuresel['BRENT'][0]} USD (Havacılık/Sanayi Etkisi)", "#38bdf8"),
        ("► Risk Göstergesi:", f"VIX Korku Endeksi: {kuresel['VIX'][0]}", "#cbd5e1"),
        ("► Makro Strateji:", "İlk 15 Dk Açılış Boşluğu & Hacim Teyidi Beklenmeli", "#22c55e"),
    ]

    sutun2 = []
    for k in kap_listesi[:6]:
        oran_b = k["oran"] if k["oran"] else k["tur"]
        sutun2.append((f"◆ #{k['sembol']} • {oran_b}", k["baslik"][:44] + "...", "#38bdf8"))
    if not sutun2:
        sutun2.append(("● Öne Çıkan Yeni KAP Yok", "Seans içi bildirimler anlık takip ediliyor", "#94a3b8"))

    aktif_yukari = [v for v in aktifler.values() if v.get("durum") == "AKTIF" and v.get("yon") == "YUKARI"]
    karda_say = sum(1 for v in aktif_yukari if float(v.get("son_fiyat", 0)) > float(v.get("giris_fiyat", 0)))
    sutun3 = [
        ("► 09:45 Bülteni:", "BIST 100 & Sektör Teknik Yol Haritası", "#38bdf8"),
        ("► 10:00 Seans Açılışı:", "BIST Pay Piyasası Sürekli İşlem Başlangıcı", "#22c55e"),
        ("► 10:15 - 17:15:", "Saatlik Formasyon + Fibo + Kompozit Tarama", "#facc15"),
        ("► 18:25 Kapanış:", "Gün Sonu Piyasa Özeti & Portföy Karnesi", "#c084fc"),
        ("► Açık Portföy:", f"{len(aktif_yukari)} Aktif İşlem  |  {karda_say} Kârda Taşınıyor", "#ffffff"),
        ("► Risk Kuralı:", "Stop Seviyelerine Sadık Kal • Kademeli İşlem", "#ef4444"),
    ]

    for baslik, renk, x0, satirlar in [
        ("1. KÜRESEL PİYASALAR & EMTİA ANALİZİ", "#38bdf8", 0.03, sutun1),
        ("2. KAP & YENİ İŞ İLİŞKİLERİ (SATIŞ ORANLI)", "#facc15", 0.355, sutun2),
        ("3. GÜNÜN TAKVİMİ & BOT ÇALIŞMA PLANI", "#22c55e", 0.68, sutun3),
    ]:
        ax.add_patch(patches.FancyBboxPatch((x0, 0.09), 0.29, 0.685, boxstyle="round,pad=0.006", facecolor="#111827", edgecolor="#334155", linewidth=1.2))
        ax.add_patch(plt.Rectangle((x0, 0.09), 0.006, 0.685, facecolor=renk, edgecolor="none"))
        ax.text(x0 + 0.018, 0.742, baslik, color="#ffffff", fontsize=12.0, fontweight="bold", ha="left", va="center")
        ax.plot([x0 + 0.015, x0 + 0.275], [0.715, 0.715], color="#334155", linewidth=1.2)
        ys = 0.665
        for sol, sag, cr in satirlar[:6]:
            ax.text(x0 + 0.018, ys, sol, color="#ffffff", fontsize=11.0, fontweight="bold", ha="left", va="center")
            ax.text(x0 + 0.275, ys - 0.032, sag, color=cr, fontsize=10.0, fontweight="bold", ha="right", va="center")
            ax.plot([x0 + 0.018, x0 + 0.275], [ys - 0.052, ys - 0.052], color="#1e293b", linewidth=0.8)
            ys -= 0.088

    ax.text(0.5, 0.04, "MSNGR PRO • Sabah Makro & KAP Bülteni • Saat 09:45'te Seans Açılış Teknik Yol Haritası Yayınlanacaktır • Yatırım tavsiyesi değildir.",
            color="#94a3b8", fontsize=10.2, fontweight="bold", ha="center", va="center")
    fig.savefig(SABAH_GORSEL_1, dpi=190, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig)
    if os.path.exists(SABAH_GORSEL_1):
        telegram_foto_gonder(SABAH_GORSEL_1, f"🌅 *MSNGR SABAH MAKRO & KAP BÜLTENİ* — {simdi_str}")
        os.remove(SABAH_GORSEL_1)

    if kap_listesi:
        kap_mesaj = [f"📰 *ÖNE ÇIKAN KAP BİLDİRİMLERİ ({simdi_str})*"]
        for k in kap_listesi[:8]:
            oran_ek = f" (*{k['oran']}*)" if k["oran"] else ""
            kap_mesaj.append(f"• *#{k['sembol']}* [{k['tur']}] — {k['baslik']}{oran_ek}")
        telegram_mesaj_gonder("\n".join(kap_mesaj))

    ozet["sabah_gonderildi"] = True
    json_kaydet(OZET_DOSYASI, ozet)

# ==================== 2. SEANS AÇILIŞ (09:45) BIST 100 TEKNİK YOL HARİTASI ====================
def seans_acilis_yol_haritasi_gonder(aktifler, ozet):
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    sektor_kodlar = [("XU100", "BIST 100"), ("XU030", "BIST 30"), ("XBANK", "BANKACILIK"), ("XUSIN", "SANAYİ"), ("XHOLD", "HOLDİNG")]
    sektor_sonuclar = []
    xu_detay = {}

    for kod, ad in sektor_kodlar:
        df_e = veri_cek(kod, "1d", tail_limit=60)
        if df_e is not None and len(df_e) >= 25:
            son_c = float(df_e["Close"].iloc[-1])
            onc_c = float(df_e["Close"].iloc[-2])
            deg = ((son_c - onc_c) / onc_c * 100.0) if onc_c > 0 else 0.0
            sektor_sonuclar.append((ad, son_c, round(deg, 2)))
            if kod == "XU100":
                ema20 = float(df_e["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
                ma50 = float(df_e["Close"].rolling(50).mean().iloc[-1])
                rsi_v = rsi_hesapla(df_e["Close"], 14)
                d1 = float(df_e["Low"].tail(10).min())
                r1 = float(df_e["High"].tail(10).max())
                xu_detay = {
                    "kapanis": son_c,
                    "deg": deg,
                    "ema20": ema20,
                    "ma50": ma50,
                    "rsi": rsi_v,
                    "destek": f"{ema20:,.0f} (EMA20) / {d1:,.0f}",
                    "direnc": f"{r1:,.0f} / {ma50:,.0f} (MA50)",
                    "trend": "POZİTİF (EMA20 Üstü)" if son_c >= ema20 else "BASKILI (EMA20 Altı)",
                }

    sektor_sirali = sorted(sektor_sonuclar, key=lambda x: x[2], reverse=True)
    fig = plt.figure(figsize=(15.5, 8.2), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    ax.text(0.03, 0.935, "MSNGR • SEANS AÇILIŞ BIST 100 & SEKTÖR TEKNİK YOL HARİTASI", color="#ffffff", fontsize=17.5, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.935, simdi_str, color="#38bdf8", fontsize=13.5, fontweight="bold", ha="right", va="center")

    xp = 0.03
    for ad, val, deg in sektor_sonuclar[:5]:
        bg = "#15803d" if deg >= 0 else "#b91c1c"
        ax.text(xp, 0.865, f" {ad}: {val:,.0f} (%{deg:+.2f}) ", color="#ffffff", fontsize=11.0, fontweight="bold", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.42", facecolor=bg, edgecolor="#334155"))
        xp += 0.19

    sol_satirlar = [
        ("► Son Kapanış:", f"{xu_detay.get('kapanis', 0):,.2f} (%{xu_detay.get('deg', 0):+.2f})", "#ffffff"),
        ("► Ana Trend Durumu:", xu_detay.get("trend", "-"), "#22c55e" if "POZİTİF" in xu_detay.get("trend", "") else "#ef4444"),
        ("► Kritik Destekler:", xu_detay.get("destek", "-"), "#ef4444"),
        ("► Kritik Dirençler:", xu_detay.get("direnc", "-"), "#22c55e"),
        ("► Momentum (RSI 14):", f"{xu_detay.get('rsi', 0):.1f} ({'Güçlü Bölge' if xu_detay.get('rsi', 0) >= 50 else 'Zayıf Bölge'})", "#38bdf8"),
    ]

    sag_satirlar = []
    for ad, val, deg in sektor_sirali:
        renk = "#22c55e" if deg >= 0 else "#ef4444"
        sag_satirlar.append((f"► {ad} Endeksi:", f"{val:,.2f}  (%{deg:+.2f})", renk))

    for baslik, renk, x0, w0, satirlar in [
        ("1. BIST 100 TEKNİK SEVİYELER & TREND", "#38bdf8", 0.03, 0.455, sol_satirlar),
        ("2. SEKTÖREL GÜÇ SIRALAMASI (SON KAPANIŞ)", "#facc15", 0.515, 0.455, sag_satirlar),
    ]:
        ax.add_patch(patches.FancyBboxPatch((x0, 0.11), w0, 0.69, boxstyle="round,pad=0.006", facecolor="#111827", edgecolor="#334155", linewidth=1.2))
        ax.add_patch(plt.Rectangle((x0, 0.11), 0.006, 0.69, facecolor=renk, edgecolor="none"))
        ax.text(x0 + 0.02, 0.765, baslik, color="#ffffff", fontsize=13.0, fontweight="bold", ha="left", va="center")
        ax.plot([x0 + 0.018, x0 + w0 - 0.018], [0.735, 0.735], color="#334155", linewidth=1.2)
        ys = 0.675
        for sol, sag, cr in satirlar[:5]:
            ax.text(x0 + 0.02, ys, sol, color="#e2e8f0", fontsize=12.0, fontweight="bold", ha="left", va="center")
            ax.text(x0 + w0 - 0.02, ys, sag, color=cr, fontsize=12.0, fontweight="bold", ha="right", va="center")
            ax.plot([x0 + 0.02, x0 + w0 - 0.02], [ys - 0.045, ys - 0.045], color="#1e293b", linewidth=0.9)
            ys -= 0.11

    ax.text(0.5, 0.048, "MSNGR PRO • Seans Açılış Teknik Yol Haritası • Saat 10:15 İtibarıyla Canlı Tarama Başlayacaktır • Yatırım tavsiyesi değildir.",
            color="#94a3b8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    fig.savefig(ACILIS_GORSEL, dpi=180, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig)
    if os.path.exists(ACILIS_GORSEL):
        telegram_foto_gonder(ACILIS_GORSEL, f"🔔 *MSNGR SEANS AÇILIŞ TEKNİK YOL HARİTASI* — {simdi_str}")
        os.remove(ACILIS_GORSEL)

    ozet["acilis_gonderildi"] = True
    json_kaydet(OZET_DOSYASI, ozet)

# ==================== ARŞİV & PERİYODİK PERFORMANS KARNESİ ====================
def arsiv_islem_ekle(kayit, sonuc_durum, kapanis_fiyat):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    giris = float(kayit.get("giris_fiyat", 0))
    kz_pct = ((kapanis_fiyat - giris) / giris * 100.0) if giris > 0 else 0.0
    arsiv.append({
        "sembol": kayit.get("sembol"),
        "periyot": kayit.get("periyot", "1d"),
        "periyot_kisa": PERIYOT_KISA.get(kayit.get("periyot", "1d"), "GÜNLÜK"),
        "formasyon": kayit.get("formasyon"),
        "giris_fiyat": round(giris, 2),
        "kapanis_fiyat": round(kapanis_fiyat, 2),
        "kz_pct": round(kz_pct, 2),
        "durum": sonuc_durum,
        "tarih": tr_simdi().strftime("%Y-%m-%d"),
    })
    json_kaydet(ARSIV_DOSYASI, arsiv[-500:])

def periyodik_performans_gorseli_olustur(gun_sayisi=7, baslik="HAFTALIK PERFORMANS KARNESİ"):
    arsiv = json_yukle(ARSIV_DOSYASI, [])
    sinir_tarih = (tr_simdi() - timedelta(days=gun_sayisi)).strftime("%Y-%m-%d")
    ham_kayitlar = [x for x in arsiv if x.get("tarih", "") >= sinir_tarih]

    tekil_harita = {}
    for x in ham_kayitlar:
        raw_p = str(x.get("periyot_kisa", "G")).upper()
        p_kisa = "1S" if "1" in raw_p else ("4S" if "4" in raw_p else "G")
        anahtar = (
            x.get("sembol", ""),
            p_kisa,
            x.get("tarih", ""),
            round(float(x.get("giris_fiyat", 0)), 4),
            round(float(x.get("kapanis_fiyat", 0)), 4),
            x.get("durum", ""),
        )
        if anahtar not in tekil_harita:
            kopya = dict(x)
            kopya["periyot_kisa"] = p_kisa
            tekil_harita[anahtar] = kopya
        else:
            mevcut_f = tekil_harita[anahtar].get("formasyon", "")
            yeni_f = x.get("formasyon", "")
            if yeni_f and yeni_f not in mevcut_f:
                tekil_harita[anahtar]["formasyon"] = f"{mevcut_f} + {yeni_f}"

    kayitlar = list(tekil_harita.values())
    iptal_list = [x for x in kayitlar if "IPTAL" in str(x.get("durum", "")).upper()]
    gerceklesen = [x for x in kayitlar if "IPTAL" not in str(x.get("durum", "")).upper()]

    basarili = [x for x in gerceklesen if float(x.get("kz_pct", 0)) > 0]
    stop = [x for x in gerceklesen if float(x.get("kz_pct", 0)) <= 0]

    net_islem = len(gerceklesen)
    basari_orani = (len(basarili) / net_islem * 100.0) if net_islem > 0 else 0.0
    ort_getiri = (sum(float(x.get("kz_pct", 0)) for x in gerceklesen) / net_islem) if net_islem > 0 else 0.0

    sirali = sorted(kayitlar, key=lambda x: float(x.get("kz_pct", 0)), reverse=True)
    satir_sayisi = max(len(sirali), 4)
    fig_h = max(6.0, 2.8 + satir_sayisi * 0.28)
    satir_adimi = 0.58 / max(satir_sayisi, 1)

    fig = plt.figure(figsize=(14.5, fig_h), facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    simdi_str = tr_simdi().strftime("%d.%m.%Y %H:%M")
    fig.text(0.5, 0.48, "MSNGR", fontsize=110, fontweight="bold", color="#ffffff", alpha=0.045, ha="center", va="center", rotation=22)
    ax.text(0.03, 0.94, f"MSNGR • BIST {baslik}", color="#ffffff", fontsize=16, fontweight="bold", ha="left", va="center")
    ax.text(0.97, 0.94, f"MSNGR PRO  |  {simdi_str}", color="#ffffff", fontsize=11, fontweight="bold", ha="right", va="center")

    kpi_bilgiler = [
        (f"Gerçekleşen: {net_islem}", "#1e3a8a", 0.03),
        (f"Kârlı: {len(basarili)}", "#15803d", 0.21),
        (f"Stop / Maliyet: {len(stop)}", "#b91c1c", 0.34),
        (f"İptal: {len(iptal_list)}", "#475569", 0.53),
        (f"Başarı Oranı: %{basari_orani:.1f}", "#0e7490", 0.65),
        (f"Ort. Getiri: %{ort_getiri:+.2f}", "#15803d" if ort_getiri >= 0 else "#b91c1c", 0.83),
    ]
    for metin, bg_renk, x_bas in kpi_bilgiler:
        ax.text(
            x_bas, 0.865, f"  {metin}  ", color="#ffffff", fontsize=9.8, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.38", facecolor=bg_renk, edgecolor="#ffffff", linewidth=0.6)
        )

    rect = plt.Rectangle((0.03, 0.10), 0.94, 0.70, facecolor="#111827", edgecolor="#334155", linewidth=1.0, alpha=0.92)
    ax.add_patch(rect)
    ax.text(0.05, 0.765, "HİSSE & FORMASYON", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="left", va="center")
    ax.text(0.47, 0.765, "GİRİŞ -> KAPANIŞ", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.68, 0.765, "DURUM", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.83, 0.765, "TARİH", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.95, 0.765, "NET KÂR / ZARAR", color="#38bdf8", fontsize=10.5, fontweight="bold", ha="right", va="center")
    ax.plot([0.04, 0.96], [0.74, 0.74], color="#334155", linewidth=1.0)

    y_satir = 0.710
    if not sirali:
        ax.text(0.05, y_satir, "Bu dönem içinde kapanan işlem kaydı bulunmuyor.", color="#cbd5e1", fontsize=10.0, ha="left", va="center")
    else:
        for item in sirali:
            kz = float(item.get("kz_pct", 0))
            durum = str(item.get("durum", ""))
            iptal_mi = "IPTAL" in durum.upper()

            if iptal_mi:
                renk = "#94a3b8"
                ikon = "○"
            elif kz > 0:
                renk = "#22c55e"
                ikon = "▲"
            else:
                renk = "#ef4444"
                ikon = "▼"

            form_yazi = str(item.get("formasyon", "")).replace("(Erken)", "(Erk)")
            sol_txt = f"{ikon} {item.get('sembol')} [{item.get('periyot_kisa', 'G')}] • {form_yazi}"
            fiyat_txt = f"{item.get('giris_fiyat')} TL -> {item.get('kapanis_fiyat')} TL"

            ax.text(0.05, y_satir, sol_txt[:48], color="#ffffff" if not iptal_mi else "#cbd5e1", fontsize=9.5, fontweight="bold", ha="left", va="center")
            ax.text(0.47, y_satir, fiyat_txt, color="#cbd5e1", fontsize=9.5, ha="center", va="center")
            ax.text(0.68, y_satir, durum, color=renk, fontsize=9.5, fontweight="bold", ha="center", va="center")
            ax.text(0.83, y_satir, item.get("tarih", ""), color="#94a3b8", fontsize=9.2, ha="center", va="center")
            ax.text(0.95, y_satir, f"%{kz:+.2f}", color=renk, fontsize=9.8, fontweight="bold", ha="right", va="center")
            y_satir -= satir_adimi

    ax.text(0.5, 0.045, "MSNGR Otomatik Performans Arşivi • İptaller Başarı Oranına Dahil Edilmez • Yatırım tavsiyesi değildir.", color="#ffffff", fontsize=9.5, ha="center", va="center")
    try:
        plt.savefig(PERYODIK_GORSEL_DOSYASI, dpi=160, bbox_inches="tight", facecolor="#0b1120")
        plt.close(fig)
        return PERYODIK_GORSEL_DOSYASI if os.path.exists(PERYODIK_GORSEL_DOSYASI) else None
    except Exception as e:
        plt.close(fig)
        print(f"[PERIYODIK-GORSEL-HATA] {e}", flush=True)
        return None
def gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet, rapor_etiket="GÜN SONU"):
    simdi_str = tr_simdi().strftime("%d.%m.%Y • %H:%M TSİ")
    kisa_map = {"1h": "1S", "4h": "4S", "1d": "G"}
    aktif_list = []
    kategori_harita = {}

    for _, v in aktifler.items():
        if v.get("durum") != "AKTIF" or v.get("yon") != "YUKARI":
            continue
        sem = v.get("sembol", "")
        per = v.get("periyot", "1d")
        kat = v.get("kategori", "FORMASYON")
        kategori_harita.setdefault((sem, per), set()).add(kat)

        giris = float(v.get("giris_fiyat", 0))
        son = float(v.get("son_fiyat", giris))
        kz = ((son - giris) / giris * 100.0) if giris > 0 else 0.0
        v_copy = dict(v)
        v_copy["kz_pct"] = round(kz, 2)
        aktif_list.append(v_copy)

    cift_onay_set = {k for k, v in kategori_harita.items() if "FORMASYON" in v and "FIBO" in v}
    for item in aktif_list:
        item["cift_onay"] = (item.get("sembol", ""), item.get("periyot", "1d")) in cift_onay_set

    aktif_list.sort(key=lambda x: x["kz_pct"], reverse=True)
    hedef_ustu_list = [x for x in aktif_list if x.get("hedef_gecildi")]
    kapanan_list = ozet.get("stop", []) + ozet.get("basarili", [])
    yeni_list = ozet.get("yeni", [])

    trend_ucgen_list = [x for x in aktif_list if any(k in x.get("formasyon", "") for k in ("Düşen Trend", "Üçgen", "Kama"))]
    klasik_list = [x for x in aktif_list if any(k in x.get("formasyon", "") for k in ("TOBO", "İkili Dip", "Fincan Kulp"))]
    fibo_list = [x for x in aktif_list if "Fib" in x.get("formasyon", "")]

    def _tek_satir_hazirla(kaynak_list):
        rows = []
        for item in kaynak_list:
            pa = kisa_map.get(item.get("periyot", "1d"), "G")
            kp = item["kz_pct"]
            cift_mi = bool(item.get("cift_onay"))
            hedef_mi = bool(item.get("hedef_gecildi"))
            yildiz = "♦ " if cift_mi else ("▲ " if hedef_mi else "")
            satir_renk = "#fbbf24" if cift_mi else ("#86efac" if hedef_mi else "#f8fafc")
            form_kisa = (
                item.get("formasyon", "")
                .replace("Düşen Trend Kırılımı", "Düşen Trend")
                .replace("Fib Dip Bölgesi AL", "Fib Dip AL")
                .replace("Fib Golden Zone AL", "Golden Zone")
                .replace("(Erken)", "(Erk)")
            )
            sol = f"{yildiz}{item['sembol']} ({pa}) • {form_kisa}"
            rows.append((sol[:28], f"%{kp:+.2f}", "#16a34a" if kp >= 0 else "#dc2626", satir_renk))
        if not rows:
            rows.append(("Aktif Sinyal Yok", "-", "#64748b", "#94a3b8"))
        return rows

    s4_rows = []
    for item in hedef_ustu_list:
        pa = kisa_map.get(item.get("periyot", "1d"), "G")
        cift_mi = bool(item.get("cift_onay"))
        yildiz = "♦ " if cift_mi else "▲ "
        satir_renk = "#fbbf24" if cift_mi else "#86efac"
        s4_rows.append((f"{yildiz}{item['sembol']} ({pa}) • 1.Hedef"[:28], f"%{item['kz_pct']:+.2f}", "#16a34a", satir_renk))
    for item in kapanan_list:
        raw_p = str(item.get("periyot_kisa", "G"))
        pa = "1S" if "1" in raw_p else ("4S" if "4" in raw_p else "G")
        kp = float(item.get("kz_pct", 0))
        durum_ad = (
            item.get("durum_detay", "STOP")
            .replace("ZARAR-KES STOP", "Stop")
            .replace("KÂR KORUMA STOP", "Kâr Koruma")
            .replace("MALİYET STOP", "Maliyet")
        )
        rozet_k = "#16a34a" if kp >= 1.0 else ("#0284c7" if kp >= -0.3 else "#dc2626")
        s4_rows.append((f"• {item['sembol']} ({pa}) • {durum_ad}"[:28], f"%{kp:+.2f}", rozet_k, "#f8fafc"))
    if not s4_rows:
        s4_rows.append(("Bugün Kapanan İşlem Yok", "-", "#64748b", "#94a3b8"))

    sutun_konfig = [
        (f"1. DÜŞEN TREND & ÜÇGEN ({len(trend_ucgen_list)})", "#38bdf8", 0.02, _tek_satir_hazirla(trend_ucgen_list)),
        (f"2. TOBO, İKİLİ DİP & KULP ({len(klasik_list)})", "#c084fc", 0.264, _tek_satir_hazirla(klasik_list)),
        (f"3. FİBONACCİ BÖLGESİ ({len(fibo_list)})", "#4ade80", 0.508, _tek_satir_hazirla(fibo_list)),
        (f"4. KAPANAN & İZ SÜREN ({len(kapanan_list)})", "#fbbf24", 0.752, s4_rows),
    ]

    max_satir = max(len(x[3]) for x in sutun_konfig)
    fig_h = max(8.0, 3.3 + max_satir * 0.46)
    fig2 = plt.figure(figsize=(20.0, fig_h), facecolor="#060b19")
    ax2 = fig2.add_axes([0, 0, 1, 1])
    ax2.set_facecolor("#060b19")
    ax2.axis("off")

    ax2.add_patch(patches.Rectangle((0.0, 0.93), 1.0, 0.07, facecolor="#0f172a", edgecolor="none"))
    ax2.text(0.02, 0.965, f"MSNGR PRO  •  BIST STRATEJİ & PORTFÖY PERFORMANS KARNESİ ({rapor_etiket})", color="#ffffff", fontsize=20.0, fontweight="bold", ha="left", va="center")
    ax2.text(0.98, 0.965, simdi_str, color="#38bdf8", fontsize=15.0, fontweight="bold", ha="right", va="center")

    kpi_kartlar = [
        (f"Aktif Takip: {len(aktif_list)}", "#1d4ed8", 0.02),
        (f"Yeni Alım: {len(yeni_list)}", "#0284c7", 0.225),
        (f"♦ Çift Onaylı: {len(cift_onay_set)}", "#b45309", 0.415),
        (f"▲ 1.Hedef Üstü: {len(hedef_ustu_list)}", "#15803d", 0.615),
        (f"Kapanan: {len(kapanan_list)}", "#b91c1c", 0.825),
    ]
    for k_txt, k_bg, k_x in kpi_kartlar:
        ax2.text(k_x, 0.892, f"  {k_txt}  ", color="#ffffff", fontsize=13.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.45", facecolor=k_bg, edgecolor="#60a5fa", linewidth=1.1))

    ust_y = 0.845
    alt_y = 0.065
    baslik_yukseklik = 0.052
    satir_adimi = (ust_y - alt_y - baslik_yukseklik - 0.02) / max(max_satir, 1)

    for baslik_p, renk_p, x_p, rows_p in sutun_konfig:
        ax2.add_patch(patches.FancyBboxPatch((x_p, alt_y), 0.228, ust_y - alt_y, boxstyle="round,pad=0.005", facecolor="#0f172a", edgecolor="#334155", linewidth=1.3))
        ax2.add_patch(plt.Rectangle((x_p, ust_y - baslik_yukseklik), 0.228, baslik_yukseklik, facecolor="#1e293b", edgecolor="none"))
        ax2.add_patch(plt.Rectangle((x_p, ust_y - baslik_yukseklik), 0.006, baslik_yukseklik, facecolor=renk_p, edgecolor="none"))
        ax2.text(x_p + 0.013, ust_y - baslik_yukseklik * 0.5, baslik_p, color="#ffffff", fontsize=13.5, fontweight="bold", ha="left", va="center")

        yp = ust_y - baslik_yukseklik - satir_adimi * 0.55
        for idx_r, (sol, yuzde_str, badge_bg, text_renk) in enumerate(rows_p):
            if idx_r % 2 == 0:
                ax2.add_patch(plt.Rectangle((x_p + 0.005, yp - satir_adimi * 0.46), 0.218, satir_adimi * 0.92, facecolor="#131c31", edgecolor="none"))
            ax2.text(x_p + 0.011, yp, sol, color=text_renk, fontsize=13.0, fontweight="bold", ha="left", va="center")
            if yuzde_str != "-":
                ax2.text(x_p + 0.218, yp, f" {yuzde_str} ", color="#ffffff", fontsize=12.5, fontweight="bold", ha="right", va="center",
                         bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"))
            yp -= satir_adimi

    ax2.text(0.5, 0.028, "♦ Çift Onay (Formasyon+Fib)  •  ▲ 1.Hedef Üstü (İz Süren)  •  1S / 4S / G  •  Yatırım tavsiyesi değildir.",
             color="#cbd5e1", fontsize=12.5, fontweight="bold", ha="center", va="center")
    dosya_adi = f"msngr_{rapor_etiket.lower().replace(' ', '_')}.png"
    fig2.savefig(dosya_adi, dpi=200, bbox_inches="tight", facecolor="#060b19")
    plt.close(fig2)
    if os.path.exists(dosya_adi):
        tg_doc_url = "https://telegram.org" + str(TOKEN) + "/sendDocument"
        with open(dosya_adi, "rb") as doc_f:
            requests.post(
                tg_doc_url,
                data={
                    "chat_id": CHAT_ID,
                    "message_thread_id": BIST_KONU_ID,
                    "caption": f"🎯 MSNGR BIST STRATEJİ & PORTFÖY KARNESİ ({rapor_etiket}) — {simdi_str}",
                },
                files={"document": doc_f},
                timeout=35,
            )
        os.remove(dosya_adi)

# ==================== TELEGRAM (DOĞRU SEKME YÖNLENDİRMELİ) ====================
def telegram_mesaj_gonder(metin):
    if not TOKEN or not CHAT_ID:
        return
    try:
        url = "https://" + "api." + "telegram.org" + "/bot" + str(TOKEN) + "/sendMessage"
        requests.post(
            url,
            data={"chat_id": CHAT_ID, "message_thread_id": BIST_KONU_ID, "text": metin, "parse_mode": "Markdown"},
            timeout=20,
        )
    except Exception as e:
        print(f"[TG-MSG-HATA] {e}", flush=True)

def telegram_foto_gonder(dosya, aciklama):
    if not TOKEN or not CHAT_ID or not os.path.exists(dosya):
        return
    try:
        url = "https://" + "api." + "telegram.org" + "/bot" + str(TOKEN) + "/sendPhoto"
        with open(dosya, "rb") as f:
            requests.post(
                url,
                data={"chat_id": CHAT_ID, "message_thread_id": BIST_KONU_ID, "caption": aciklama, "parse_mode": "Markdown"},
                files={"photo": f},
                timeout=30,
            )
    except Exception as e:
        print(f"[TG-PHOTO-HATA] {e}", flush=True)

def taramalar_sekmesine_gonder(metin):
    if not TOKEN or not CHAT_ID:
        return
    host = "api." + "telegram.org"
    url = f"https://{host}/bot{TOKEN}/sendMessage"
    parcalar = []
    guncel = ""
    for satir in metin.split("\n"):
        if len(guncel) + len(satir) + 1 > 3800:
            parcalar.append(guncel)
            guncel = satir
        else:
            guncel = f"{guncel}\n{satir}" if guncel else satir
    if guncel:
        parcalar.append(guncel)

    for p in parcalar:
        try:
            resp = requests.post(
                url,
                data={
                    "chat_id": CHAT_ID,
                    "message_thread_id": TARAMALAR_KONU_ID,
                    "text": p,
                    "parse_mode": "Markdown",
                },
                timeout=20,
            )
            print(f"[TG-TARAMA-SONUC] Kod: {resp.status_code}", flush=True)
            time.sleep(0.4)
        except Exception as e:
            print(f"[TG-TARAMA-HATA] {e}", flush=True)

def tarama_raporu_ve_zirve_takip(tum_sonuclar, veri_onbellek):
    bugun = tr_simdi().strftime("%Y-%m-%d")
    saat_str = tr_simdi().strftime("%H:%M")
    simdi = tr_simdi()
    dk_toplam = simdi.hour * 60 + simdi.minute
    kapanis_sonrasi = dk_toplam >= 1090  # 18:10 sonrasi kesinlesmis kapanis

    takip = json_yukle(TARAMA_TAKIP_DOSYASI, {"tarih": bugun, "kayitlar": {}, "excel_gonderildi": False})
    if takip.get("tarih") != bugun:
        takip = {"tarih": bugun, "kayitlar": {}, "excel_gonderildi": False}

    onay_sayaci = {}
    for per_kod, strateji_map in tum_sonuclar.items():
        for st_ad, liste in strateji_map.items():
            for sem, d in liste:
                onay_sayaci.setdefault(sem, {"sayi": 0, "detay": d, "etiketler": []})
                etiket = f"{st_ad} [{per_kod}]"
                if etiket not in onay_sayaci[sem]["etiketler"]:
                    onay_sayaci[sem]["etiketler"].append(etiket)
                    onay_sayaci[sem]["sayi"] += 1

    # Gun ici zirve ve son fiyatlarini guncelle
    for sem_k, kayit in takip["kayitlar"].items():
        df_g = veri_onbellek.get((kayit["sembol"], "1d"))
        if df_g is not None and not df_g.empty:
            gun_yuksek = float(df_g["High"].iloc[-1])
            gun_son = float(df_g["Close"].iloc[-1])
            if gun_yuksek > float(kayit["zirve_fiyat"]):
                kayit["zirve_fiyat"] = round(gun_yuksek, 2)
            kayit["son_fiyat"] = round(gun_son, 2)

    # Kazanan Kombinasyon Suzgeci -> Her Hisseye Ozel Tekil Sinyal Karti
    sirali_adaylar = sorted(onay_sayaci.items(), key=lambda x: (x[1]["sayi"], x[1]["detay"]["hacim"]), reverse=True)
    yarin_izleme_listesi = []

    for sem, info in sirali_adaylar:
        d = info["detay"]
        etiketler = info["etiketler"]
        onay_sayisi = info["sayi"]

        if not _kazanan_kombinasyon_gecer_mi(d, etiketler, kapanis_sonrasi=kapanis_sonrasi):
            continue

        df_1d = veri_onbellek.get((sem, "1d"))
        seviyeler = _atr_seviyeleri_hesapla(df_1d, float(d["fiyat"]))

        if kapanis_sonrasi:
            yarin_izleme_listesi.append({
                "Hisse": sem,
                "Kapanis Fiyat": d["fiyat"],
                "Gunluk Prim (%)": d["degisim"],
                "Hacim": d["hacim"],
                "Onay Sayisi": onay_sayisi,
                "Stop-Loss": seviyeler["stop"],
                "TP1 (%50 Kar Al)": seviyeler["tp1"],
                "TP2 (Iz Suren)": seviyeler["tp2"],
                "Stratejiler": " | ".join(etiketler),
            })

        mevcut = takip["kayitlar"].get(sem)
        if mevcut and mevcut.get("kart_gonderildi"):
            if onay_sayisi < int(mevcut.get("onay_sayisi", 0)) + 2:
                continue
            kart_baslik = "🔄 *GÜNCELLEME (GÜÇLENEN TREND)*"
        else:
            kart_baslik = "🌙 *YARIN SABAH İZLEME KARTI*" if kapanis_sonrasi else "🎯 *MSNgR SİNYAL KARTI*"

        onay_metni = " • ".join(etiketler)
        kart_mesaj = (
            f"{kart_baslik} | *#{sem}*\n"
            f"🕒 *Saat:* `{saat_str}` | 📊 *Prim:* `%{d['degisim']:+.2f}` | 🔥 *Hacim:* `{d['hacim']:.2f}x`\n"
            f"✅ *Onaylar ({onay_sayisi} Strateji):* `{onay_metni}`\n\n"
            f"💰 *Giriş Referansı:* `{d['fiyat']:.2f} TL` _(Canlı ekranda maks. +%1,0)_\n"
            f"🛑 *Stop-Loss:* `{seviyeler['stop']:.2f} TL` _(%{seviyeler['stop_pct']:.2f})_\n"
            f"🎯 *Hedef 1 (TP1 - %50 Sat):* `{seviyeler['tp1']:.2f} TL` _(+%{seviyeler['tp1_pct']:.2f})_\n"
            f"🚀 *Hedef 2 (TP2 - İz Süren):* `{seviyeler['tp2']:.2f} TL` _(+%{seviyeler['tp2_pct']:.2f})_"
        )
        taramalar_sekmesine_gonder(kart_mesaj)

        if not mevcut:
            takip["kayitlar"][sem] = {
                "sembol": sem,
                "periyot": "Çoklu",
                "strateji": onay_metni,
                "onay_sayisi": onay_sayisi,
                "hacim": d["hacim"],
                "giris_fiyat": d["fiyat"],
                "zirve_fiyat": d["fiyat"],
                "son_fiyat": d["fiyat"],
                "saat": saat_str,
                "kart_gonderildi": True,
            }
        else:
            mevcut["onay_sayisi"] = onay_sayisi
            mevcut["strateji"] = onay_metni
            mevcut["kart_gonderildi"] = True

    # Gun sonu (18:10 sonrasi) Zirve Performans Ozeti + Otomatik Excel Gonderimi
    if kapanis_sonrasi:
        kartli_kayitlar = [k for k in takip["kayitlar"].values() if k.get("kart_gonderildi")]
        if kartli_kayitlar:
            ozet_satirlar = [f"🏆 *GÜN SONU SEÇİLMİŞ SİNYALLER PERFORMANSI ({tr_simdi().strftime('%d.%m.%Y')}):*\n"]
            perf_list = []
            for k in kartli_kayitlar:
                g = float(k["giris_fiyat"])
                z = float(k["zirve_fiyat"])
                s = float(k["son_fiyat"])
                z_pct = ((z - g) / g * 100.0) if g > 0 else 0.0
                s_pct = ((s - g) / g * 100.0) if g > 0 else 0.0
                perf_list.append((z_pct, s_pct, k))
            perf_list.sort(key=lambda x: x[0], reverse=True)
            for z_pct, s_pct, k in perf_list:
                ozet_satirlar.append(
                    f"• *#{k['sembol']}* ({k['saat']}) — Giriş: `{k['giris_fiyat']:.2f}` ➔ Zirve: `{k['zirve_fiyat']:.2f}` (*%{z_pct:+.2f}*) | Kapanış: *%{s_pct:+.2f}*"
                )
            taramalar_sekmesine_gonder("\n".join(ozet_satirlar))

        if not takip.get("excel_gonderildi"):
            _tarama_excel_olustur_ve_gonder(takip, yarin_izleme_listesi)
            takip["excel_gonderildi"] = True

    json_kaydet(TARAMA_TAKIP_DOSYASI, takip)



# ==================== İZ SÜREN STOP & KAPANIŞ RAPORU ====================
def acik_pozisyonlari_kontrol_et(aktifler, ozet, veri_onbellek):
    simdi_str = tr_simdi().strftime("%d.%m.%Y %H:%M")
    for anahtar, kayit in list(aktifler.items()):
        if kayit.get("durum") != "AKTIF":
            continue
        sembol = kayit["sembol"]
        periyot = kayit["periyot"]
        yon = kayit.get("yon", "YUKARI")
        giris = float(kayit["giris_fiyat"])
        hedef = float(kayit["hedef"])
        stop = float(kayit["stop"])
        df = veri_onbellek.get((sembol, periyot))
        if df is None:
            if periyot == "4h":
                df_1h = veri_onbellek.get((sembol, "1h")) or veri_cek(sembol, "1h", tail_limit=None)
                df = saatlikten_4s_uret(df_1h)
            else:
                df = veri_cek(sembol, periyot)
            if df is not None:
                veri_onbellek[(sembol, periyot)] = df
        if df is None or df.empty:
            continue
        son_fiyat = float(df["Close"].iloc[-1])
        son_yuksek = float(df["High"].iloc[-1])
        son_dusuk = float(df["Low"].iloc[-1])
        kayit["son_fiyat"] = round(son_fiyat, 2)
        etiket = PERIYOT_ETIKET.get(periyot, periyot)
        kisa_p = PERIYOT_KISA.get(periyot, periyot)

        if yon == "YUKARI":
            hedef_goruldu = son_yuksek >= hedef
            stop_goruldu = son_dusuk <= stop
        else:
            hedef_goruldu = son_dusuk <= hedef
            stop_goruldu = son_yuksek >= stop

        if stop_goruldu:
            kayit["durum"] = "STOP"
            kayit["kapanis_tarihi"] = simdi_str
            kayit["kapanis_fiyat"] = round(stop, 2)
            kz = ((stop - giris) / giris * 100.0) if yon == "YUKARI" else ((giris - stop) / giris * 100.0)

            if kayit.get("hedef_gecildi") and kz > 0.2:
                durum_detay = "KÂR KORUMA STOP"
                baslik_ikon = "💰 *İZ SÜREN KÂR KORUMA ÇALIŞTI*"
            elif abs(kz) <= 0.2:
                durum_detay = "MALİYET STOP"
                baslik_ikon = "🛡️ *MALİYETİNE STOP (BAŞABAŞ)*"
            else:
                durum_detay = "ZARAR-KES STOP"
                baslik_ikon = "🛑 *STOP SEVİYESİ ÇALIŞTI*"

            ozet["stop"].append({
                "sembol": sembol,
                "periyot_kisa": kisa_p,
                "formasyon": kayit["formasyon"],
                "kz_pct": round(kz, 2),
                "durum_detay": durum_detay,
            })
            arsiv_islem_ekle(kayit, durum_detay, stop)
            telegram_mesaj_gonder(
                f"{baslik_ikon}\n"
                f"📌 *{sembol}* [{etiket}] — {kayit['formasyon']}\n"
                f"📥 Giriş: *{giris:.2f} TL*  |  Çıkış: *{stop:.2f} TL*\n"
                f"📊 Net Sonuç: *%{kz:+.2f}*"
            )
        elif hedef_goruldu:
            if not kayit.get("hedef_gecildi"):
                kayit["hedef_gecildi"] = True
                yeni_stop = round(giris, 2)
                kayit["stop"] = yeni_stop
                kz = ((hedef - giris) / giris * 100.0) if yon == "YUKARI" else ((giris - hedef) / giris * 100.0)
                ozet["basarili"].append({
                    "sembol": sembol,
                    "periyot_kisa": kisa_p,
                    "formasyon": kayit["formasyon"],
                    "kz_pct": round(kz, 2),
                    "durum_detay": "1.HEDEF GEÇİLDİ",
                })
                telegram_mesaj_gonder(
                    f"🎯 *1. HEDEF GEÇİLDİ — İZ SÜREN STOP AKTİF!*\n"
                    f"📌 *{sembol}* [{etiket}] — {kayit['formasyon']}\n"
                    f"📥 Giriş: *{giris:.2f} TL*  |  1. Hedef: *{hedef:.2f} TL* (*%{kz:+.2f}*)\n"
                    f"🛡️ *Yeni Stop Seviyesi:* Maliyetine çekildi (*{yeni_stop:.2f} TL*).\n"
                    f"🚀 Trend devam ettikçe pozisyon iz süren stop ile taşınmaya devam ediyor!"
                )
            else:
                if yon == "YUKARI":
                    iz_stop = round(son_fiyat * 0.975, 2)
                    if iz_stop > float(kayit["stop"]):
                        kayit["stop"] = iz_stop
                else:
                    iz_stop = round(son_fiyat * 1.025, 2)
                    if iz_stop < float(kayit["stop"]):
                        kayit["stop"] = iz_stop

def gun_sonu_raporu_gonder(aktifler, ozet):
    simdi = tr_simdi()
    dk_toplam = simdi.hour * 60 + simdi.minute

    if dk_toplam >= 1090 and not ozet.get("rapor_gonderildi"):
        gun_sonu_iki_dosya_olustur_ve_gonder(aktifler, ozet, rapor_etiket="GÜN SONU")
        ozet["rapor_gonderildi"] = True

        if simdi.weekday() == 4 and not ozet.get("haftalik_gonderildi"):
            h_dosya = periyodik_performans_gorseli_olustur(gun_sayisi=7, baslik="HAFTALIK PERFORMANS KARNESİ")
            if h_dosya:
                telegram_foto_gonder(h_dosya, f"📅 *MSNGR HAFTALIK PERFORMANS KARNESİ* — {simdi.strftime('%d.%m.%Y')}")
                os.remove(h_dosya)
                ozet["haftalik_gonderildi"] = True

        yarin = simdi + timedelta(days=1)
        ay_sonu_mu = (yarin.month != simdi.month) or (simdi.weekday() == 4 and (simdi + timedelta(days=3)).month != simdi.month)
        if ay_sonu_mu and not ozet.get("aylik_gonderildi"):
            a_dosya = periyodik_performans_gorseli_olustur(gun_sayisi=31, baslik="AYLIK PERFORMANS KARNESİ")
            if a_dosya:
                telegram_foto_gonder(a_dosya, f"🗓️ *MSNGR AYLIK PERFORMANS KARNESİ* — {simdi.strftime('%d.%m.%Y')}")
                os.remove(a_dosya)
                ozet["aylik_gonderildi"] = True

        json_kaydet(OZET_DOSYASI, ozet)

# ==================== SİNYAL İŞLEME & HIZLANDIRILMIŞ ANA TARAMA ====================
def _sinyal_isle(df, sembol, periyot, sonuc, kategori, aktifler, ozet, xu100_guclu=True, gunluk_ema20_ustu=True, df_xu100=None):
    formasyon_ad, boyun, hedef, stop, cizgiler, yon = sonuc
    fiyat = float(df["Close"].iloc[-1])
    if yon == "YUKARI" and not xu100_guclu:
        return
    if yon == "YUKARI" and periyot in ("1h", "4h") and not gunluk_ema20_ustu:
        return

    max_stop_pct = PERIYOT_MAX_STOP.get(periyot, 0.030)
    if yon == "YUKARI":
        min_izinli_stop = round(fiyat * (1.0 - max_stop_pct), 2)
        if stop < min_izinli_stop:
            stop = min_izinli_stop
    elif yon == "ASAGI":
        max_izinli_stop = round(fiyat * (1.0 + max_stop_pct), 2)
        if stop > max_izinli_stop:
            stop = max_izinli_stop

    rr_ok, _, rr = yon_ve_rr_gecerli_mi(fiyat, hedef, stop, periyot)
    if not rr_ok:
        return

    kompozit_ok, kompozit_not = xu100_kompozit_kontrol(df, periyot, df_xu100=df_xu100)
    if kompozit_ok and yon == "YUKARI":
        formasyon_ad = f"{formasyon_ad} • {kompozit_not}"

    anahtar = f"{sembol}_{periyot}_{kategori}_{formasyon_ad}_{yon}"
    uyari_listesi = ozet.setdefault("uyarilar", [])
    if anahtar in uyari_listesi:
        return
    mevcut = aktifler.get(anahtar)
    if mevcut and mevcut.get("durum") == "AKTIF":
        return

    etiket_tf = PERIYOT_ETIKET.get(periyot, periyot)
    kisa_tf = PERIYOT_KISA.get(periyot, periyot)
    rsi = rsi_hesapla(df["Close"])
    hacim_orani = hacim_orani_hesapla(df)
    filtre_ok, durum_etiket = sinyal_filtreden_gecer_mi(df, fiyat, boyun, yon, hacim_orani, sembol=sembol)
    if not filtre_ok:
        return

    fk_str, pddd_str, pddd_val, _ = temel_veri_al(sembol)
    if pddd_val is not None and (pddd_val <= 0 or pddd_val > MAX_PDDD):
        return

    skor = 6
    if rr >= 3.0:
        skor += 1
    if hacim_orani >= 1.8:
        skor += 1
    if (yon == "YUKARI" and 50 <= rsi <= 68) or (yon == "ASAGI" and 32 <= rsi <= 50):
        skor += 1
    if "TAM KIRILIM" in durum_etiket:
        skor += 1
    if kompozit_ok and yon == "YUKARI":
        skor += 1
    skor = min(skor, 10)

    hedef_pct = ((hedef - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
    stop_pct = ((stop - fiyat) / fiyat * 100.0) if fiyat > 0 else 0.0
    grafik_dosya = grafik_ciz(
        df, sembol, periyot, formasyon_ad, boyun, hedef, stop, cizgiler, yon, durum_etiket, rr, rsi, hacim_orani,
        skor=skor, fk_str=fk_str, pddd_str=pddd_str,
    )

    if yon == "ASAGI":
        mesaj = (
            f"⚠️ *DÜŞÜŞ / SATIŞ BASKISI UYARISI (MSNGR)*\n"
            f"• *{sembol}* {etiket_tf} | {durum_etiket} | ★ *{skor}/10*\n"
            f"• *FORMASYON:* {formasyon_ad} (Aşağı Kırılım)\n"
            f"• *Fiyat:* {fiyat:.2f} | *Destek/Boyun:* {boyun:.2f} (*%{((fiyat - boyun) / boyun * 100.0):+.2f}*)\n"
            f"• *Olası Düşüş Hedefi:* {hedef:.2f} | *Stop:* {stop:.2f}\n"
            f"• *RSI(14):* {rsi} | *Hacim:* {hacim_orani}x\n"
            f"📌 _Portföyde varsa koruma/satış değerlendirilebilir._"
        )
    else:
        kompozit_satir = f"🔥 *Kompozit Teyit:* {kompozit_not}\n" if kompozit_ok else ""
        mesaj = (
            f"🚨 *MSNGR YENİ SİNYAL ({durum_etiket})*\n"
            f"📌 *{sembol}* [{etiket_tf}] — *{formasyon_ad}* (YUKARI)\n"
            f"{kompozit_satir}"
            f"💰 Fiyat: *{fiyat:.2f} TL*  |  Eşik: *{boyun:.2f} TL*\n"
            f"🎯 1. Hedef: *{hedef:.2f} TL* (*%{hedef_pct:+.2f}*)\n"
            f"🛑 Stop: *{stop:.2f} TL* (*%{stop_pct:+.2f}*)  |  ⚖️ R/R: *{rr}*\n"
            f"📊 RSI: *{rsi}*  |  Hacim: *{hacim_orani}x*  |  Skor: *★ {skor}/10*"
        )

    if grafik_dosya and os.path.exists(grafik_dosya):
        telegram_foto_gonder(grafik_dosya, mesaj)
        os.remove(grafik_dosya)
    else:
        telegram_mesaj_gonder(mesaj)

    uyari_listesi.append(anahtar)

    if yon == "YUKARI":
        aktifler[anahtar] = {
            "sembol": sembol,
            "periyot": periyot,
            "kategori": kategori,
            "formasyon": formasyon_ad,
            "yon": yon,
            "durum": "AKTIF",
            "giris_fiyat": round(fiyat, 2),
            "son_fiyat": round(fiyat, 2),
            "boyun": round(boyun, 2),
            "hedef": round(hedef, 2),
            "stop": round(stop, 2),
            "hedef_gecildi": False,
            "tarih": tr_simdi().strftime("%d.%m.%Y %H:%M"),
        }
        ozet["yeni"].append({
            "sembol": sembol,
            "periyot_kisa": kisa_tf,
            "formasyon": formasyon_ad,
            "giris_fiyat": round(fiyat, 2),
        })

def tara():
    simdi = tr_simdi()
    manuel_mi = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    print(f"[BASLA] {simdi.strftime('%Y-%m-%d %H:%M:%S')} TSİ | Manuel: {manuel_mi}", flush=True)

    aktifler = json_yukle(TAKIP_DOSYASI, {})
    ozet = ozet_yukle()
    dk_toplam = simdi.hour * 60 + simdi.minute

    if not manuel_mi and (435 <= dk_toplam <= 525) and not ozet.get("sabah_gonderildi"):
        sabah_makro_bulteni_gonder(aktifler, ozet)
        return

    if not manuel_mi and (570 <= dk_toplam <= 598) and not ozet.get("acilis_gonderildi"):
        seans_acilis_yol_haritasi_gonder(aktifler, ozet)
        return

    semboller, _ = sembol_listesi_al()

    df_xu100_1d = veri_cek("XU100", "1d", tail_limit=BAR_SAYISI)
    df_xu100_1h_tam = veri_cek("XU100", "1h", tail_limit=None)
    df_xu100_1h = df_xu100_1h_tam.tail(BAR_SAYISI).copy() if df_xu100_1h_tam is not None else None
    df_xu100_4h = saatlikten_4s_uret(df_xu100_1h_tam)
    xu100_map = {"1d": df_xu100_1d, "1h": df_xu100_1h, "4h": df_xu100_4h}

    xu100_guclu = True
    if df_xu100_1d is not None and len(df_xu100_1d) >= 20:
        xu_son = float(df_xu100_1d["Close"].iloc[-1])
        xu_ema20 = float(df_xu100_1d["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        xu100_guclu = xu_son >= xu_ema20 * 0.992

    veri_onbellek = {}
    tum_tarama_sonuclar = {"1h": {}, "4h": {}, "1d": {}}


    if df_xu100_1d is not None:
        veri_onbellek[("XU100", "1d")] = df_xu100_1d
    if df_xu100_1h is not None:
        veri_onbellek[("XU100", "1h")] = df_xu100_1h
    if df_xu100_4h is not None:
        veri_onbellek[("XU100", "4h")] = df_xu100_4h

    acik_pozisyonlari_kontrol_et(aktifler, ozet, veri_onbellek)

    def _hisse_tara(sembol):
        sonuclar = []
        df_1d = veri_onbellek.get((sembol, "1d"))
        if df_1d is None:
            df_1d = veri_cek(sembol, "1d", tail_limit=BAR_SAYISI)
            if df_1d is None or len(df_1d) < 45:
                return sembol, {}, []
            veri_onbellek[(sembol, "1d")] = df_1d

        df_1h_tam = veri_cek(sembol, "1h", tail_limit=None)
        df_1h = df_1h_tam.tail(BAR_SAYISI).copy() if df_1h_tam is not None else None
        df_4h = saatlikten_4s_uret(df_1h_tam)
        periyot_verileri = {"1d": df_1d, "1h": df_1h, "4h": df_4h}

        if sembol not in ENDEKSLER:
            if spek_veya_sig_mi(df_1d, None):
                return sembol, periyot_verileri, []

        ema20_1d = float(df_1d["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        gunluk_ema20_ustu = float(df_1d["Close"].iloc[-1]) >= ema20_1d * 0.995

        for per in PERIYOTLAR:
            df_p = periyot_verileri.get(per)
            if df_p is None or len(df_p) < 45:
                continue
            f_res = formasyon_bul(df_p, periyot=per)
            if f_res:
                sonuclar.append((per, "FORMASYON", f_res, gunluk_ema20_ustu))
            fib_res = fib_sinyal_bul(df_p, periyot=per)
            if fib_res:
                sonuclar.append((per, "FIBO", fib_res, gunluk_ema20_ustu))

        return sembol, periyot_verileri, sonuclar

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_hisse_tara, s): s for s in semboller}
        for fut in as_completed(futures):
            try:
                sembol, per_veriler, bulunanlar = fut.result()
                for per, df_v in per_veriler.items():
                    if df_v is not None:
                        veri_onbellek[(sembol, per)] = df_v
                        if sembol not in ENDEKSLER:
                            for st_ad, st_detay in strateji_taramalarini_calistir(df_v, per):
                                tum_tarama_sonuclar[per].setdefault(st_ad, []).append((sembol, st_detay))
                for per, kat, res_obj, g_ema20 in bulunanlar:
                    df_hedef = per_veriler.get(per)
                    if df_hedef is not None:
                        _sinyal_isle(
                            df_hedef, sembol, per, res_obj, kat, aktifler, ozet,
                            xu100_guclu=xu100_guclu,
                            gunluk_ema20_ustu=g_ema20,
                            df_xu100=xu100_map.get(per),
                        )
            except Exception as e:
                print(f"[TARAMA-HATA] {e}", flush=True)


    json_kaydet(TAKIP_DOSYASI, aktifler)
    json_kaydet(OZET_DOSYASI, ozet)

    tarama_raporu_ve_zirve_takip(tum_tarama_sonuclar, veri_onbellek)


    if not manuel_mi:
        gun_sonu_raporu_gonder(aktifler, ozet)

    print("[BITIS] Tarama tamamlandı.", flush=True)

if __name__ == "__main__":
    tara()
