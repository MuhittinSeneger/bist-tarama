import os
import time
import requests
import numpy as np
import pandas as pd
import borsapy as bp
import mplfinance as mpf
from scipy.signal import argrelextrema

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# AYARLAR
PERIYOT = "1h"       # 15 dk için "15m", 1 saat için "1h", 4 saat için "4h", Günlük için "1d"
BAR_SAYISI = 130     # Taranacak mum sayısı

def telegram_gonder(resim_yolu, mesaj):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    with open(resim_yolu, "rb") as img:
        requests.post(
            url,
            data={"chat_id": CHAT_ID, "caption": mesaj, "parse_mode": "Markdown"},
            files={"photo": img}
        )

def yildiz_ve_ana_pazar_hisseleri():
    try:
        yildiz = bp.Index("XYLDZ").components["symbol"].tolist()
        ana = bp.Index("XANA").components["symbol"].tolist()
        return sorted(list(set(yildiz + ana)))
    except Exception:
        return bp.Index("XU100").components["symbol"].tolist()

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
    son_olay_yakin = (tepe_idx[-1] > n - 18) or (dip_idx[-1] > n - 18)

    if not son_olay_yakin:
        return None

    # 1. ÇİFT DİP (Double Bottom)
    if abs(d2 - d3) / d2 < 0.015 and dip_idx[-1] > dip_idx[-2]:
        aradaki_tepeler = [yuksekler[i] for i in tepe_idx if dip_idx[-2] < i < dip_idx[-1]]
        boyun = max(aradaki_tepeler) if aradaki_tepeler else t3
        dip_min = min(d2, d3)
        if boyun * 0.985 <= son_fiyat <= boyun * 1.04:
            hedef = boyun + (boyun - dip_min)
            stop = dip_min * 0.985
            cizgiler = [[(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
            return ("ÇİFT DİP", boyun, hedef, stop, cizgiler)

    # 2. ÇİFT TEPE (Double Top)
    if abs(t2 - t3) / t2 < 0.015 and tepe_idx[-1] > tepe_idx[-2]:
        aradaki_dipler = [dusukler[i] for i in dip_idx if tepe_idx[-2] < i < tepe_idx[-1]]
        boyun = min(aradaki_dipler) if aradaki_dipler else d3
        tepe_max = max(t2, t3)
        if boyun * 0.96 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (tepe_max - boyun)
            stop = tepe_max * 1.015
            cizgiler = [[(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
            return ("ÇİFT TEPE", boyun, hedef, stop, cizgiler)

    # 3. TOBO (Ters Omuz Baş Omuz)
    if d2 < d1 and d2 < d3 and abs(d1 - d3) / d1 < 0.025:
        boyun = max(t2, t3)
        if boyun * 0.985 <= son_fiyat <= boyun * 1.04:
            hedef = boyun + (boyun - d2)
            stop = d3 * 0.985
            cizgiler = [[(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
            return ("TOBO FORMASYONU", boyun, hedef, stop, cizgiler)

    # 4. OBO (Omuz Baş Omuz)
    if t2 > t1 and t2 > t3 and abs(t1 - t3) / t1 < 0.025:
        boyun = min(d2, d3)
        if boyun * 0.96 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (t2 - boyun)
            stop = t3 * 1.015
            cizgiler = [[(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
            return ("OBO FORMASYONU", boyun, hedef, stop, cizgiler)

    # 5. YÜKSELEN ÜÇGEN (Ascending Triangle)
    if abs(t2 - t3) / t2 < 0.012 and d1 < d2 < d3:
        boyun = max(t2, t3)
        if boyun * 0.985 <= son_fiyat <= boyun * 1.04:
            hedef = boyun + (boyun - d1)
            stop = d3 * 0.985
            cizgiler = [
                [(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
            ]
            return ("YÜKSELEN ÜÇGEN", boyun, hedef, stop, cizgiler)

    # 6. ALÇALAN ÜÇGEN (Descending Triangle)
    if abs(d2 - d3) / d2 < 0.012 and t1 > t2 > t3:
        boyun = min(d2, d3)
        if boyun * 0.96 <= son_fiyat <= boyun * 1.015:
            hedef = boyun - (t1 - boyun)
            stop = t3 * 1.015
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]
            ]
            return ("ALÇALAN ÜÇGEN", boyun, hedef, stop, cizgiler)

    # 7. ALÇALAN TAKOZ (Falling Wedge)
    if t1 > t2 > t3 and d1 > d2 > d3:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if tepe_egim < dip_egim and son_fiyat >= t3 * 0.99:
            boyun = t3
            hedef = t1
            stop = d3 * 0.985
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
            ]
            return ("ALÇALAN TAKOZ", boyun, hedef, stop, cizgiler)

    # 8. YÜKSELEN TAKOZ (Rising Wedge)
    if t1 < t2 < t3 and d1 < d2 < d3:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if dip_egim > tepe_egim and son_fiyat <= d3 * 1.01:
            boyun = d3
            hedef = d1
            stop = t3 * 1.015
            cizgiler = [
                [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                [(df.index[dip_
