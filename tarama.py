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
    son_olay_yakin = (tepe_idx[-1] > n - 18) or (dip_idx[-1]
