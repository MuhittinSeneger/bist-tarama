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
        elif h in bist1
