import os
import json
import requests
from datetime import datetime, timedelta
from google import genai

# GitHub Secrets'tan alınan bilgiler
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
KAP_CHAT_ID = os.environ.get("KAP_CHAT_ID")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

STATE_FILE = "son_kap_id.json"

def load_seen_ids():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            try:
                return set(json.load(f))
            except Exception:
                return set()
    return set()

def save_seen_ids(seen_ids):
    # Dosyanın şişmemesi için son 500 bildirimi tut
    latest = list(seen_ids)[-500:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(latest, f, ensure_ascii=False)

def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": KAP_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
    except Exception as e:
        print(f"Telegram gönderim hatası: {e}")

def analyze_with_gemini(stock_code, title, summary):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
Sen bir Borsa İstanbul (BIST) temel analiz uzmanısın. Aşağıdaki KAP bildirimini kısa ve net şekilde değerlendir.
Hisse: {stock_code}
Başlık: {title}
Özet: {summary}

Şu formatta Türkçe yanıt ver (maksimum 3-4 satır):
- Etki: [Pozitif / Negatif / Nötr] (Kısa gerekçe)
- Önem Derecesi: [Yüksek / Orta / Düşük]
- Yatırımcı Notu: Tek cümlelik özet.
"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        print(f"Gemini analiz hatası: {e}")
        return "AI analizi şu an alınamadı."

def import time

def fetch_kap_notifications():
    url = "https://www.kap.org.tr/tr/api/disclosures"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://www.kap.org.tr/tr/",
        "Connection": "keep-alive"
    }
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=headers, timeout=45)
            if resp.status_code == 200:
                return resp.json()
            print(f"KAP API yanıt kodu ({attempt + 1}/3): {resp.status_code}")
        except Exception as e:
            print(f"KAP veri çekme hatası ({attempt + 1}/3): {e}")
        time.sleep(5)
    return []
    url = "https://www.kap.org.tr/tr/api/disclosures"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        if resp.status_code == 200:
            return resp.json()
        print(f"KAP API yanıt kodu: {resp.status_code}")
        return []
    except Exception as e:
        print(f"KAP veri çekme hatası: {e}")
        return []

def main():
    if not all([TELEGRAM_BOT_TOKEN, KAP_CHAT_ID, GEMINI_API_KEY]):
        print("Eksik ortam değişkenleri var! GitHub Secrets ayarlarını kontrol edin.")
        return

    seen_ids = load_seen_ids()
    items = fetch_kap_notifications()
    new_count = 0

    # Önemli bildirim anahtar kelimeleri (gürültüyü azaltmak için)
    keywords = [
        "Yeni İş İlişkisi", "Payların Geri Alınması", "Sermaye Artırımı",
        "Kar Payı", "Temettü", "Finansal Rapor", "Faaliyet Raporu",
        "İhale", "Bedelsiz", "Bedelli", "Ortaklık", "Devir", "Kapasite"
    ]

    for item in reversed(items[:40]):
        basic = item.get("basic", {})
        disc_id = str(basic.get("disclosureIndex", ""))
        if not disc_id or disc_id in seen_ids:
            continue

        stock_code = basic.get("stockCodes", "").strip()
        title = basic.get("title", "").strip()
        summary = basic.get("summary", "").strip()
        publish_date = basic.get("publishDate", "")

        # Sadece hisse kodu olan bildirimleri işle
        if not stock_code:
            seen_ids.add(disc_id)
            continue

        # İsteğe bağlı filtre: önemli anahtar kelimelerden biri geçiyorsa analiz et
        is_important = any(k.lower() in (title + " " + summary).lower() for k in keywords)
        if not is_important:
            seen_ids.add(disc_id)
            continue

        analysis = analyze_with_gemini(stock_code, title, summary)
        kap_link = f"https://www.kap.org.tr/tr/Bildirim/{disc_id}"

        msg = (
            f"📢 <b>KAP Bildirimi: #{stock_code}</b>\n"
            f"📌 <b>Konu:</b> {title}\n"
            f"🕒 <b>Tarih:</b> {publish_date}\n\n"
            f"🤖 <b>AI Analizi:</b>\n{analysis}\n\n"
            f"🔗 <a href='{kap_link}'>KAP Detayına Git</a>"
        )
        send_telegram(msg)
        seen_ids.add(disc_id)
        new_count += 1

    save_seen_ids(seen_ids)
    print(f"Tamamlandı. {new_count} yeni önemli bildirim gönderildi.")

if __name__ == "__main__":
    main()
