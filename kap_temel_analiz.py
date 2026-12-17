import os
import re
import json
import time
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote
from google import genai

### GitHub Secrets'tan alınan bilgiler
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
KAP_CHAT_ID = os.environ.get("KAP_CHAT_ID")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

STATE_FILE = "son_kap_id.json"

### KAP ve haberler için anahtar kelime filtresi
KEYWORDS = [
    "ihale", "yeni iş", "sözleşme", "bilanço", "finansal rapor",
    "temettü", "kâr payı", "kar payı", "bedelsiz", "bedelli",
    "sermaye artırım", "geri alım", "pay alım", "satım", "tesis",
    "yatırım", "anlaşma", "halka arz", "kap", "bist"
]

### Nokta atışı şirket/hisse odaklı Google News RSS sorguları
RSS_QUERIES = [
    '"ihale kazandı" OR "sözleşme imzaladı" hisse',
    '"bedelsiz sermaye artırımı" OR "temettü" hisse',
    '"yeni iş ilişkisi" OR "pay geri alım" BIST'
]

def load_seen_ids():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                return list(data) if isinstance(data, list) else list(data)
            except Exception:
                return []
    return []

def save_seen_ids(seen_ids):
    # Sırayı koruyarak sadece en son 500 kaydı tut
    unique_ordered = list(dict.fromkeys(seen_ids))[-500:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(unique_ordered, f, ensure_ascii=False, indent=2)

def normalize_title(title):
    # "- Hürriyet" gibi kaynak adını ve noktalama işaretlerini temizle
    base = title.split(" - ")[0].lower().strip()
    return re.sub(r"[^a-z0-9ğüşıöç]", "", base)

def send_telegram_message(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": KAP_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    try:
        resp = requests.post(url, json=payload, timeout=20)
        if resp.status_code != 200:
            print(f"Telegram gönderim hatası ({resp.status_code}): {resp.text}")
            return False
        return True
    except Exception as e:
        print(f"Telegram bağlantı hatası: {e}")
        return False

def analyze_with_gemini(source_type, title, summary):
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            f"Sen Borsa İstanbul odaklı bir finans analistisin.\n"
            f"Aşağıdaki [{source_type}] kaydını yatırımcı için çok kısa ve net analiz et.\n"
            f"Eğer haberde net bir Borsa İstanbul (BIST) şirket adı veya hisse kodu (örn: THYAO, ASELS, BIMAS) geçmiyorsa, ya da haber genel endeks/yabancı hisse haberi ise sadece ATLA yaz.\n"
            f"Çıktı formatı (en fazla 3 satır):\n"
            f"• Hisse Adı ve Kodu: ...\n"
            f"• Etki: Olumlu / Olumsuz / Nötr\n"
            f"• Özet: Tek cümlede neden önemli olduğu.\n\n"
            f"Başlık: {title}\n"
            f"Detay: {summary}"
        )

        candidate_models = [
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-1.5-flash",
        ]

        try:
            for m in client.models.list():
                name = m.name.replace("models/", "")
                if "gemini" in name and "flash" in name and name not in candidate_models:
                    candidate_models.insert(0, name)
        except Exception as list_err:
            print(f"Model listesi alınamadı, varsayılanlar denenecek: {list_err}")

        last_error = None
        for model_name in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response.text.strip()
            except Exception as err:
                last_error = err
                continue

        raise last_error
    except Exception as e:
        print(f"Gemini analiz hatası: {e}")
        return f"AI analizi hatası: {str(e)[:120]}"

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

def fetch_google_news_rss():
    items = []
    headers = {"User-Agent": "Mozilla/5.0"}
    for query in RSS_QUERIES:
        url = f"https://news.google.com/rss/search?q={quote(query)}&hl=tr&gl=TR&ceid=TR:tr"
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code != 200:
                print(f"RSS yanıt kodu ({resp.status_code}): {query}")
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall("./channel/item")[:10]:
                title = item.findtext("title", "").strip()
                link = item.findtext("link", "").strip()
                pub_date = item.findtext("pubDate", "").strip()
                guid = item.findtext("guid", link).strip()
                if title and link:
                    items.append({
                        "id": f"RSS_{guid}",
                        "title": title,
                        "link": link,
                        "pub_date": pub_date
                    })
        except Exception as e:
            print(f"RSS veri çekme hatası: {e}")
    return items

def is_important(text):
    lowered
