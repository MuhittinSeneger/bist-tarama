import os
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
    "yatırım", "anlaşma", "halka arz", "tescil", "onay"
]

### Nokta atışı şirket/hisse odaklı Google News RSS sorguları
RSS_QUERIES = [
    '"yeni iş ilişkisi" OR "ihale kazandı" OR "sözleşme imzaladı" hisse',
    '"bedelsiz" OR "bedelli" OR "temettü" "KAP" hisse',
    '"pay geri alım" OR "hisse geri alım" OR "ges anlaşması" BIST',
    'KAP bildirimi hisse anlaşma yatırım'
]

def load_seen_ids():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            try:
                return set(json.load(f))
            except Exception:
                return set()
    return set()

def save_seen_ids(seen_ids):
    latest = list(seen_ids)[-500:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(latest, f, ensure_ascii=False, indent=2)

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
            f"Sen Borsa İstanbul (BIST) odaklı bir finans analistisin.\n"
            f"Aşağıdaki [{source_type}] kaydını incele.\n\n"
            f"ÖNEMLİ KURAL:\n"
            f"- Eğer kaynak HABER ise ve metinde doğrudan belirli bir Borsa İstanbul (BIST) şirketinin adı veya hisse kodu GEÇMİYORSA (örneğin genel 'Borsa neden düşüyor', 'BIST 100 yorumu', '27 şirket eklendi', '3 şirket temettü ödedi' gibi belirsiz haberler ya da ABD/yabancı şirket haberleri ise) sadece tek kelime olarak ATLA yaz ve başka hiçbir şey yazma.\n"
            f"- Eğer belirli bir BIST şirketi/hissesi varsa aşağıdaki formatta en fazla 3 satır yaz:\n"
            f"• Hisse: Şirket Adı (HİSSE KODU)\n"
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
    lowered = text.lower()
    return any(kw in lowered for kw in KEYWORDS)

def main():
    if not TELEGRAM_BOT_TOKEN or not KAP_CHAT_ID or not GEMINI_API_KEY:
        print("Eksik ortam değişkenleri var! GitHub Secrets ayarlarını kontrol edin.")
        return

    seen_ids = load_seen_ids()
    sent_count = 0

    # 1. KAP Bildirimleri (Doğrudan hisse kodu içerir)
    kap_data = fetch_kap_notifications()
    for item in kap_data[:40]:
        basic = item.get("basic", {})
        disclosure_id = f"KAP_{basic.get('disclosureIndex', '')}"
        if not basic.get("disclosureIndex") or disclosure_id in seen_ids:
            continue

        stock_codes = basic.get("stockCodes", "").strip()
        title = basic.get("title", "")
        summary = basic.get("summary", "")
        combined = f"{stock_codes} {title} {summary}"

        if stock_codes and is_important(combined):
            analysis = analyze_with_gemini("KAP", f"{stock_codes} - {title}", summary)
            if analysis.strip().upper().startswith("ATLA"):
                seen_ids.add(disclosure_id)
                continue
            link = f"https://www.kap.org.tr/tr/Bildirim/{basic.get('disclosureIndex')}"
            msg = (
                f"<b>[KAP] {stock_codes} - {title}</b>\n\n"
                f"{analysis}\n\n"
                f"<a href='{link}'>KAP Bildirimini Aç</a>"
            )
            if send_telegram_message(msg):
                seen_ids.add(disclosure_id)
                sent_count += 1
                time.sleep(1.5)
        else:
            seen_ids.add(disclosure_id)

    # 2. Google News RSS (Sadece nokta atışı BIST hisse haberleri)
    news_items = fetch_google_news_rss()
    for news in news_items:
        news_id = news["id"]
        if news_id in seen_ids:
            continue

        if is_important(news["title"]):
            analysis = analyze_with_gemini("HABER", news["title"], news["pub_date"])
            if analysis.strip().upper().startswith("ATLA"):
                print(f"Hisse kodu/adı olmadığı için atlandı: {news['title']}")
                seen_ids.add(news_id)
                continue
            msg = (
                f"<b>[HABER] {news['title']}</b>\n\n"
                f"{analysis}\n\n"
                f"<a href='{news['link']}'>Haberi Oku</a>"
            )
            if send_telegram_message(msg):
                seen_ids.add(news_id)
                sent_count += 1
                time.sleep(1.5)
        else:
            seen_ids.add(news_id)

    save_seen_ids(seen_ids)
    print(f"Tamamlandı. {sent_count} yeni önemli bildirim/haber gönderildi.")

if __name__ == "__main__":
    main()
