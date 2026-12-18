import os
import re
import json
import time
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote
from google import genai

TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
KAP_CHAT_ID = (os.environ.get("KAP_CHAT_ID") or "").strip()
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or "").strip()

STATE_FILE = "son_kap_id.json"

KEYWORDS = [
    "ihale", "yeni iş", "sözleşme", "bilanço", "finansal rapor",
    "temettü", "kâr payı", "kar payı", "bedelsiz", "bedelli",
    "sermaye artırım", "geri alım", "pay alım", "satım", "tesis",
    "yatırım", "anlaşma", "halka arz", "kap", "bist"
]

RSS_QUERIES = [
    "BIST OR Borsa İstanbul hisse KAP",
    "ihale OR sözleşme OR bilanço hisse",
    "bedelsiz OR temettü OR geri alım hisse",
]


def load_seen_ids():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                return list(data) if isinstance(data, list) else []
            except Exception:
                return []
    return []


def save_seen_ids(seen_ids):
    unique_ordered = list(dict.fromkeys(seen_ids))[-500:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(unique_ordered, f, ensure_ascii=False, indent=2)


def normalize_title(title):
    base = (title or "").split(" - ")[0].lower().strip()
    cleaned = re.sub(r"[^a-z0-9ğüşıöç]", "", base)
    return f"TITLE_{cleaned[:120]}"


def send_telegram_message(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": KAP_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=20)
        if resp.status_code != 200:
            print(f"Telegram gönderim hatası ({resp.status_code}): {resp.text}", flush=True)
            return False
        return True
    except Exception as e:
        print(f"Telegram bağlantı hatası: {e}", flush=True)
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
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
        ]

        try:
            for m in client.models.list():
                name = m.name.replace("models/", "")
                if "gemini" in name and "flash" in name and name not in candidate_models:
                    candidate_models.insert(0, name)
        except Exception as list_err:
            print(f"Model listesi alınamadı: {list_err}", flush=True)

        last_error = None
        for model_name in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                txt = (response.text or "").strip()
                if txt:
                    return txt
            except Exception as err:
                last_error = err
                continue

        raise last_error
    except Exception as e:
        print(f"Gemini analiz hatası: {e}", flush=True)
        return None


def fetch_kap_notifications():
    url = "https://www.kap.org.tr/tr/api/disclosures"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://www.kap.org.tr/tr/",
        "Connection": "keep-alive",
    }
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, list) else []
            print(f"KAP API yanıt kodu ({attempt + 1}/3): {resp.status_code}", flush=True)
        except Exception as e:
            print(f"KAP veri çekme hatası ({attempt + 1}/3): {e}", flush=True)
            time.sleep(3)
    return []


def fetch_google_news_rss():
    items = []
    headers = {"User-Agent": "Mozilla/5.0"}
    for query in RSS_QUERIES:
        url = f"https://news.google.com/rss/search?q={quote(query)}&hl=tr&gl=TR&ceid=TR:tr"
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code != 200:
                print(f"RSS yanıt kodu ({resp.status_code}): {query}", flush=True)
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall("./channel/item")[:10]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                guid = (item.findtext("guid") or link).strip()
                if title and link:
                    items.append({
                        "id": f"RSS_{guid}",
                        "title": title,
                        "link": link,
                        "pub_date": pub_date,
                    })
        except Exception as e:
            print(f"RSS veri çekme hatası: {e}", flush=True)
    return items


def is_important(text):
    lowered = (text or "").lower()
    return any(kw in lowered for kw in KEYWORDS)


def main():
    if not TELEGRAM_BOT_TOKEN or not KAP_CHAT_ID or not GEMINI_API_KEY:
        print("Eksik ortam değişkenleri var! GitHub Secrets ayarlarını kontrol edin.", flush=True)
        return

    seen_ids = load_seen_ids()
    seen_set = set(seen_ids)
    sent_count = 0
    skipped_ai = 0

    # 1. KAP Bildirimleri
    kap_data = fetch_kap_notifications()
    kap_slice = kap_data[:40]
    for item in kap_slice:
        basic = item.get("basic", {})
        idx = basic.get("disclosureIndex")
        if not idx:
            continue
        disclosure_id = f"KAP_{idx}"
        if disclosure_id in seen_set:
            continue

        stock_codes = (basic.get("stockCodes") or "").strip()
        title = (basic.get("title") or "").strip()
        summary = (basic.get("summary") or "").strip()
        title_key = normalize_title(f"{stock_codes} {title}")
        combined = f"{stock_codes} {title} {summary}"

        if is_important(combined):
            analysis = analyze_with_gemini("KAP", f"{stock_codes} - {title}".strip(" -"), summary)
            if not analysis:
                continue
            if analysis.upper().startswith("ATLA"):
                skipped_ai += 1
                seen_ids.append(disclosure_id)
                seen_set.add(disclosure_id)
                continue

            link = f"https://www.kap.org.tr/tr/Bildirim/{idx}"
            msg = (
                f"<b>[KAP] {stock_codes} - {title}</b>\n\n"
                f"{analysis}\n\n"
                f"<a href='{link}'>KAP Bildirimini Aç</a>"
            )
            if send_telegram_message(msg):
                seen_ids.extend([disclosure_id, title_key])
                seen_set.update([disclosure_id, title_key])
                sent_count += 1
                time.sleep(1.5)
        else:
            seen_ids.append(disclosure_id)
            seen_set.add(disclosure_id)

    # 2. Google News RSS
    news_items = fetch_google_news_rss()
    for news in news_items:
        news_id = news["id"]
        title_key = normalize_title(news["title"])
        if news_id in seen_set or title_key in seen_set:
            continue

        if is_important(news["title"]):
            analysis = analyze_with_gemini("HABER", news["title"], news["pub_date"])
            if not analysis:
                continue
            if analysis.upper().startswith("ATLA"):
                skipped_ai += 1
                seen_ids.append(news_id)
                seen_set.add(news_id)
                continue

            msg = (
                f"<b>[HABER] {news['title']}</b>\n\n"
                f"{analysis}\n\n"
                f"<a href='{news['link']}'>Haberi Oku</a>"
            )
            if send_telegram_message(msg):
                seen_ids.extend([news_id, title_key])
                seen_set.update([news_id, title_key])
                sent_count += 1
                time.sleep(1.5)
        else:
            seen_ids.extend([news_id, title_key])
            seen_set.update([news_id, title_key])

    save_seen_ids(seen_ids)
    print(
        f"Tamamlandı. KAP={len(kap_slice)} | RSS={len(news_items)} | ATLA={skipped_ai} | {sent_count} yeni önemli bildirim/haber gönderildi.",
        flush=True,
    )


if __name__ == "__main__":
    main()
