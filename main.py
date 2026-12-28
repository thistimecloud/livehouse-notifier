import os
import time
import requests
import datetime
import smtplib
import json
import ast
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from bs4 import BeautifulSoup
from google import genai
from playwright.sync_api import sync_playwright

# --- Configuration ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
EMAIL_SENDER = os.environ.get("EMAIL_SENDER")
EMAIL_PASSWORD = os.environ.get("EMAIL_PASSWORD")
EMAIL_RECEIVER = os.environ.get("EMAIL_RECEIVER")
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

# Target Live Houses
TARGETS = {
    "WWW/X": "https://www-shibuya.jp/schedule/",
    "O-Crest": "https://shibuya-o.com/crest/schedule/",
    "TOKIO TOKYO": "https://tokio.world/schedule",
    "ERA": "http://s-era.jp/schedule",
    "Three": "https://toos.co.jp/3/",
    "近松": "https://chikamatsu-nite.com/schedule/",
    "近道": "https://chikamichi-otemae.com/chikamichi/",
    "mona records": "https://www.mona-records.com/",
    "FEVER": "https://www.fever-popo.com/",
    "BASEMENTBAR": "https://toos.co.jp/basementbar/",
    "SHELTER": "https://www.loft-prj.co.jp/schedule/shelter/",
    "LIVE HAUS": "https://livehaus.jp/schedule/",
    "Flowers Loft": "https://www.loft-prj.co.jp/flowersloft/schedule/",
    "Nine Spices": "https://9spices.rinky.info/schedule/",
    "吉祥寺WARP": "http://warp.rinky.info/schedules",
    "渋谷クラブクアトロ": "https://www.club-quattro.com/shibuya/",
    "恵比寿リキッドルーム": "https://www.liquidroom.net/schedule",
    "新宿Marble": "https://shinjuku-marble.com/schedule/",
    "新宿LOFT": "https://www.loft-prj.co.jp/loft/schedule/",
}

# Area Categories
VENUE_CATEGORIES = {
    "ERA": "下北沢", "Three": "下北沢", "近松": "下北沢", "近道": "下北沢", 
    "mona records": "下北沢", "FEVER": "下北沢", "BASEMENTBAR": "下北沢", "SHELTER": "下北沢",
    "LIVE HAUS": "下北沢", "Flowers Loft": "下北沢",
    "WWW/X": "渋谷", "O-Crest": "渋谷", "TOKIO TOKYO": "渋谷", "渋谷クラブクアトロ": "渋谷",
    "Nine Spices": "新宿", "新宿Marble": "新宿", "新宿LOFT": "新宿",
}

CATEGORY_ORDER = ["下北沢", "渋谷", "新宿", "その他"]


def setup_gemini():
    if not GEMINI_API_KEY:
         raise ValueError("GEMINI_API_KEY is not set.")
    return genai.Client(api_key=GEMINI_API_KEY)

def fetch_website_text(url: str, venue_name: str, target_date: datetime.date) -> str:
    """Fetches text content from a URL via BeautifulSoup or Playwright for dynamic sites."""
    # Handle dates in URL if necessary
    target_url = url
    if "chikamatsu" in target_url or "chikamichi" in target_url:
        target_url = f"{url}{target_date.year:04d}/{target_date.month:02d}/"
    elif venue_name == "FEVER":
        # 辞書のURLがルート(https://www.fever-popo.com/)に変更されたため、schedule/をここで補完
        target_url = f"{url}schedule/{target_date.year:04d}/{target_date.month:02d}/{target_date.day:02d}/"

    # For TOKIO TOKYO (Nuxt SPA), we MUST use Playwright to execute JS
    if venue_name == "TOKIO TOKYO":
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                # Set a common user-agent
                page.set_extra_http_headers({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"})
                page.goto(target_url, wait_until="networkidle", timeout=30000)
                # Wait a bit more for the Nuxt hydration/API call to finish
                page.wait_for_timeout(3000)
                content = page.content()
                browser.close()
                soup = BeautifulSoup(content, 'html.parser')
                return soup.get_text(separator='\n', strip=True)[:15000]
        except Exception as e:
            print(f"Playwright error for {venue_name}: {e}")
            return None

    # For other sites, requests is faster and usually sufficient
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    try:
        response = requests.get(target_url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator='\n', strip=True)
        return text[:15000]
    except Exception as e:
        print(f"Error fetching {target_url}: {e}")
        return None

def extract_schedule_with_gemini(venue_name: str, text_content: str, target_date: datetime.date, client=None) -> dict:
    """Uses Gemini API to extract details from the webpage text."""
    if not text_content:
        return {"error": "取得失敗 (テキストなし)"}
        
    date_str_long = target_date.strftime("%Y年%m月%d日")
    date_str_short = target_date.strftime("%m/%d")
    date_str_short2 = f"{target_date.month}.{target_date.day}"
    date_str_fever = target_date.strftime("%y.%m.%d") # FEVER用 (例: 26.08.30)
    dd = str(target_date.day)

    prompt = f"""
以下はライブハウス「{venue_name}」のスケジュールページのテキストデータです。
この中から、指定された日付（{date_str_long} または {date_str_short} または {date_str_short2} または {date_str_fever} または単なる「{dd}日」など）に行われるライブ・イベントの情報をすべて抽出してください。

テキストには複数の日付の情報が含まれていますが、必ず指定された日の情報だけを抜き出してください。
同じ日に複数のイベントがある場合は、すべて含めてください。
もし当日にイベントが全く見つからない場合は、必ず [{{
"has_live": false}}] を返してください。
（※"詳細未定"や"TBA"のような表記でも、何かが記載されていれば"has_live": trueとして抽出してください）

抽出結果は、必ず以下のJSON配列フォーマットのみ（マークダウンのコードブロックは不要、角括弧から始めること）で返してください。イベントが1つの場合も必ず配列にしてください:
[
  {{
    "has_live": true,
    "title": "イベントのタイトル",
    "artists": ["アーティスト名1", "アーティスト名2"],
    "open_start": "開場 / 開演時間",
    "adv_door": "前売 / 当日などのチケット料金",
    "remarks": "その他の特記事項（あれば）"
  }}
]

--- テキストデータ ---
{text_content}
"""

    # Use new google-genai SDK (google-generativeai was deprecated Nov 2025)
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=genai.types.GenerateContentConfig(temperature=0.1)
        )
    except Exception as e:
        print(f"Request failed with gemini-2.5-flash: {e}")
        print("Falling back to gemini-2.0-flash...")
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=genai.types.GenerateContentConfig(temperature=0.1)
            )
        except Exception as e2:
             print(f"Gemini API Error for {venue_name}: {e2}")
             return {"error": "Gemini API エラー (課金・リミット制限の可能性)"}
        
    try:
        result_text = response.text.strip()
        
        # Extract JSON array first, then fallback to object
        start_idx = result_text.find('[')
        end_idx = result_text.rfind(']')
        
        if start_idx != -1 and end_idx != -1:
            json_str = result_text[start_idx:end_idx+1]
            try:
                parsed = json.loads(json_str)
            except json.JSONDecodeError:
                json_str = json_str.replace("true", "True").replace("false", "False")
                parsed = ast.literal_eval(json_str)
            # Ensure always a list
            return parsed if isinstance(parsed, list) else [parsed]
        else:
            # Fallback: try to parse as a single object
            start_idx = result_text.find('{')
            end_idx = result_text.rfind('}')
            if start_idx != -1 and end_idx != -1:
                json_str = result_text[start_idx:end_idx+1]
                try:
                    parsed = json.loads(json_str)
                except json.JSONDecodeError:
                    json_str = json_str.replace("true", "True").replace("false", "False")
                    parsed = ast.literal_eval(json_str)
                return [parsed]
            return [{"error": "AI出力からJSON形式が見つかりませんでした"}]
            
    except Exception as e:
        print(f"Parsing error for {venue_name}: {e}")
        return [{"error": "AI結果の解析に失敗しました"}]

# --- Formatting & Notification ---

def format_message(results: dict, target_date: datetime.date, url_map: dict = None) -> str:
    """Formats the extracted results into a plain text message string, grouped by category."""
    date_str = target_date.strftime("%m/%d(%a)")
    message = f"🎸 本日 {date_str} のライブ情報 🎸\n"
    message += "=" * 30 + "\n"
    
    # Group results by category
    grouped_results = {cat: [] for cat in CATEGORY_ORDER}
    for venue in results.keys():
        cat = VENUE_CATEGORIES.get(venue, "その他")
        grouped_results[cat].append(venue)

    for cat in CATEGORY_ORDER:
        venues_in_cat = grouped_results[cat]
        if not venues_in_cat:
            continue
            
        message += f"\n🏙️ --- {cat}エリア ---\n"
        
        for venue in venues_in_cat:
            events = results[venue]
            url = url_map.get(venue, "") if url_map else ""
            if url:
                message += f"\n📍 【[{venue}]({url})】\n"
            else:
                message += f"\n📍 【{venue}】\n"
                
            # Normalize to list
            if isinstance(events, dict):
                events = [events]
            
            live_events = [e for e in events if isinstance(e, dict) and e.get("has_live")]
            errors = [e for e in events if isinstance(e, dict) and "error" in e]
            
            if errors:
                message += f"⚠️ 情報取得エラー: {errors[0].get('error', 'Unknown Error')}\n"
            elif not live_events:
                message += "❌ 公演なし / 予定なし\n"
            else:
                for i, info in enumerate(live_events):
                    if len(live_events) > 1:
                        message += f"--- 公演 {i+1} ---\n"
                    if info.get("title"): message += f"🏷️ {info['title']}\n"
                    if info.get("artists"): message += f"🎤 {', '.join(info['artists'])}\n"
                    if info.get("open_start"): message += f"⌚ {info['open_start']}\n"
                    if info.get("adv_door"): message += f"💴 {info['adv_door']}\n"
                    if info.get("remarks"): message += f"📝 {info['remarks']}\n"
            message += "-" * 15 + "\n"
        
    return message

def generate_html(results: dict, target_date: datetime.date, url_map: dict = None) -> str:
    """Generates a styled HTML page grouped by category."""
    weekdays_ja = ["月", "火", "水", "木", "金", "土", "日"]
    wd = weekdays_ja[target_date.weekday()]
    date_str = target_date.strftime(f"%Y.%m.%d ({wd})")

    # Group results by category
    grouped_results = {cat: [] for cat in CATEGORY_ORDER}
    for venue in results.keys():
        cat = VENUE_CATEGORIES.get(venue, "その他")
        grouped_results[cat].append(venue)

    sections_html = ""
    for cat in CATEGORY_ORDER:
        venues_in_cat = grouped_results[cat]
        if not venues_in_cat:
            continue
            
        sections_html += f'<div class="category-header">{cat} AREA</div>'
        
        for venue in venues_in_cat:
            events = results[venue]
            url = url_map.get(venue, "#") if url_map else "#"
            if isinstance(events, dict):
                events = [events]

            live_events = [e for e in events if isinstance(e, dict) and e.get("has_live")]
            has_error = any("error" in e for e in events if isinstance(e, dict))

            if has_error:
                badge = '<span class="badge badge-error">ERR</span>'
                detail = '<p class="no-live">情報取得エラー</p>'
            elif not live_events:
                badge = '<span class="badge badge-off">—</span>'
                detail = '<p class="no-live">公演なし</p>'
            else:
                badge = '<span class="badge badge-live">LIVE</span>'
                event_parts = []
                for i, info in enumerate(live_events):
                    if len(live_events) > 1:
                        event_parts.append(f'<p class="ev-num">/ {i+1}</p>')
                    if info.get("title"):
                        event_parts.append(f'<p class="ev-title">{info["title"]}</p>')
                    if info.get("artists"):
                        event_parts.append(f'<p class="ev-artists">{" / ".join(info["artists"])}</p>')
                    row = []
                    if info.get("open_start"): row.append(info["open_start"])
                    if info.get("adv_door"):   row.append(info["adv_door"])
                    if row:
                        event_parts.append(f'<p class="ev-meta">{"　".join(row)}</p>')
                    if info.get("remarks"):
                        event_parts.append(f'<p class="ev-meta">{info["remarks"]}</p>')
                detail = "".join(event_parts)

            sections_html += f"""
            <div class="row">
              <div class="row-head">
                <a href="{url}" target="_blank" class="venue-link">{venue}</a>
                {badge}
              </div>
              <div class="row-body">{detail}</div>
            </div>"""

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>今日のライブ</title>
  <link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>🎸</text></svg>">
  <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@700;900&family=Inter:wght@400;500&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{
      --bg: #111110;
      --fg: #f0ece4;
      --muted: #555550;
      --accent: #f5e642;
      --live-fg: #111110;
      --err-bg: #ff4136;
      --rule: rgba(240,236,228,0.1);
    }}
    body {{
      background: var(--bg);
      color: var(--fg);
      font-family: 'Inter', sans-serif;
      font-size: 14px;
      line-height: 1.5;
      min-height: 100vh;
      max-width: 680px;
      margin: 0 auto;
      padding: 0 20px 60px;
    }}
    header {{
      padding: 48px 0 36px;
      border-bottom: 1px solid var(--rule);
    }}
    .site-title {{
      font-family: 'Barlow Condensed', sans-serif;
      font-weight: 900;
      font-size: clamp(3rem, 14vw, 5.5rem);
      line-height: 0.92;
      letter-spacing: -0.02em;
      text-transform: uppercase;
      color: var(--fg);
    }}
    .site-subtitle {{
      margin-top: 14px;
      font-size: 11px;
      letter-spacing: 0.18em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .site-date {{
      display: inline-block;
      margin-top: 4px;
      font-size: 11px;
      letter-spacing: 0.14em;
      color: var(--accent);
    }}
    .category-header {{
      margin-top: 50px;
      font-family: 'Barlow Condensed', sans-serif;
      font-weight: 700;
      font-size: 0.85rem;
      letter-spacing: 0.2em;
      color: var(--muted);
      border-left: 2px solid var(--accent);
      padding-left: 10px;
      margin-bottom: 5px;
    }}
    .row {{
      border-bottom: 1px solid var(--rule);
      padding: 22px 0;
    }}
    .row-head {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
    }}
    .venue-link {{
      font-family: 'Barlow Condensed', sans-serif;
      font-weight: 700;
      font-size: 1.15rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--fg);
      text-decoration: none;
    }}
    .venue-link:hover {{ color: var(--accent); transition: color 0.15s; }}
    .badge {{
      font-family: 'Barlow Condensed', sans-serif;
      font-weight: 700;
      font-size: 0.65rem;
      letter-spacing: 0.12em;
      padding: 2px 6px;
      border-radius: 2px;
    }}
    .badge-live {{ background: var(--accent); color: var(--live-fg); }}
    .badge-off  {{ background: transparent; color: var(--muted); border: 1px solid var(--muted); }}
    .badge-error{{ background: var(--err-bg); color: #fff; }}
    .ev-num {{
      font-family: 'Barlow Condensed', sans-serif;
      font-size: 0.75rem;
      color: var(--accent);
      letter-spacing: 0.1em;
      margin-bottom: 4px;
    }}
    .ev-title {{
      font-family: 'Barlow Condensed', sans-serif;
      font-weight: 700;
      font-size: clamp(1.3rem, 5vw, 1.7rem);
      line-height: 1.1;
      color: var(--fg);
      margin-bottom: 4px;
    }}
    .ev-artists {{
      font-size: 12px;
      color: var(--fg);
      opacity: 0.7;
      margin-bottom: 4px;
    }}
    .ev-meta {{
      font-size: 11px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .no-live {{
      font-size: 12px;
      color: var(--muted);
    }}
    footer {{
      margin-top: 48px;
      font-size: 10px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <header>
    <h1 class="site-title">今日の<br>ライブ</h1>
    <p class="site-subtitle">Tokyo Live Schedule</p>
    <p class="site-date">{date_str}</p>
  </header>
  <main>{sections_html}
  </main>
  <footer>Auto-generated by GitHub Actions &amp; Gemini AI</footer>
</body>
</html>"""
    return html


def save_html(html_content: str):
    """Saves the HTML to docs/index.html for GitHub Pages."""
    os.makedirs("docs", exist_ok=True)
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(html_content)
    print("HTML saved to docs/index.html")

def send_email(subject: str, body: str):
    if not all([EMAIL_SENDER, EMAIL_PASSWORD, EMAIL_RECEIVER]):
        print("Email configuration is incomplete. Skipping.")
        return
    # カンマ区切りで複数の受信者に対応
    receivers = [r.strip() for r in EMAIL_RECEIVER.split(',')]
    msg = MIMEMultipart()
    msg['From'] = EMAIL_SENDER
    msg['To'] = ', '.join(receivers)
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.sendmail(EMAIL_SENDER, receivers, msg.as_string())
        server.quit()
        print(f"Email sent successfully to {len(receivers)} recipient(s).")
    except Exception as e:
        print(f"Failed to send email: {e}")

def send_discord_webhook(message: str):
    if not DISCORD_WEBHOOK_URL:
        print("Discord Webhook URL is not set. Skipping.")
        return
    if len(message) > 2000:
        message = message[:1990] + "...(省略)"
    try:
        response = requests.post(DISCORD_WEBHOOK_URL, json={"content": message})
        response.raise_for_status()
        print("Discord notification sent successfully.")
    except Exception as e:
        print(f"Failed to send Discord notification: {e}")

def main():
    try:
        client = setup_gemini()
    except Exception as e:
        print(e)
        return
        
    today = datetime.date.today()
    print(f"Running scraper for {today}...")
    
    all_results = {}
    
    for venue_name, url in TARGETS.items():
        print(f"Fetching data for {venue_name}...")
        text_content = fetch_website_text(url, venue_name, today)
        
        # TOKIO TOKYO fallback for blank blocking pages or failed requests
        if not text_content or len(text_content) < 50:
            all_results[venue_name] = {"error": "取得失敗 または ブロック回避"}
            continue
            
        print(f"AI parsing for {venue_name}...")
        info = extract_schedule_with_gemini(venue_name, text_content, today, client=client)
        all_results[venue_name] = info
        
        # Crucial delay to prevent hitting free tier rate limits (15 TPM on free models)
        print("Waiting 15 seconds to respect API Rate Limits...")
        time.sleep(15)
            
    print("\nFormatting message...")
    final_message = format_message(all_results, today, url_map=TARGETS)
    
    print("\n--- Message Preview ---")
    print(final_message)
    print("-----------------------\n")
    
    print("\nGenerating HTML for GitHub Pages...")
    html_content = generate_html(all_results, today, url_map=TARGETS)
    save_html(html_content)

    print("Sending notifications...")
    date_str = today.strftime("%Y/%m/%d")
    subject = f"🎸 本日のライブ情報 ({date_str})"
    
    send_email(subject, final_message)
    send_discord_webhook(final_message)
    
    print("Done!")

if __name__ == "__main__":
    main()
