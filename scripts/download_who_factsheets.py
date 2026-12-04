"""Download WHO fact sheets as PDFs into the data/ folder.

Setup (once):
    pip install playwright
    playwright install chromium

Run from the project root:
    python scripts/download_who_factsheets.py

Then rebuild the knowledge base:
    rmdir /s /q chroma_db
    python src/ingest.py
"""
import pathlib
import re
import time

from playwright.sync_api import sync_playwright

INDEX = "https://www.who.int/news-room/fact-sheets"
OUT = pathlib.Path("data")

# Leave empty to download everything (~240 sheets, 5-10 minutes).
# Or list words to download only matching sheets, e.g. ["diabetes", "hypertension", "asthma"]
ONLY = ["diabetes", "hypertension", "asthma", "stroke", "dengue"]


def main():
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(INDEX, wait_until="networkidle", timeout=90000)
        hrefs = page.eval_on_selector_all(
            "a[href*='/news-room/fact-sheets/detail/']",
            "els => els.map(e => e.href)",
        )
        links = sorted({h.split("#")[0].split("?")[0] for h in hrefs})
        if ONLY:
            links = [u for u in links if any(w.lower() in u.lower() for w in ONLY)]
        print(f"Found {len(links)} fact sheets.")

        for i, url in enumerate(links, 1):
            slug = url.rstrip("/").split("/")[-1]
            name = re.sub(r"[^A-Za-z0-9._-]", "-", slug)
            target = OUT / f"WHO-{name}.pdf"
            if target.exists():
                print(f"[{i}/{len(links)}] skip {target.name}")
                continue
            try:
                page.goto(url, wait_until="networkidle", timeout=90000)
                page.pdf(path=str(target), format="A4")
                print(f"[{i}/{len(links)}] saved {target.name}")
            except Exception as e:
                print(f"[{i}/{len(links)}] FAILED {url}: {e}")
            time.sleep(1)  # be polite to the WHO server

        browser.close()
    print("Done. Now run: rmdir /s /q chroma_db  and  python src/ingest.py")


if __name__ == "__main__":
    main()
