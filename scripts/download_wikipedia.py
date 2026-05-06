#!/usr/bin/env python3
"""
Download Wikipedia articles and save to rag/wikipedia/ for RAG.
Uses Simple English Wikipedia (smaller, ~2000 articles) by default.
"""
import os
import re
from pathlib import Path

# Default: 2000 articles. Increase for more data (e.g. 10000).
NUM_ARTICLES = int(os.environ.get("WIKI_ARTICLES", "2000"))
# Use "20231101.simple" for Simple English (smaller) or "20231101.en" for full
WIKI_CONFIG = os.environ.get("WIKI_CONFIG", "20231101.simple")

OUTPUT_DIR = Path(__file__).parent.parent / "rag" / "wikipedia"


def clean_text(text: str) -> str:
    """Remove excess whitespace and very short lines."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def main():
    print("Loading Wikipedia dataset (first {} articles)...".format(NUM_ARTICLES))
    from datasets import load_dataset

    ds = load_dataset(
        "wikimedia/wikipedia",
        WIKI_CONFIG,
        split=f"train[:{NUM_ARTICLES}]",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Saving {len(ds)} articles to {OUTPUT_DIR}...")
    saved = 0
    for i, row in enumerate(ds):
        title = row.get("title", "untitled")
        text = row.get("text", "")
        if not text or len(text) < 100:
            continue
        # Safe filename
        safe = re.sub(r'[<>:"/\\|?*]', "_", title)[:80]
        path = OUTPUT_DIR / f"{saved:05d}_{safe}.txt"
        content = f"# {title}\n\n{clean_text(text)}"
        path.write_text(content, encoding="utf-8")
        saved += 1
        if saved % 200 == 0:
            print(f"  ... {saved} articles saved")

    files = list(OUTPUT_DIR.glob("*.txt"))
    print(f"Done. Saved {len(files)} articles to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
