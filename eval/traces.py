"""Parse sample_cases/*.md into (user turns, final expected URLs)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load_traces():
    out = []
    for f in sorted((ROOT / "sample_cases").glob("*.md"), key=lambda p: int(p.stem[1:])):
        t = f.read_text(encoding="utf-8")
        users = [re.sub(r"^>\s?", "", b, flags=re.M).strip()
                 for b in re.findall(r"\*\*User\*\*\s*\n\n((?:>.*\n?)+)", t)]
        tables = re.split(r"### Turn", t)
        last_urls = []
        for block in tables:
            urls = re.findall(r"<(https://www\.shl\.com[^>]+)>", block)
            if urls:
                last_urls = urls
        out.append({"id": f.stem, "user_turns": users, "expected": last_urls})
    return out
