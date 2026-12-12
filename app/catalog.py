"""Load, clean and normalise the SHL product catalog.

The raw file (data/shl_product_catalog.json) is never modified: the contract
requires any committed index to be built from the unmodified catalog. All
cleaning happens in memory here, so the same logic serves the API, the index
builder, the notebook and the tests.

Data issues this module handles (found while profiling the file):
  * 68 descriptions contain embedded newlines / runs of whitespace.
  * Some names carry stray whitespace (the PDF-linked copy even has a newline
    in place of the word "Excel"); we normalise and, if a name is clearly
    broken, rebuild it from the URL slug.
  * `duration` mixes "N minutes", "", "-", "Untimed" and "Variable"; we
    parse it into minutes plus an explicit kind.
  * `keys` (test categories) must map to the contract's letter codes A..S.
  * ~57 items are score *reports* rather than tests the candidate sits;
    flagged so retrieval and the agent can treat them differently.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "shl_product_catalog.json"

# Contract section 4: catalog `keys` value -> test type letter.
KEY_TO_CODE: dict[str, str] = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
CODE_ORDER = "ABCDEKPS"

_WS = re.compile(r"\s+")
_MINUTES = re.compile(r"(\d+)\s*(?:min|minutes?)\b", re.I)
_REPORT = re.compile(r"\breport\b", re.I)


def clean_text(value: object) -> str:
    """Collapse all whitespace (incl. newlines/tabs) to single spaces and strip."""
    if not isinstance(value, str):
        return ""
    return _WS.sub(" ", value).strip()


def clean_list(values: object) -> list[str]:
    """Clean each string, drop empties and duplicates, keep first-seen order."""
    if not isinstance(values, list):
        return []
    out: list[str] = []
    for v in values:
        c = clean_text(v)
        if c and c not in out:
            out.append(c)
    return out


def slug_of(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


def name_from_slug(slug: str) -> str:
    """Best-effort readable name from a URL slug, used only to repair broken names."""
    words = slug.replace("-", " ").split()
    small = {"and", "of", "the", "for", "in", "to", "a"}
    out = []
    for w in words:
        if w == "new":
            out.append("(New)")
        elif w in small:
            out.append(w)
        elif len(w) <= 3 and w.isalpha() and w not in {"net", "java"}:
            out.append(w.upper())
        else:
            out.append(w.capitalize())
    return " ".join(out)


def repair_name(raw_name: object, url: str) -> str:
    """Normalise whitespace; if the raw name had a line break (scrape artefact),
    fill in any slug word that the name is missing."""
    name = clean_text(raw_name)
    raw = raw_name if isinstance(raw_name, str) else ""
    if not name:
        return name_from_slug(slug_of(url))
    if "\n" in raw:
        slug_words = [w for w in slug_of(url).split("-") if w != "new"]
        have = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", name)}
        missing = [w for w in slug_words if w.lower() not in have]
        if missing:
            # Insert missing words after the first token (e.g. "Microsoft 365" -> "Microsoft Excel 365").
            first, _, rest = name.partition(" ")
            name = " ".join([first, *(w.capitalize() for w in missing), rest]).strip()
    return name


def parse_duration(raw: object) -> tuple[int | None, str]:
    """Return (minutes, kind). kind is one of: fixed, untimed, variable, unknown."""
    text = clean_text(raw)
    low = text.lower()
    m = _MINUTES.search(text) or re.search(r"=\s*(\d+)", text)
    if m:
        return int(m.group(1)), "fixed"
    if text.isdigit():
        return int(text), "fixed"
    if "untimed" in low:
        return None, "untimed"
    if "variable" in low:
        return None, "variable"
    return None, "unknown"


def keys_to_test_type(keys: Iterable[str]) -> str:
    """Contract-format letter codes, e.g. 'C, K'. Unknown keys are ignored."""
    codes = {KEY_TO_CODE[k] for k in keys if k in KEY_TO_CODE}
    return ", ".join(c for c in CODE_ORDER if c in codes)


@dataclass(frozen=True)
class Assessment:
    id: str
    name: str
    url: str
    slug: str
    description: str
    keys: tuple[str, ...]
    test_type: str
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration_minutes: int | None
    duration_kind: str
    remote: bool
    adaptive: bool
    is_report: bool
    raw: dict = field(repr=False, compare=False, hash=False, default_factory=dict)

    def search_text(self) -> str:
        """The text we index (BM25 + embeddings). Kept compact and factual: the
        fields a recruiter's words are most likely to match."""
        parts = [
            f"Name: {self.name}",
            f"Test type: {', '.join(self.keys)}",
            f"Description: {self.description}",
        ]
        if self.job_levels:
            parts.append(f"Job levels: {', '.join(self.job_levels)}")
        if self.duration_minutes is not None:
            parts.append(f"Duration: {self.duration_minutes} minutes")
        elif self.duration_kind in ("untimed", "variable"):
            parts.append(f"Duration: {self.duration_kind}")
        if self.languages:
            parts.append(f"Languages: {', '.join(self.languages)}")
        if self.is_report:
            parts.append("Format: score report generated from another assessment")
        return "\n".join(parts)

    def card(self) -> dict:
        """Compact, grounded fact sheet for the LLM prompt."""
        return {
            "name": self.name,
            "url": self.url,
            "test_type": self.test_type,
            "categories": list(self.keys),
            "duration": (
                f"{self.duration_minutes} min" if self.duration_minutes is not None else self.duration_kind
            ),
            "job_levels": list(self.job_levels),
            "languages": list(self.languages)[:8] + (["..."] if len(self.languages) > 8 else []),
            "adaptive": self.adaptive,
            "is_report": self.is_report,
            "description": self.description,
        }

    def recommendation(self) -> dict:
        """Exactly the three keys the API contract allows."""
        return {"name": self.name, "url": self.url, "test_type": self.test_type}


def normalise_record(r: dict) -> Assessment | None:
    """Turn one raw record into an Assessment; return None if it is unusable
    (no link or no name/slug), so one bad record never breaks startup."""
    url = clean_text(r.get("link"))
    if not url.startswith("https://www.shl.com/"):
        return None
    if not url.endswith("/"):
        url += "/"
    name = repair_name(r.get("name"), url)
    keys = tuple(k for k in clean_list(r.get("keys")) if k in KEY_TO_CODE)
    minutes, kind = parse_duration(r.get("duration") or r.get("duration_raw"))
    return Assessment(
        id=clean_text(r.get("entity_id")) or slug_of(url),
        name=name,
        url=url,
        slug=slug_of(url),
        description=clean_text(r.get("description")) or name,
        keys=keys,
        test_type=keys_to_test_type(keys),
        job_levels=tuple(clean_list(r.get("job_levels"))),
        languages=tuple(clean_list(r.get("languages"))),
        duration_minutes=minutes,
        duration_kind=kind,
        remote=clean_text(r.get("remote")).lower() == "yes",
        adaptive=clean_text(r.get("adaptive")).lower() == "yes",
        is_report=bool(_REPORT.search(name)),
        raw=r,
    )


def load_raw(path: Path | str = CATALOG_PATH) -> list[dict]:
    # strict=False tolerates raw control characters inside strings (the copy
    # served from the PDF link has them; the repo copy does not).
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text, strict=False)
    if not isinstance(data, list):
        raise ValueError("catalog must be a JSON array of records")
    return data


@dataclass
class Catalog:
    items: list[Assessment]

    def __post_init__(self) -> None:
        self.by_url = {a.url: a for a in self.items}
        self.by_id = {a.id: a for a in self.items}

    def __len__(self) -> int:
        return len(self.items)

    def get(self, url: str) -> Assessment | None:
        u = url.strip()
        return self.by_url.get(u) or self.by_url.get(u + "/")

    def is_valid_url(self, url: str) -> bool:
        return self.get(url) is not None


def build_catalog(records: list[dict]) -> Catalog:
    seen: set[str] = set()
    items: list[Assessment] = []
    for r in records:
        a = normalise_record(r) if isinstance(r, dict) else None
        if a is None or a.url in seen:  # drop unusable rows and duplicate URLs
            continue
        seen.add(a.url)
        items.append(a)
    return Catalog(items)


@lru_cache(maxsize=1)
def get_catalog(path: str = str(CATALOG_PATH)) -> Catalog:
    return build_catalog(load_raw(path))
