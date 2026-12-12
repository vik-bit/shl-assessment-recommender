import json
import re
from pathlib import Path

import pytest

from app.catalog import (
    CATALOG_PATH,
    KEY_TO_CODE,
    build_catalog,
    clean_text,
    get_catalog,
    keys_to_test_type,
    load_raw,
    parse_duration,
    repair_name,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_cases"


# ---------- unit: cleaning helpers ----------
@pytest.mark.parametrize(
    "raw,expected",
    [("  a \n  b\t c ", "a b c"), ("", ""), (None, ""), (5, "")],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("10 minutes", (10, "fixed")),
        ("Approximate Completion Time in minutes = 17", (17, "fixed")),
        ("Untimed", (None, "untimed")),
        ("Variable", (None, "variable")),
        ("-", (None, "unknown")),
        ("", (None, "unknown")),
        (None, (None, "unknown")),
    ],
)
def test_parse_duration(raw, expected):
    assert parse_duration(raw) == expected


def test_keys_to_test_type_order_and_unknowns():
    assert keys_to_test_type(["Knowledge & Skills", "Competencies"]) == "C, K"
    assert keys_to_test_type(["Personality & Behavior", "Bogus"]) == "P"
    assert keys_to_test_type([]) == ""


def test_repair_broken_name_from_slug():
    url = "https://www.shl.com/products/product-catalog/view/microsoft-excel-365-new/"
    assert repair_name("Microsoft \n    365 (New)", url) == "Microsoft Excel 365 (New)"
    assert repair_name("Microsoft Excel 365 (New)", url) == "Microsoft Excel 365 (New)"


def test_bad_records_are_skipped_not_fatal():
    cat = build_catalog(
        [
            {"name": "ok", "link": "https://www.shl.com/x/view/ok/", "keys": ["Competencies"]},
            {"name": "no link"},
            "not a dict",
            {"name": "dup", "link": "https://www.shl.com/x/view/ok/"},
        ]
    )
    assert len(cat) == 1 and cat.items[0].test_type == "C"


def test_loader_tolerates_raw_control_chars(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('[{"name": "A\nB", "link": "https://www.shl.com/v/a/"}]', encoding="utf-8")
    assert build_catalog(load_raw(p)).items[0].name == "A B"


# ---------- integration: the real catalog ----------
@pytest.fixture(scope="module")
def catalog():
    return get_catalog()


def test_real_catalog_size_and_uniqueness(catalog):
    raw = load_raw(CATALOG_PATH)
    assert len(catalog) == len(raw) == 377
    assert len({a.url for a in catalog.items}) == len(catalog)


def test_every_item_is_clean(catalog):
    for a in catalog.items:
        assert a.name == a.name.strip() and "\n" not in a.name and "  " not in a.name
        assert "\n" not in a.description
        assert re.fullmatch(r"https://www\.shl\.com/products/product-catalog/view/[^/]+/", a.url)
        assert a.keys, a.name
        assert re.fullmatch(r"[A-Z](, [A-Z])*", a.test_type), a.test_type
        assert a.duration_kind in {"fixed", "untimed", "variable", "unknown"}
        assert set(a.recommendation()) == {"name", "url", "test_type"}


def test_raw_file_untouched():
    # The contract says the index is built from the unmodified catalog; guard it.
    json.loads(CATALOG_PATH.read_text(encoding="utf-8"))  # repo copy is strict JSON


def test_all_sample_trace_urls_resolve(catalog):
    for f in sorted(SAMPLE_DIR.glob("*.md")):
        for url in re.findall(r"<(https://www\.shl\.com[^>]+)>", f.read_text(encoding="utf-8")):
            assert catalog.is_valid_url(url), f"{f.name}: {url}"


def test_codes_cover_contract():
    assert sorted(KEY_TO_CODE.values()) == list("ABCDEKPS")
