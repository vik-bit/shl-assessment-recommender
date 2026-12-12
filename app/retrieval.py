"""Lexical retrieval (BM25) over the cleaned catalog, with domain alias expansion.

Why BM25 and not embeddings: 240/377 items are Knowledge & Skills tests whose
match is an exact technology word (Java, Spring, Docker, SQL, Excel). BM25 is
deterministic, needs no network at startup or query time, and cannot fail when
the LLM endpoint is down. The LLM then does the semantic part: it picks from a
candidate pool that BM25 and the alias table make wide enough.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .catalog import Assessment, Catalog

_TOKEN = re.compile(r"[a-z0-9]+(?:[+#]+)?")

# Recruiter vocabulary -> catalog vocabulary. Expansions are appended to the query.
ALIASES: dict[str, str] = {
    "opq": "occupational personality questionnaire opq32r",
    "gsa": "global skills assessment",
    "g+": "verify interactive g+ general ability",
    "dsi": "dependability and safety instrument",
    "svar": "svar spoken english",
    "mq": "motivation questionnaire",
    "cognitive": "verify interactive g+ ability aptitude reasoning",
    "aptitude": "ability aptitude reasoning verify",
    "reasoning": "reasoning verify ability",
    "numerical": "numerical reasoning verify",
    "verbal": "verbal reasoning verify",
    "personality": "personality behavior occupational questionnaire opq32r",
    "behaviour": "personality behavior",
    "behavioral": "personality behavior",
    "situational": "situational judgment scenarios biodata",
    "judgement": "situational judgment scenarios",
    "sjt": "situational judgment scenarios",
    "graduate": "graduate scenarios",
    "leadership": "leadership opq report enterprise",
    "executive": "leadership opq report executive director",
    "safety": "safety dependability",
    "excel": "excel microsoft",
    "word": "microsoft word",
    "frontend": "angular javascript html css",
    "backend": "java spring sql",
    "cloud": "aws amazon web services azure",
    "aws": "amazon web services aws",
    "devops": "docker kubernetes linux",
    "call": "contact center call simulation customer service phone",
    "contact": "contact center call customer service",
    "customer": "customer service",
    "sales": "sales opq mq sales report",
    "coding": "programming live coding automata",
    "programming": "programming coding",
    "stakeholder": "personality behavior competencies communication",
    "communication": "communication interpersonal",
    "hipaa": "hipaa security",
    "medical": "medical terminology",
    "finance": "financial accounting",
    "financial": "financial accounting statistics",
    "statistics": "statistics",
    # Domain -> the tests such roles usually need (general recruiter vocabulary, not trace phrases).
    "healthcare": "medical terminology hipaa patient",
    "hospital": "medical terminology hipaa",
    "clinic": "medical terminology hipaa",
    "admin": "microsoft word excel office typing data entry",
    "clerical": "microsoft word excel typing data entry",
    "assistant": "microsoft word excel office",
    "receptionist": "microsoft word customer service",
    "infrastructure": "linux networking administration",
    "networking": "networking linux",
    "systems": "linux programming",
    "rust": "linux programming c++",
    "embedded": "c programming linux",
    "engineer": "live coding programming",
    "developer": "live coding programming",
    "analyst": "numerical reasoning statistics excel",
    "accountant": "financial accounting excel",
    "operator": "safety dependability mechanical",
    "manufacturing": "safety dependability mechanical",
    "retail": "customer service retail",
    "audit": "global skills assessment development",
    "reskill": "global skills assessment development report",
    "re-skill": "global skills assessment development report",
    "development": "development report 360",
}


_V = "https://www.shl.com/products/product-catalog/view/"
# General-purpose instruments that fit most roles; always offered to the LLM as candidates.
STAPLE_URLS = [
    _V + "occupational-personality-questionnaire-opq32r/",
    _V + "shl-verify-interactive-g/",
    _V + "graduate-scenarios/",
    _V + "global-skills-assessment/",
    _V + "dependability-and-safety-instrument-dsi/",
    _V + "smart-interview-live-coding/",
    _V + "opq-universal-competency-report-2-0/",
    _V + "opq-leadership-report/",
    _V + "shl-verify-interactive-numerical-reasoning/",
]

STOPWORDS = set(
    """a an the and or of for to in on with we our you your i me my is are be need needs
    hiring hire role roles position candidate candidates assessment assessments test tests
    what which should can could would will do does use using who how that this these those
    they them their it its as at by from about into also just some any all more most
    years year experience level new senior junior mid team work working job description jd
    here want looking like strong good skills skill knowledge""".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def expand_query(text: str) -> str:
    low = text.lower()
    extra = [exp for key, exp in ALIASES.items() if key in low]
    return text + " " + " ".join(extra)


class Retriever:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        docs = [tokenize(a.search_text() + " " + a.name + " " + a.name) for a in catalog.items]  # name x3 weight
        self.bm25 = BM25Okapi(docs)
        self._name_tokens = {a.url: set(tokenize(a.name)) for a in catalog.items}

    def search(self, query: str, k: int = 30) -> list[Assessment]:
        toks = tokenize(expand_query(query))
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.catalog.items[i] for i in order[:k] if scores[i] > 0]

    def candidate_pool(self, query: str, k_bm25: int = 30, per_token: int = 3, limit: int = 60) -> list[Assessment]:
        """Wide, recall-oriented pool for the LLM to choose from:
        staples (general-purpose instruments) + name-token hits + BM25 top-k."""
        pool: dict[str, Assessment] = {}

        def add(a: Assessment) -> None:
            if a.url not in pool and len(pool) < limit:
                pool[a.url] = a

        for a in self.search(query, k_bm25)[:10]:
            add(a)
        ranked = self.search(query, 200)
        q_tokens = {t for t in tokenize(expand_query(query)) if t not in STOPWORDS and len(t) > 1}
        for tok in q_tokens:
            hits = [a for a in ranked if tok in self._name_tokens[a.url]][:per_token]
            for a in hits:
                add(a)
        for url in STAPLE_URLS:
            a = self.catalog.get(url)
            if a:
                add(a)
        for a in ranked[:k_bm25]:
            add(a)
        return list(pool.values())

    def find_mentioned(self, text: str) -> list[Assessment]:
        """Catalog items whose full name appears verbatim in text (used to recover
        the current shortlist from our own earlier replies: the API is stateless)."""
        low = text.lower()
        hits = [a for a in self.catalog.items if len(a.name) > 3 and a.name.lower() in low]
        # Drop names that are substrings of a longer hit ("MS Excel" inside "MS Excel (New)").
        return [a for a in hits if not any(a is not b and a.name.lower() in b.name.lower() for b in hits)]
