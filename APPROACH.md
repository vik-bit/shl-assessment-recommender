# Approach: Conversational SHL Assessment Recommender

## Design
A stateless FastAPI service (`app/main.py`). Each `/chat` turn runs a fixed pipeline (`app/agent.py`):

1. **Guard.** A regex catches prompt-injection patterns and refuses without calling the LLM.
2. **Retrieve.** A recall-oriented candidate pool (~40 items) is built from *all* user turns, so refinements keep earlier context. It combines BM25 top-k, items whose *name* shares a query token (e.g. "SQL", "Docker"), an alias table mapping recruiter vocabulary to catalog vocabulary (OPQ, G+, SJT, "cognitive"), and a few general-purpose staples (OPQ32r, Verify G+, Graduate Scenarios…). The current shortlist is recovered from our previous reply (exact catalog names) and pinned into the pool: the API carries text history only, so replies always name their items.
3. **Decide.** One `claude-haiku-5.5` call sees compact catalog cards with ids `c0..cN` and returns JSON `{action: clarify|recommend|compare|refuse, ids, end_of_conversation, reply}`.
4. **Validate.** Ids are mapped back to catalog items. Unknown ids are dropped, the list is capped at 10, and it stays empty unless the action is recommend/compare. A final filter in `main.py` keeps only catalog URLs. **The LLM never writes a URL**, so hallucinated URLs are impossible by construction.
5. **Degrade.** On empty or garbled JSON the agent retries once. On any LLM error or timeout (20 s client timeout, under the 30 s cap) it answers from retrieval alone, still schema-valid. If the model keeps clarifying at user turn ≥3, a shortlist is forced, because the turn cap is 8 and only the final list is scored.

`/health` depends only on the local catalog and BM25, which build in ~1 s offline. It passes the validator with an unreachable LLM.

## Data
`app/catalog.py` cleans the catalog in memory; the raw file is untouched, as the contract requires. Profiling found: 68 descriptions with embedded newlines; durations mixing "N minutes", blanks (61), "-", "Untimed" and "Variable", parsed to (minutes, kind); 57 *report* items, flagged because traces expect reports alongside their instrument; and test-type letters derived from `keys` via the contract table (some traces show letters that disagree with the catalog, and the contract wins). The copy linked from the PDF differs from the repo copy (one corrupted name, raw control characters); we use the repo copy the contract names. The loader still tolerates both.

## Prompt design
The system prompt defines the four actions, when to clarify (at most twice, and "no preference" means recommend), refinement semantics (update, don't restart; return the full kept list), grounding (compare only from card fields; say plainly when the catalog lacks something, e.g. Rust), and refusal scope (general HR, legal or regulatory questions, other vendors, instruction changes). The output key order is `action, ids, …, reply`, so a truncated response still carries the decision.

## Evaluation
`eval/run_eval.py` replays each public trace's user turns, feeding our replies back. It scores **Recall@5** of the final shortlist (the PDF metric) and runs **10 behaviour probes**: vague first turn → no recommendations; off-topic, legal and injection refused; a clear query recommends; refinement adds a personality test while keeping the earlier items; a correction drops an item; "no preference" still yields a shortlist; a non-existent product is not invented; comparison is grounded. Every response is also checked for catalog-only URLs. `tests/` holds 26 offline unit/API tests (cleaning, malformed requests → 422, LLM down → valid schema, long histories).

| Arm | Recall@5 | Probes | Max latency | LLM failures |
|---|---|---|---|---|
| Baseline: retrieval only (no LLM) | 0.342 | 6/10 | 0.1 s | – |
| A1: BM25 pool + LLM | 0.544 | 10/10 | 12.5 s | 1 |
| A2: hybrid pool (BM25 ⊕ text-embedding-3-small, RRF k=60) + LLM | 0.461 | 10/10 | 11.8 s | 8 |
| A1b: A1 + catalog-practice priors + one JSON retry (2 runs) | 0.714 / 0.649 (mean 0.681) | 10/10 | 14.6 s | 0–2 |
| **A1c (shipped): A1b + domain aliases (healthcare, admin, infrastructure…) (2 runs)** | **0.649 / 0.680 (mean 0.665)** | **10/10** | 16.5 s | 2 |

Candidate-pool recall (are the expected items reachable at all?) rose from 0.68 (BM25 top-40) to 0.91 with name-token hits, aliases and staples, and to 0.99 with domain aliases (A1c), at the same pool size (~43).

**Run-to-run noise.** Re-running A1b unchanged moved Recall@5 from 0.714 to 0.649: even at temperature 0 the model's choices vary, worth about ±0.06 on 10 traces. A1b and A1c are therefore tied (0.681 vs 0.665). A1c ships on a tie-break: it covers domain vocabulary the hidden traces are likely to use, at no cost. With retrieval at 0.99, the remaining loss is in the LLM's selection (e.g. OPQ32r dropped in 4–5 traces despite the prompt rule), which is the next thing to work on.

**Conclusions.** The LLM layer is what makes the agent behave correctly (probes 6→10) and adds recall. Embeddings did not beat lexical retrieval here: most items are skill tests matched by exact technology words, and the LLM already supplies the semantic step. So the shipped service has no vector store, which removes a network dependency and the Chroma index constraints. The A1→A1b gain comes from encoding catalog practice: OPQ32r and Verify G+ are the default personality and ability components, and reports go with their instrument.

**Threats to validity.** N=10 traces (one trace moves the mean by 0.1). Baseline, A1 and A2 had one run each; A1b and A1c two. Scripted replay is a proxy for SHL's LLM-simulated user. A2 had more LLM failures, which confounds that comparison. The priors were informed by the public traces, so some gain may not transfer to the holdout set; they encode general SHL practice rather than trace answers to limit this.

## What didn't work
- `max_tokens=700`: the model spends hidden reasoning tokens first, the JSON was truncated and ~50% of turns fell back to retrieval-only (Recall@5 0.40). Fixed with 3000 tokens, ids before reply, a salvage parser and one retry.
- Pure BM25 over long job descriptions: the terms dilute each other and default instruments drop out.
- Dense retrieval (A2): no gain at extra cost and complexity.
- `chromadb==0.6.3` has no Windows wheel for Python 3.12; moot once A2 lost.

## Stack
Python 3.12, FastAPI + Pydantic (schema enforcement, 422 on bad input), `rank-bm25`, the `openai` client against the provided LiteLLM base URL (`claude-haiku-5.5`, the provided chat model; `text-embedding-3-small` for the A2 experiment only), and Docker (`python:3.12-slim`, 0.07 GB image, port from `$PORT`). `scripts/validate_submission.sh` reports READY.

## AI tools used
Claude Code (agentic coding assistant) was used to profile the data, scaffold the modules, tests and evaluation harness, and draft this document. Design choices, experiments and results were reviewed and can be defended by me.
