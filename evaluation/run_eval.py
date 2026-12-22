"""
RAGAS Evaluation Harness — evaluation/run_eval.py

Runs the curated eval set (evaluation/eval_dataset.json) through the full
agent pipeline, then scores each answer with RAGAS metrics:

  - faithfulness       (answer grounded in retrieved evidence)   [no reference needed]
  - answer_relevancy   (answer addresses the question)           [no reference needed]
  - context_precision  (retrieved chunks are relevant)           [uses reference]
  - context_recall     (retrieval captured what reference needs) [uses reference]

Judge: OpenAI gpt-4o-mini — deliberately a DIFFERENT model family from the
pipeline's Claude, to avoid self-grading bias.

Two phases, with the pipeline outputs cached to disk between them, so a RAGAS
failure never loses the (expensive) pipeline answers:
  Phase A: pipeline run  -> results/answers_<ts>.json
  Phase B: RAGAS scoring -> results/eval_<ts>.json + results/eval_<ts>.md

Usage:
    python -m evaluation.run_eval                  # full 30-question run
    python -m evaluation.run_eval --limit 3        # cheap smoke test
    python -m evaluation.run_eval --ids med_anon_02,policy_01
    python -m evaluation.run_eval --skip-pipeline results/answers_X.json
                                                   # re-score cached answers only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"),
            override=True)

# MUST precede any ragas import (see module docstring there)
import evaluation.ragas_compat  # noqa: F401

import warnings
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)
for noisy in ["httpx", "qdrant_client", "sentence_transformers", "openai", "urllib3",
              "instructor", "ragas"]:
    logging.getLogger(noisy).setLevel(logging.ERROR)

EVAL_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET     = os.path.join(EVAL_DIR, "eval_dataset.json")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")

JUDGE_MODEL = "gpt-4o-mini"
JUDGE_EMBED = "text-embedding-3-small"
# Parallel RAGAS scorings. Phase B (judging) is ~88% of a full run — 1614s of 1827s
# on the 10-question gate — so this knob, not the pipeline, decides whether a wider
# gate is affordable. Env-overridable so CI can tune it without a code change, and so
# it can be dialled back if the judge starts rate-limiting.
CONCURRENCY = int(os.getenv("MEDDOCAI_EVAL_CONCURRENCY", "12"))

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

# --- R12: RAGAS's noncommittal veto vs. a safety-critical product -------------
# RAGAS AnswerRelevancy forces a hard 0.0 when its judge flags an answer as
# "noncommittal". This product is REQUIRED to tell users to consult a clinician,
# and the Answer Generator ends some answers with a refusal-to-advise clause. The
# judge reads that clause as evasion and zeroes the score for an otherwise
# excellent answer - MEASURED, not assumed:
#
#   med_anon_02 "What is the most serious warning for metformin?"
#     -> correct boxed-warning answer, faithfulness 0.9412, relevancy 0.0000
#   med_anon_07 "What is the boxed warning for clopidogrel?"
#     -> correct CYP2C19 answer,       faithfulness 0.9524, relevancy 0.0000
#
# The zero is DETERMINISTIC, not flaky: five re-scores of the same answer returned
# 0.0 five times (a healthy row returned 0.9465 five times), so retrying cannot
# help. Removing ONLY the trailing refusal clause - 10.5% and 6.3% of the text -
# moved them to 0.9703 and 0.9203, which is what proves the veto is firing on the
# hedge rather than on relevance.
#
# Why this matters beyond one metric: 0.0 is a valid float, so every fail-closed
# guard here passed it through, and it silently decided a REQUIRED CI gate. Across
# three runs of the same 20 questions the zero count was 4, 0 and 2, flipping the
# verdict FAIL / PASS / FAIL on essentially unchanged code.
NONCOMMITTAL_EPS = 1e-9      # RAGAS emits an exact 0.0 for the noncommittal veto
HEDGE_MIN_KEEP_FRAC = 0.65   # refuse to strip if the hedge is most of the answer

# Deliberately narrow: only first-person refusals TO ADVISE. It must not match
# "talk to your doctor" or "this is not medical advice" (ordinary disclaimers that
# do not trip the veto), and must not touch clinical content.
_SAFETY_HEDGE_RE = re.compile(
    r"(?:^|(?<=[.\n]))[^.\n]*\b(?:"
    r"I can(?:'|’)?t advise|I cannot advise|I(?:'|’)?m not able to advise"
    r"|I am not able to advise|I(?:'|’)?m unable to advise|I am unable to advise"
    r"|I can(?:'|’)?t tell you whether|I(?:'|’)?m not able to recommend"
    r"|I am not able to recommend"
    r")\b[^.]*\.?",
    re.IGNORECASE,
)


def strip_safety_hedge(text: str) -> str:
    """Remove first-person refusal-to-advise clauses, leaving clinical content."""
    return _SAFETY_HEDGE_RE.sub("", text or "").strip()


# ---------------------------------------------------------------------------
# Dataset loading + patient resolution
# ---------------------------------------------------------------------------

def load_dataset(limit: int | None, ids: list[str] | None) -> list[dict]:
    with open(DATASET, encoding="utf-8") as f:
        data = json.load(f)
    questions = data["questions"]
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    if limit:
        questions = questions[:limit]
    return questions


def resolve_patients(questions: list[dict]) -> dict[str, dict]:
    """Map patient name-prefixes used in the dataset to full patient contexts.

    Short-circuits when no selected question needs a patient. This matters for CI:
    data/ is gitignored, so opening MedDocDB on a runner would create an empty
    SQLite file and then fail on `no such table: patient_summaries` — even for a
    subset (e.g. med_anon) that never touches patient data.
    """
    needed = {q["patient"] for q in questions if q.get("patient")}
    if not needed:
        return {}

    from ingestion.sqlite_loader import MedDocDB
    db = MedDocDB("data/meddocai.db")
    # Collect ALL matches per prefix, then insist on exactly one. The previous
    # version assigned resolved[prefix] on every match, so a second patient sharing
    # a given name silently won and an eval question was scored against the wrong
    # record — with a hand-verified reference, producing a confidently wrong number
    # and no error. Expanding the demo cohort produced exactly that collision
    # ("Arlie395" matching both Abbott509_Arlie395 and Bogan983_Arlie395), so this
    # is a real failure mode, not a hypothetical one. Fail loudly instead.
    matches: dict[str, list[dict]] = {prefix: [] for prefix in needed}
    for p in db.list_patients():
        for prefix in needed:
            if p["name"].startswith(prefix):
                matches[prefix].append(p)

    missing = sorted(prefix for prefix, ms in matches.items() if not ms)
    if missing:
        raise RuntimeError(f"Patients not found in DB: {missing}")

    ambiguous = {prefix: [m["name"] for m in ms]
                 for prefix, ms in matches.items() if len(ms) > 1}
    if ambiguous:
        raise RuntimeError(
            "Ambiguous patient prefixes — an eval question would be scored against "
            f"an arbitrary one of these: {ambiguous}"
        )

    return {prefix: db.get_patient(ms[0]["patient_id"])
            for prefix, ms in matches.items()}


# ---------------------------------------------------------------------------
# Phase A — run the pipeline
# ---------------------------------------------------------------------------

def run_pipeline_phase(questions: list[dict], ts: str,
                       results_dir: str = RESULTS_DIR) -> list[dict]:
    """Run each question through the agent pipeline. Caches results to disk."""
    from graph.pipeline import answer_query

    patients = resolve_patients(questions)
    rows: list[dict] = []
    t_total = time.time()

    print(f"\nPhase A — pipeline run ({len(questions)} questions)")
    print("-" * 60)

    for i, q in enumerate(questions, 1):
        ctx = patients.get(q["patient"]) if q.get("patient") else None
        t0 = time.time()
        try:
            final = answer_query(
                q["question"],
                patient_context=ctx,
                user_role=q.get("user_role", "anonymous"),
            )
            row = {
                "id":        q["id"],
                "category":  q["category"],
                "question":  q["question"],
                "reference": q["reference"],
                "answer":    final.get("answer", ""),
                "contexts":  [e.text for e in final.get("filtered_evidence", [])],
                "intent":    final.get("intent", ""),
                "iterations": final.get("iteration", 0),
                "review_passed": final.get("review_passed", False),
                "latency_s": round(time.time() - t0, 1),
                "error":     None,
            }
        except Exception as e:
            row = {
                "id": q["id"], "category": q["category"], "question": q["question"],
                "reference": q["reference"], "answer": "", "contexts": [],
                "intent": "", "iterations": 0, "review_passed": False,
                "latency_s": round(time.time() - t0, 1), "error": str(e)[:200],
            }
        rows.append(row)
        status = "ERR" if row["error"] else f"{row['latency_s']:>5.1f}s  iter={row['iterations']}"
        print(f"  [{i:>2}/{len(questions)}] {q['id']:<14} {status}")

    os.makedirs(results_dir, exist_ok=True)
    cache_path = os.path.join(results_dir, f"answers_{ts}.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\nPipeline outputs cached -> {cache_path}")
    print(f"Phase A total: {time.time() - t_total:.0f}s")
    return rows


# ---------------------------------------------------------------------------
# Phase B — RAGAS scoring
# ---------------------------------------------------------------------------

async def score_phase(rows: list[dict]) -> list[dict]:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.embeddings import embedding_factory
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness,
    )

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    # max_tokens raised: faithfulness decomposes long answers into many claims and
    # the default output budget truncated on big drug-label questions.
    llm = llm_factory(JUDGE_MODEL, client=client, max_tokens=8192)
    emb = embedding_factory("openai", model=JUDGE_EMBED, client=client)

    m_faith = Faithfulness(llm=llm)
    m_rel   = AnswerRelevancy(llm=llm, embeddings=emb)
    m_prec  = ContextPrecision(llm=llm)
    m_rec   = ContextRecall(llm=llm)

    sem = asyncio.Semaphore(CONCURRENCY)

    async def _safe(coro_fn):
        """coro_fn: zero-arg callable returning a fresh coroutine (enables retry)."""
        last_err = ""
        for attempt in range(2):           # one retry on transient judge errors
            try:
                res = await coro_fn()
                return round(float(res.value), 4)
            except Exception as e:
                last_err = str(e)[:80]
                await asyncio.sleep(2)
        return f"error: {last_err}"

    async def score_row(row: dict) -> None:
        async with sem:
            q, ans, ctxs, ref = (row["question"], row["answer"],
                                 row["contexts"], row["reference"])
            scores: dict = {}
            if row["error"] or not ans:
                row["scores"] = {m: None for m in METRICS}
                return
            if ctxs:
                scores["faithfulness"] = await _safe(
                    lambda: m_faith.ascore(user_input=q, response=ans, retrieved_contexts=ctxs))
                scores["context_precision"] = await _safe(
                    lambda: m_prec.ascore(user_input=q, reference=ref, retrieved_contexts=ctxs))
                scores["context_recall"] = await _safe(
                    lambda: m_rec.ascore(user_input=q, retrieved_contexts=ctxs, reference=ref))
            else:
                scores["faithfulness"] = None
                scores["context_precision"] = None
                scores["context_recall"] = None
            # answer_relevancy, with the R12 noncommittal guard (see the top of
            # this file). The raw value is ALWAYS kept so nothing is hidden.
            raw = await _safe(lambda: m_rel.ascore(user_input=q, response=ans))
            scores["answer_relevancy"] = raw
            if isinstance(raw, (int, float)) and raw <= NONCOMMITTAL_EPS:
                stripped = strip_safety_hedge(ans)
                if stripped and len(stripped) >= HEDGE_MIN_KEEP_FRAC * len(ans):
                    adj = await _safe(
                        lambda: m_rel.ascore(user_input=q, response=stripped))
                    if isinstance(adj, (int, float)) and adj > NONCOMMITTAL_EPS:
                        scores["answer_relevancy"] = adj
                        scores["answer_relevancy_raw"] = raw
                        scores["relevancy_hedge_adjusted"] = True
                        print(f"  [R12] {row['id']}: relevancy 0.0 -> {adj} after "
                              f"removing a refusal-to-advise clause "
                              f"({100 * (1 - len(stripped) / len(ans)):.1f}% of text)")
                else:
                    # Mostly hedge => genuinely noncommittal. KEEP the 0.0; a
                    # refusal must be allowed to score as a refusal.
                    scores["relevancy_hedge_adjusted"] = False
            row["scores"] = scores

    print(f"\nPhase B — RAGAS scoring (judge={JUDGE_MODEL}, "
          f"concurrency={CONCURRENCY})")
    print("-" * 60)
    t0 = time.time()
    await asyncio.gather(*(score_row(r) for r in rows))
    print(f"Phase B total: {time.time() - t0:.0f}s")
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _numeric(values: list) -> list[float]:
    return [v for v in values if isinstance(v, (int, float))]


def _pipeline_model() -> str:
    """Read the model from the pipeline rather than restating it.

    This line was a hardcoded string and silently went stale when Sonnet 4.5 was
    retired, labelling fresh reports with a model that no longer exists.
    """
    try:
        from agents.llm import CLAUDE_MODEL
        return CLAUDE_MODEL
    except Exception:                                    # noqa: BLE001
        return "unknown"


def build_report(rows: list[dict], ts: str,
                 results_dir: str = RESULTS_DIR) -> tuple[str, dict]:
    """Write JSON + markdown reports. Returns (markdown, summary dict)."""
    # Aggregates: overall + per category
    def agg(subset: list[dict]) -> dict:
        out = {}
        for m in METRICS:
            vals = _numeric([r.get("scores", {}).get(m) for r in subset])
            out[m] = round(sum(vals) / len(vals), 4) if vals else None
        return out

    categories = sorted({r["category"] for r in rows})
    summary = {
        "timestamp": ts,
        "judge_model": JUDGE_MODEL,
        "n_questions": len(rows),
        "overall": agg(rows),
        "by_category": {c: agg([r for r in rows if r["category"] == c])
                        for c in categories},
    }

    os.makedirs(results_dir, exist_ok=True)
    json_path = os.path.join(results_dir, f"eval_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2, ensure_ascii=False)

    # Markdown report
    lines = [
        f"# MedDocAI RAGAS Evaluation — {ts}",
        "",
        f"- Questions: **{len(rows)}**   Judge: **{JUDGE_MODEL}**   "
        f"Pipeline model: {_pipeline_model()}",
        "",
        "## Overall scores",
        "",
        "| Metric | Score |",
        "|--------|------:|",
    ]
    for m in METRICS:
        v = summary["overall"][m]
        lines.append(f"| {m} | {v if v is not None else 'n/a'} |")

    lines += ["", "## By category", "",
              "| Category | " + " | ".join(METRICS) + " |",
              "|----------|" + "------:|" * len(METRICS)]
    for c in categories:
        vals = [summary["by_category"][c][m] for m in METRICS]
        lines.append(f"| {c} | " + " | ".join(
            str(v) if v is not None else "n/a" for v in vals) + " |")

    lines += ["", "## Per-question", "",
              "| id | faith | relev | prec | recall | iter | latency |",
              "|----|------:|------:|-----:|-------:|-----:|--------:|"]
    for r in rows:
        s = r.get("scores", {})
        def fmt(m):
            v = s.get(m)
            return f"{v:.2f}" if isinstance(v, (int, float)) else "—"
        lines.append(
            f"| {r['id']} | {fmt('faithfulness')} | {fmt('answer_relevancy')} | "
            f"{fmt('context_precision')} | {fmt('context_recall')} | "
            f"{r['iterations']} | {r['latency_s']}s |")

    md = "\n".join(lines)
    md_path = os.path.join(results_dir, f"eval_{ts}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"\nReports written:\n  {json_path}\n  {md_path}")
    return md, summary



# ---------------------------------------------------------------------------
# Quality gate (used by .github/workflows/eval-gate.yml)
# ---------------------------------------------------------------------------

def check_gate(
    summary: dict,
    rows: list[dict],
    thresholds: dict,
    min_scored_frac: float = 0.8,
    max_pipeline_errors: int = 0,
    category_thresholds: dict | None = None,
    min_category_rows: int = 3,
) -> tuple[bool, list[str]]:
    """Decide whether this run clears the quality bar. FAIL-CLOSED.

    A score can be a float, None, or the string "error: ...". `_numeric()` silently
    drops the last two when averaging, which means a run where 8/10 rows failed
    would report the mean of the 2 survivors and look great. So three separate
    rules guard that, and a MISSING aggregate is a failure, never a pass.

    PER-CATEGORY floors (`category_thresholds`) exist because one aggregate number
    cannot gate a heterogeneous question set. The categories legitimately score very
    differently on answer_relevancy — med_anon ~0.93, care_mgr ~0.62 — because RAGAS
    computes relevancy by generating questions from the answer and comparing them to
    the original, and a deliberately broad care-manager ask ("what should we
    prioritise for this member?") produces a broad multi-topic answer whose generated
    questions sit far from the vague original. Care managers ask broad questions; the
    metric simply fits that category poorly.

    Averaging them into one number has two failure modes, both bad:
      - widen the gate and it goes RED with nothing regressed, because care_mgr drags
        the mean under a floor calibrated on med_anon alone;
      - lower that floor to compensate and med_anon could fall 0.93 -> 0.80 unnoticed.

    A per-category floor fixes both, and makes a failure actionable: "care_mgr
    relevancy dropped" is a lead, "overall dipped" is not.

    Returns (passed, reasons).
    """
    reasons: list[str] = []
    n = len(rows)

    n_err = sum(1 for r in rows if r.get("error"))
    if n_err > max_pipeline_errors:
        reasons.append(f"{n_err} pipeline error(s) > allowed {max_pipeline_errors}")

    overall = summary.get("overall", {}) or {}
    for metric, floor in thresholds.items():
        value = overall.get(metric)

        # Rule 1 — a missing aggregate is a failure, not a pass.
        if value is None:
            reasons.append(f"{metric}: no numeric score produced (fail-closed)")
            continue

        # Rule 2 — enough rows must actually have been scored.
        scored = len(_numeric([r.get("scores", {}).get(metric) for r in rows]))
        frac = (scored / n) if n else 0.0
        if frac < min_scored_frac:
            reasons.append(
                f"{metric}: only {scored}/{n} rows scored "
                f"({frac:.0%} < {min_scored_frac:.0%}) — judge errors suspected"
            )
            continue

        # Rule 3 — the actual quality bar.
        if value < floor:
            reasons.append(f"{metric} {value:.4f} < {floor:.2f}")

    # Rule 4 — per-category floors.
    by_cat = summary.get("by_category", {}) or {}
    for cat, metric_floors in (category_thresholds or {}).items():
        cat_rows = [r for r in rows if r.get("category") == cat]

        # A category that is configured but absent from the run is a fail-closed
        # case: silently skipping it is how a gate stops guarding something while
        # still reporting green.
        if not cat_rows:
            reasons.append(f"{cat}: configured floor but no rows in this run (fail-closed)")
            continue

        # Too few rows to read. A 2-question category moves 0.25 on one bad answer,
        # so gating it would fire on noise — say so rather than pretend it passed.
        if len(cat_rows) < min_category_rows:
            reasons.append(
                f"{cat}: only {len(cat_rows)} row(s), need >= {min_category_rows} "
                f"to be readable (fail-closed)"
            )
            continue

        for metric, floor in metric_floors.items():
            value = (by_cat.get(cat) or {}).get(metric)
            if value is None:
                reasons.append(f"{cat}/{metric}: no numeric score produced (fail-closed)")
                continue
            scored = len(_numeric([r.get("scores", {}).get(metric) for r in cat_rows]))
            frac = scored / len(cat_rows)
            if frac < min_scored_frac:
                reasons.append(
                    f"{cat}/{metric}: only {scored}/{len(cat_rows)} rows scored "
                    f"({frac:.0%} < {min_scored_frac:.0%}) — judge errors suspected"
                )
                continue
            if value < floor:
                reasons.append(f"{cat}/{metric} {value:.4f} < {floor:.2f}")

    return (not reasons), reasons


def _parse_category_thresholds(pairs: list[str] | None) -> dict:
    """Parse repeated --fail-under-category CATEGORY:METRIC=FLOAT.

    e.g. --fail-under-category care_mgr:faithfulness=0.90
    """
    out: dict[str, dict] = {}
    for raw in pairs or []:
        if ":" not in raw or "=" not in raw:
            raise SystemExit(
                f"--fail-under-category expects CATEGORY:METRIC=FLOAT, got: {raw}")
        cat, _, rest = raw.partition(":")
        metric, _, value = rest.partition("=")
        cat, metric = cat.strip(), metric.strip()
        if metric not in METRICS:
            raise SystemExit(f"unknown metric {metric!r}; choose from {METRICS}")
        out.setdefault(cat, {})[metric] = float(value)
    return out


def _parse_thresholds(pairs: list[str] | None) -> dict:
    """Parse repeated --fail-under METRIC=FLOAT into {metric: float}."""
    out: dict[str, float] = {}
    for raw in pairs or []:
        if "=" not in raw:
            raise SystemExit(f"--fail-under expects METRIC=FLOAT, got: {raw}")
        metric, _, value = raw.partition("=")
        metric = metric.strip()
        if metric not in METRICS:
            raise SystemExit(f"unknown metric {metric!r}; choose from {METRICS}")
        out[metric] = float(value)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run the first N questions (smoke test)")
    parser.add_argument("--ids", type=str, default=None,
                        help="Comma-separated question ids to run")
    parser.add_argument("--skip-pipeline", type=str, default=None,
                        help="Path to a cached answers_*.json — score it without "
                             "re-running the pipeline")
    parser.add_argument("--out", type=str, default=RESULTS_DIR,
                        help="Directory for the report files (CI writes outside the repo)")
    parser.add_argument("--tag", type=str, default=None,
                        help="Use this instead of a timestamp in filenames, so CI "
                             "knows the path without globbing (e.g. --tag ci)")
    parser.add_argument("--fail-under", action="append", metavar="METRIC=FLOAT",
                        help="Fail (exit 1) if the overall METRIC is below FLOAT. "
                             "Repeatable. Passing any of these enables the gate.")
    parser.add_argument("--fail-under-category", action="append",
                        metavar="CATEGORY:METRIC=FLOAT",
                        help="Fail if a CATEGORY's METRIC is below FLOAT. Repeatable. "
                             "Use this rather than widening --fail-under: the "
                             "categories legitimately score very differently on "
                             "answer_relevancy (med_anon ~0.93, care_mgr ~0.62), so a "
                             "single aggregate either reddens on a healthy run or has "
                             "to be lowered until it stops guarding the strong ones.")
    parser.add_argument("--min-category-rows", type=int, default=3,
                        help="A gated category needs at least this many rows to be "
                             "readable; fewer and the gate fails closed rather than "
                             "reporting a number that moves 0.25 on one bad answer")
    parser.add_argument("--min-scored-frac", type=float, default=0.8,
                        help="Per gated metric, the minimum fraction of rows that must "
                             "have a numeric score (guards against judge errors)")
    parser.add_argument("--max-pipeline-errors", type=int, default=0,
                        help="Maximum rows allowed to have a pipeline error")
    args = parser.parse_args()

    ts = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.skip_pipeline:
        with open(args.skip_pipeline, encoding="utf-8") as f:
            rows = json.load(f)
        if args.ids:
            wanted = set(args.ids.split(","))
            rows = [r for r in rows if r["id"] in wanted]
        if args.limit:
            rows = rows[:args.limit]
    else:
        ids = args.ids.split(",") if args.ids else None
        questions = load_dataset(args.limit, ids)
        rows = run_pipeline_phase(questions, ts, results_dir=args.out)

    rows = asyncio.run(score_phase(rows))
    md, summary = build_report(rows, ts, results_dir=args.out)

    # Console summary (top section of the markdown)
    print("\n" + "\n".join(md.split("\n## Per-question")[0].splitlines()))

    # ---- Quality gate (active when --fail-under or --fail-under-category passed) ----
    thresholds = _parse_thresholds(args.fail_under)
    category_thresholds = _parse_category_thresholds(args.fail_under_category)
    if not thresholds and not category_thresholds:
        return 0

    passed, reasons = check_gate(
        summary, rows, thresholds,
        min_scored_frac=args.min_scored_frac,
        max_pipeline_errors=args.max_pipeline_errors,
        category_thresholds=category_thresholds,
        min_category_rows=args.min_category_rows,
    )
    print("\n" + "=" * 60)
    if passed:
        print("QUALITY GATE: PASS")
        for metric, floor in thresholds.items():
            print(f"  OK  {metric}: {summary['overall'][metric]:.4f} >= {floor:.2f}")
        for cat, floors in category_thresholds.items():
            for metric, floor in floors.items():
                v = (summary.get("by_category", {}).get(cat) or {}).get(metric)
                n = sum(1 for r in rows if r.get("category") == cat)
                print(f"  OK  {cat}/{metric}: {v:.4f} >= {floor:.2f}  (n={n})")
        return 0
    for reason in reasons:
        print(f"GATE FAIL: {reason}")
    print("QUALITY GATE: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
