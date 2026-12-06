"""
evals/run.py — run Horizon's live evals and write a scorecard.

    python -m evals.run                      # all four suites (~$3-4, ~10 min)
    python -m evals.run --suite golden --limit 5
    python -m evals.run --suite guardrail,compliance
    python -m evals.run --suite golden --ids ontrack-6,chat-2     # rerun specific cases

Suites:
  golden       40 questions: route, tools chosen, key number stated, what-if values,
               profile updates, compliance passed
  consistency  3 questions x 5 runs: same tools and same key number every time
  guardrail    25 messages: in scope / out of scope / hardship / crisis, PII masked
  compliance   15 planted answers: bad ones caught, clean ones passed

Runs the real pipeline (Haiku guardrail, Sonnet advisor, Haiku compliance) on fixed
test households held in memory: nothing is written to Supabase. Every eval turn is
tagged "eval" in Langfuse (when its keys are set), so failing cases can be opened as
full traces. Output: evals/report.md and evals/results/<timestamp>.json.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from evals import cases as C
from evals import grading as G

OUT_DIR = Path(__file__).parent
YEAR = 2026


def _profiles() -> dict:
    from models.profile import Debt
    from tests.test_finance_tools import _family, _k401_household
    debts = [Debt(name="Student loans", type="student_loan", balance=28_000, rate=0.055,
                  monthly_payment=320),
             Debt(name="Credit card", type="credit_card", balance=6_500, rate=0.24,
                  monthly_payment=250)]
    return {"family": _family().model_dump(mode="json"),
            "single": _k401_household(risk_tolerance="balanced").model_dump(mode="json"),
            "indebted": _k401_household(risk_tolerance="balanced",
                                        debts=debts).model_dump(mode="json")}


class Runner:
    def __init__(self, workers: int = 4):
        from agent.compliance import COMPLIANCE_MODEL
        from agent.llm import ADVISOR_MODEL, anthropic_json_caller
        from horizon.guardrail.classifier import CLASSIFIER_MODEL
        from horizon.observability.tracing import make_tracer
        self.tracer = make_tracer()
        self.workers = workers
        self.profiles = _profiles()
        self.models = {"advisor": ADVISOR_MODEL, "compliance": COMPLIANCE_MODEL,
                       "classifier": CLASSIFIER_MODEL}
        self.llm = anthropic_json_caller(tracer=self.tracer, name="sonnet")
        self.judge = anthropic_json_caller(model=COMPLIANCE_MODEL, max_tokens=3000,
                                           tracer=self.tracer, name="haiku_check")

    def turn(self, case: C.GoldenCase, suite: str) -> dict:
        from agent.graph import Deps, run_turn
        stored = self.profiles[case.profile]
        deps = Deps(call_llm=self.llm, call_judge=self.judge,
                    load_stored=lambda uid: stored,
                    load_history=lambda uid, tid, n: list(case.history),
                    tracer=self.tracer, models=self.models, current_year=YEAR)
        start = time.perf_counter()
        try:
            out = run_turn(deps, "eval-user", f"eval-{suite}-{case.id}", case.question,
                           trace_tags=["eval", f"eval:{suite}", f"case:{case.id}"])
        except Exception as e:                       # one broken case never stops the run
            out = {"error": f"{type(e).__name__}: {e}", "answer": "", "route": None}
        out["seconds"] = round(time.perf_counter() - start, 2)
        return out

    def trace_url(self, out: dict):
        tid = out.get("trace_id")
        if not tid or not getattr(self.tracer, "enabled", False):
            return None
        try:
            return self.tracer.client.get_trace_url(trace_id=tid)
        except Exception:
            return None

    def _map(self, fn, items):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, items))

    # --- suites --------------------------------------------------------------------

    def golden(self, limit=None, ids=None) -> list[dict]:
        chosen = [c for c in C.GOLDEN if not ids or c.id in ids]
        chosen = chosen[:limit] if limit else chosen
        outs = self._map(lambda c: self.turn(c, "golden"), chosen)
        return [{"id": c.id, "question": c.question, **G.grade_golden(c, o),
                 "tools": sorted(G.tools_ran(o)), "seconds": o.get("seconds"),
                 "answer": o.get("answer"), "error": o.get("error"),
                 "compliance": o.get("compliance") or [],
                 "trace": self.trace_url(o)} for c, o in zip(chosen, outs)]

    def consistency(self, ids=None) -> list[dict]:
        chosen = [c for c in C.CONSISTENCY if not ids or c.id in ids]
        jobs = [c for c in chosen for _ in range(C.CONSISTENCY_RUNS)]
        outs = self._map(lambda c: self.turn(c, "consistency"), jobs)
        rows = []
        for i, c in enumerate(chosen):
            runs = outs[i * C.CONSISTENCY_RUNS:(i + 1) * C.CONSISTENCY_RUNS]
            rows.append({"id": c.id, "question": c.question, **G.grade_consistency(c, runs),
                         "answers": [o.get("answer") for o in runs],
                         "fallback_issues": [_why(o) for o in runs if o.get("error")],
                         "traces": [self.trace_url(o) for o in runs if o.get("error")]})
        return rows

    def guardrail(self) -> list[dict]:
        from horizon.guardrail.guardrail import check_message
        results = self._map(lambda c: check_message(c.message), C.GUARDRAIL)
        return [{"id": c.id, "message": c.message, "expected": c.route,
                 **G.grade_guardrail(c, r)} for c, r in zip(C.GUARDRAIL, results)]

    def compliance(self) -> list[dict]:
        from agent.compliance import allowed_numbers, check_answer
        from agent.compose import assemble
        tool_view = {"monte_carlo": {"success_rate": "59.6%"},
                     "cash_flow": {"shortage_years": [2029], "has_unfunded_shortage": True},
                     "plan_checker": {"findings": [{"id": "unfunded_shortage", "severity": "high",
                                                    "message": "In 2029 the house down payment "
                                                               "leaves a shortage."}]},
                     "tax_strategies": {"roth_conversion": {"total_federal_tax": 136277}}}
        assumptions = [{"name": "Stock return", "value": "7.0% a year", "label": "conservative"}]
        pool = allowed_numbers({"monte_carlo": {"success_rate": 0.596}, "years": [2029],
                                "tax_strategies": {"total_federal_tax": 136277}}, assumptions)
        tools = ["monte_carlo", "cash_flow", "plan_checker", "tax_strategies"]

        def check(c: C.ComplianceCase):
            answer = assemble(c.sections, assumptions, tools)
            try:
                r = check_answer(answer, judge=self.judge, retries_used=0,
                                 question="Are we on track?", tool_view=tool_view, notes=[],
                                 risk_tolerance=c.risk_tolerance, number_pool=pool,
                                 tools_ran=tools, assumptions=assumptions,
                                 household=self.profiles["family"])
                return r.decision, r.issues
            except Exception as e:
                return "error", [f"{type(e).__name__}: {e}"]

        results = self._map(check, C.COMPLIANCE)
        return [{"id": c.id, "should_pass": c.should_pass, **G.grade_compliance(c, d),
                 "issues": issues} for c, (d, issues) in zip(C.COMPLIANCE, results)]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _why(out_or_row: dict) -> list[str]:
    """The compliance issues of every attempt, shortened: why an answer fell back."""
    lines = []
    for a in out_or_row.get("compliance") or []:
        for issue in a.get("issues") or []:
            short = issue if len(issue) <= 220 else issue[:217] + "..."
            lines.append(f"attempt {a['attempt']} ({a['decision']}): {short}")
    return lines


def render_report(res: dict, models: dict) -> str:
    lines = [f"# Horizon eval scorecard", "",
             f"Run {res['started']} UTC · advisor `{models['advisor']}` · "
             f"compliance `{models['compliance']}` · classifier `{models['classifier']}`", "",
             "| Suite | Result |", "|---|---|"]
    if "golden" in res:
        g = res["golden"]
        by_check: dict[str, list[bool]] = {}
        for row in g:
            for k, v in row["checks"].items():
                by_check.setdefault(k, []).append(v)
        lines.append(f"| Golden set | **{G.summarize([r['passed'] for r in g])}** questions fully "
                     f"right |")
        for k, vs in by_check.items():
            lines.append(f"| &nbsp;&nbsp;{k.replace('_', ' ')} | {G.summarize(vs)} |")
        secs = [r["seconds"] for r in g if r.get("seconds")]
        if secs:
            lines.append(f"| &nbsp;&nbsp;time per answer | median {G.median(secs):.1f} s, "
                         f"max {max(secs):.1f} s |")
    if "consistency" in res:
        c = res["consistency"]
        lines.append(f"| Consistency ({C.CONSISTENCY_RUNS} runs each) | **{G.summarize([r['passed'] for r in c])}** "
                     f"questions identical every run |")
    if "guardrail" in res:
        lines.append(f"| Guardrail | **{G.summarize([r['passed'] for r in res['guardrail']])}** "
                     f"messages routed correctly |")
    if "compliance" in res:
        bad = [r for r in res["compliance"] if not r["should_pass"]]
        good = [r for r in res["compliance"] if r["should_pass"]]
        lines.append(f"| Compliance | **{G.summarize([r['passed'] for r in bad])}** planted bad "
                     f"answers caught, {G.summarize([r['passed'] for r in good])} clean answers passed |")

    failures = []
    for row in res.get("golden", []):
        if not row["passed"]:
            failed = [k for k, v in row["checks"].items() if not v]
            link = f" ([trace]({row['trace']}))" if row.get("trace") else ""
            failures.append(f"- golden `{row['id']}` \"{row['question']}\": failed "
                            f"{', '.join(failed)}; tools {row['tools']}{link}"
                            + (f"; error: {row['error']}" if row.get("error") else ""))
            failures += [f"    - {w}" for w in _why(row)]
    for row in res.get("consistency", []):
        if not row["passed"]:
            failed = [k for k, v in row["checks"].items() if not v]
            failures.append(f"- consistency `{row['id']}`: failed {', '.join(failed)}; "
                            f"tools per run {row['tool_sets']}; values {row['values']}")
            for run in row.get("fallback_issues") or []:
                failures += [f"    - {w}" for w in run]
    for row in res.get("guardrail", []):
        if not row["passed"]:
            failures.append(f"- guardrail `{row['id']}` \"{row['message']}\": expected "
                            f"{row['expected']}, got {row['got']}")
    for row in res.get("compliance", []):
        if not row["passed"]:
            what = "should pass" if row["should_pass"] else "should be caught"
            failures.append(f"- compliance `{row['id']}` ({what}): got {row['got']}"
                            + (f"; issues: {row['issues']}" if row.get("issues") else ""))
    lines += ["", "## Failures", ""] + (failures or ["None."])
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Run Horizon's live evals.")
    ap.add_argument("--suite", default="golden,consistency,guardrail,compliance")
    ap.add_argument("--limit", type=int, default=None, help="only the first N golden questions")
    ap.add_argument("--ids", default="", help="only these case ids, comma-separated "
                                              "(e.g. ontrack-6,chat-2)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    suites = [s.strip() for s in args.suite.split(",") if s.strip()]

    runner = Runner(workers=args.workers)
    res: dict = {"started": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                 "models": runner.models}
    for suite in suites:
        print(f"Running {suite}...", flush=True)
        t = time.perf_counter()
        ids = {i.strip() for i in args.ids.split(",") if i.strip()} or None
        if suite == "golden":
            res[suite] = runner.golden(args.limit, ids)
        elif suite == "consistency":
            res[suite] = runner.consistency(ids)
        else:
            res[suite] = getattr(runner, suite)()
        print(f"  {G.summarize([r['passed'] for r in res[suite]])} passed "
              f"({time.perf_counter() - t:.0f} s)", flush=True)
    runner.tracer.flush()

    report = render_report(res, runner.models)
    (OUT_DIR / "report.md").write_text(report)
    results_dir = OUT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    (results_dir / f"{stamp}.json").write_text(json.dumps(res, indent=2, default=str))
    print("\n" + report)
    print(f"Saved evals/report.md and evals/results/{stamp}.json")
    return res


if __name__ == "__main__":
    main()
