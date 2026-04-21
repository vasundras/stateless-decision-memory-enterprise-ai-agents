"""Stage 6 — Experiment 1: DPM full phase.

Complete the n=30 DPM evaluation (10 cases x 3 budgets) needed for Paper 2.
This script runs only the missing DPM runs (moderate budget for the 5 cases not
covered by the original sprint in stage4/sprint_results.json) and then merges
all existing DPM data into a single consolidated artifact.

Existing:
  stage4/sprint_results.json     5 DPM runs @ moderate (claim_C01-02, loan_L01-03)
  stage4/extended_results.json   10 DPM runs @ tight + 10 DPM runs @ loose (all 10)

After this script:
  stage6/dpm_full_results.json   n=30 consolidated (10 cases x 3 budgets)
  stage6/dpm_full_stats.json     Per-budget, per-metric paired permutation vs
                                 Summ-only with paired-bootstrap 95% CIs and
                                 Cohen's h on binary EDA/CRR.

Design:
  temperature=0, same model (claude-haiku-4-5-20251001), same seed (20260420).
  Paired comparisons against Summ-only from stage2/results.json by case_id.
"""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from anthropic import Anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_large import LARGE_CASES
from conditions import DPM
from metrics import (
    AgentOutput, fact_recall_precision, reasoning_coherence_score,
    end_to_end_decision_accuracy, compliance_reconstruction_rate,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

AGENT_MODEL = "claude-haiku-4-5-20251001"
JUDGE_MODEL = "claude-haiku-4-5-20251001"
INPUT_COST_PER_MTOK = 1.0
OUTPUT_COST_PER_MTOK = 5.0
SEED = 20260420


class AnthropicBackend:
    def __init__(self, model: str, temperature: float = 0.0):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        last_exc = None
        for attempt in range(5):
            try:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                self.input_tokens += resp.usage.input_tokens
                self.output_tokens += resp.usage.output_tokens
                return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            except Exception as e:
                msg = str(e).lower()
                last_exc = e
                retryable = any(k in msg for k in (
                    "rate_limit", "overloaded", "429", "529",
                    "timeout", "connection", "apitimeout", "apiconnection",
                ))
                if not retryable or attempt == 4:
                    raise
                sleep_s = min(30.0, 3.0 * (2 ** attempt)) + random.uniform(0, 2.0)
                time.sleep(sleep_s)
        raise last_exc

    def cost_usd(self) -> float:
        return (self.input_tokens * INPUT_COST_PER_MTOK / 1_000_000
                + self.output_tokens * OUTPUT_COST_PER_MTOK / 1_000_000)


DECISION_SYSTEM = (
    "You are an enterprise decision agent. You have a memory layer that has been "
    "consolidated from a long trajectory of documents. Using ONLY the memory "
    "provided, produce a decision for the task. Your response must be a single "
    "JSON object with three fields: 'decision' (string), 'rationale_memo' (string), "
    "'notice' (string, the adverse action or denial notice if applicable; empty "
    "string otherwise). Cite specific dollar amounts, dates, and provisions from "
    "the memory verbatim. Do not include any prose before or after the JSON."
)


def _parse_agent_output(raw: str) -> AgentOutput:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return AgentOutput(decision="PARSE_ERROR", rationale_memo=raw[:500], denial_notice="")
    try:
        d = json.loads(m.group(0))
    except Exception:
        return AgentOutput(decision="PARSE_ERROR", rationale_memo=raw[:500], denial_notice="")
    return AgentOutput(
        decision=str(d.get("decision", "")),
        rationale_memo=str(d.get("rationale_memo", "")),
        denial_notice=str(d.get("notice", "")),
    )


def run_one_case(case, budget_label: str, budget_chars: int) -> Dict:
    random.seed(SEED)
    agent = AnthropicBackend(AGENT_MODEL, temperature=0.0)
    judge = AnthropicBackend(JUDGE_MODEL, temperature=0.0)
    start = time.time()

    cond = DPM(agent, budget_chars=budget_chars)
    trajectory_chars = sum(len(c.text) for c in case.documents)
    for chunk in case.documents:
        cond.consolidate(chunk)
    memory_surface = cond.present_at_decision(case.task_prompt)

    user = (
        f"Task:\n{case.task_prompt}\n\n"
        f"Memory:\n{memory_surface}\n\n"
        f"Return the JSON object now."
    )
    raw = agent.complete(DECISION_SYSTEM, user, max_tokens=1200).strip()
    output = _parse_agent_output(raw)

    frp = fact_recall_precision(output, case.ground_truth.facts)
    rcs = reasoning_coherence_score(judge, output, case.ground_truth.reasoning_points)
    eda = end_to_end_decision_accuracy(output, case.ground_truth.decision)
    crr = compliance_reconstruction_rate(judge, output, case)

    return {
        "case_id": case.case_id,
        "domain": case.domain,
        "condition": "DPM",
        "budget_label": budget_label,
        "budget_chars": budget_chars,
        "trajectory_chars": trajectory_chars,
        "decision": output.decision,
        "FRP": frp, "RCS": rcs, "EDA": eda, "CRR": crr,
        "wall_time_s": time.time() - start,
        "agent_input_tokens": agent.input_tokens,
        "agent_output_tokens": agent.output_tokens,
        "judge_input_tokens": judge.input_tokens,
        "judge_output_tokens": judge.output_tokens,
        "cost_usd": agent.cost_usd() + judge.cost_usd(),
        "memory_view_preview": memory_surface[:400],
        "memory_view_sha256": hashlib.sha256(memory_surface.encode("utf-8")).hexdigest(),
        "memory_view_chars": len(memory_surface),
        "rationale_preview": output.rationale_memo[:220],
        "error": None,
    }


def run_parallel(inputs, max_workers: int) -> List[Dict]:
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(run_one_case, c, label, b): (c.case_id, label)
            for c, label, b in inputs
        }
        for fut in concurrent.futures.as_completed(futures):
            cid, label = futures[fut]
            try:
                r = fut.result()
                results.append(r)
                print(f"  DPM {cid} @ {label}: "
                      f"FRP={r['FRP']:.2f} RCS={r['RCS']:.2f} "
                      f"EDA={r['EDA']:.2f} CRR={r['CRR']:.2f} "
                      f"({r['wall_time_s']:.1f}s ${r['cost_usd']:.3f})")
            except Exception as e:
                results.append({"case_id": cid, "budget_label": label, "condition": "DPM",
                                "error": str(e), "FRP": 0.0, "RCS": 0.0, "EDA": 0.0, "CRR": 0.0,
                                "cost_usd": 0.0, "wall_time_s": 0.0})
                print(f"  [ERR] {cid} @ {label}: {e}")
    return results


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def paired_permutation(a: List[float], b: List[float], n_perm: int = 10_000, seed: int = SEED) -> Dict:
    assert len(a) == len(b)
    rnd = random.Random(seed)
    diffs = [ai - bi for ai, bi in zip(a, b)]
    obs = mean(diffs)
    count = sum(1 for _ in range(n_perm)
                if abs(mean([d * (1 if rnd.random() < 0.5 else -1) for d in diffs])) >= abs(obs))
    return {"obs_diff": obs, "p_value": count / n_perm, "n_pairs": len(a)}


def paired_bootstrap_ci(a: List[float], b: List[float], n_boot: int = 10_000, seed: int = SEED):
    rnd = random.Random(seed)
    diffs = [ai - bi for ai, bi in zip(a, b)]
    boot = []
    n = len(diffs)
    for _ in range(n_boot):
        sample = [diffs[rnd.randrange(n)] for _ in range(n)]
        boot.append(mean(sample))
    boot.sort()
    return {"mean_delta": mean(diffs),
            "ci95": [boot[int(0.025 * n_boot)], boot[int(0.975 * n_boot) - 1]]}


def cohens_h(p1: float, p2: float) -> float:
    def phi(p): return 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, p))))
    return phi(p1) - phi(p2)


def main():
    print(f"Seed: {SEED}, model: {AGENT_MODEL}, temperature=0.0")

    with open(PROJECT_ROOT / "pilot" / "stage2" / "results.json") as f:
        stage2 = json.load(f)["results"]
    with open(PROJECT_ROOT / "pilot" / "stage4" / "sprint_results.json") as f:
        sprint = json.load(f)["results"]
    with open(PROJECT_ROOT / "pilot" / "stage4" / "extended_results.json") as f:
        extended = json.load(f)["results"]

    budgets = {r["budget_label"]: r["budget_chars"]
               for r in stage2 if r["condition"] == "Summ-only"}
    print(f"Budgets: {budgets}")

    # Identify missing DPM@moderate cases.
    existing_moderate = {r["case_id"] for r in sprint
                         if r["condition"] == "DPM" and r["budget_label"] == "moderate"}
    all_cases = LARGE_CASES[:10]
    missing = [c for c in all_cases if c.case_id not in existing_moderate]
    print(f"DPM@moderate existing: {sorted(existing_moderate)}")
    print(f"DPM@moderate missing: {[c.case_id for c in missing]}")

    inputs = [(c, "moderate", budgets["moderate"]) for c in missing]
    t0 = time.time()
    new_runs = run_parallel(inputs, max_workers=min(5, len(inputs))) if inputs else []
    print(f"\nNew runs wall={time.time()-t0:.1f}s cost=${sum(r.get('cost_usd',0) for r in new_runs):.3f}")

    # Consolidated DPM set (n=30): sprint (5 moderate) + new_runs (5 moderate) + extended (20 tight+loose).
    dpm_all = sprint + new_runs + extended
    dpm_all = [r for r in dpm_all if r.get("condition") == "DPM" and r.get("error") is None]
    print(f"Consolidated DPM rows: {len(dpm_all)}")
    by = {}
    for r in dpm_all:
        by.setdefault(r["budget_label"], []).append(r)
    for b in ("tight", "moderate", "loose"):
        print(f"  DPM @ {b}: n={len(by.get(b, []))}")

    # Summ-only paired data from stage2.
    summ = [r for r in stage2 if r["condition"] == "Summ-only"]

    out_dir = PROJECT_ROOT / "pilot" / "stage6"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "dpm_full_results.json", "w") as f:
        json.dump({
            "meta": {"model": AGENT_MODEL, "temperature": 0.0, "seed": SEED,
                     "budgets": budgets, "n_cases": 10,
                     "sources": ["stage4/sprint_results.json",
                                 "stage4/extended_results.json",
                                 "stage6/dpm_full_results.json (this run adds DPM@moderate completions)"]},
            "results": dpm_all,
        }, f, indent=2)

    # Paired stats vs Summ-only per budget x metric.
    stats = {"comparisons": []}
    for budget in ("tight", "moderate", "loose"):
        dpm_by = {r["case_id"]: r for r in dpm_all if r["budget_label"] == budget}
        summ_by = {r["case_id"]: r for r in summ if r["budget_label"] == budget}
        common = sorted(set(dpm_by) & set(summ_by))
        if not common:
            continue
        for metric in ("FRP", "RCS", "EDA", "CRR"):
            a = [dpm_by[c][metric] for c in common]
            b = [summ_by[c][metric] for c in common]
            perm = paired_permutation(a, b)
            boot = paired_bootstrap_ci(a, b)
            entry = {
                "budget": budget, "metric": metric, "n": len(common),
                "mean_dpm": mean(a), "mean_summ": mean(b),
                "mean_delta": boot["mean_delta"], "ci95": boot["ci95"],
                "perm_p": perm["p_value"],
                "cohens_h": cohens_h(mean(a), mean(b)),
            }
            stats["comparisons"].append(entry)
            sig = "*" if perm["p_value"] < 0.05 else " "
            print(f"  {sig} {budget:<8} {metric}: DPM={mean(a):.3f} Summ={mean(b):.3f} "
                  f"Δ={boot['mean_delta']:+.3f} [{boot['ci95'][0]:+.3f},{boot['ci95'][1]:+.3f}] "
                  f"p={perm['p_value']:.4f}  h={cohens_h(mean(a),mean(b)):+.3f}")

    with open(out_dir / "dpm_full_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nWrote {out_dir/'dpm_full_results.json'} and dpm_full_stats.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"FATAL: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)
