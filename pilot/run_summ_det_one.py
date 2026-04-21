"""Run a single Summ-only projection, append the hash + preview to
pilot/stage6/determinism_results.json, then exit. Designed to be invoked
many times via the shell, one replay at a time, to avoid sandbox process
timeouts that kill long-running orchestrator scripts.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from anthropic import Anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import ALL_CASES
from cases_large import LARGE_CASES
from conditions import SummOnly, DPM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

AGENT_MODEL = "claude-haiku-4-5-20251001"
INPUT_COST_PER_MTOK = 1.0
OUTPUT_COST_PER_MTOK = 5.0


class B:
    def __init__(self):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = AGENT_MODEL
        self.input_tokens = 0
        self.output_tokens = 0
        self.temperature = 0.0

    def complete(self, system, user, max_tokens=1024):
        r = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, temperature=0,
            system=system, messages=[{"role": "user", "content": user}])
        self.input_tokens += r.usage.input_tokens
        self.output_tokens += r.usage.output_tokens
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

    def cost_usd(self):
        return (self.input_tokens * INPUT_COST_PER_MTOK / 1_000_000
                + self.output_tokens * OUTPUT_COST_PER_MTOK / 1_000_000)


def append_record(rec):
    """Write each replay to its own file to avoid races. A merge pass
    consolidates these into determinism_results.json."""
    out_dir = PROJECT_ROOT / "pilot" / "stage6" / "det_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    cs = rec.get("case_set", "small")
    name = f"{rec['condition'].replace('-', '_')}__{rec['case_id']}__{cs}__r{rec['replay']:02d}.json"
    path = out_dir / name
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)


def main():
    condition = sys.argv[1]  # "DPM" or "Summ-only"
    case_id = sys.argv[2]
    replay = int(sys.argv[3])
    case_set = sys.argv[4] if len(sys.argv) > 4 else "small"  # "small" or "large"
    budget_chars = 1600  # match Stage 1 small-case budget

    if case_set == "large":
        budget_chars = 5352
        pool = LARGE_CASES
    else:
        pool = ALL_CASES
    case = next(c for c in pool if c.case_id == case_id)

    agent = B()
    if condition == "Summ-only":
        cond = SummOnly(agent, budget_chars=budget_chars)
    elif condition == "DPM":
        cond = DPM(agent, budget_chars=budget_chars)
    else:
        raise ValueError(f"unknown condition {condition}")

    t0 = time.time()
    for ch in case.documents:
        cond.consolidate(ch)
    surface = cond.present_at_decision(case.task_prompt)
    wall = time.time() - t0

    h = hashlib.sha256(surface.encode("utf-8")).hexdigest()
    rec = {
        "case_id": case_id, "condition": condition, "case_set": case_set,
        "replay": replay, "sha256": h, "chars": len(surface),
        "surface_preview": surface[:200],
        "wall_s": wall, "cost_usd": agent.cost_usd(),
    }
    append_record(rec)
    print(f"{condition} {case_id} r{replay:02d}: sha256={h[:12]}... "
          f"chars={len(surface)} wall={wall:.1f}s cost=${agent.cost_usd():.3f}")


if __name__ == "__main__":
    main()
