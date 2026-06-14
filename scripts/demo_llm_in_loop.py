#!/usr/bin/env python
"""End-to-end demonstration: the clause policy drives a local LLM.

For each query string the controller decides a route from its clause policy. The
route selects the domain system prompt the LLM runs under, so the model's
behaviour is literally driven by which clauses fired. Low-margin or out-of-scope
queries are escalated to a human and never reach the model. Each answered query
prints its signed clause receipt next to the generated answer.

Needs the sentence-transformer featuriser (torch) and a running Ollama server::

    ~/myenv/bin/python scripts/demo_llm_in_loop.py \
        --dataset clinc150 --featurizer sbert --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdllm.control.controller import ClauseDrivenController  # noqa: E402
from cdllm.features.binarize import Booleanizer  # noqa: E402
from cdllm.features.featurizer import build_featurizer  # noqa: E402
from cdllm.llm.ollama_client import OllamaClient  # noqa: E402
from cdllm.tm.coalesced import CoalescedTsetlinMachine  # noqa: E402

# CLINC150 domains; the route's domain selects the LLM system prompt.
DOMAIN_OF_PREFIX = {
    "transfer": "banking", "balance": "banking", "bill_due": "banking", "pay_bill": "banking",
    "card": "banking", "freeze_account": "banking", "report_fraud": "banking", "pin_change": "banking",
    "flight_status": "travel", "book_flight": "travel", "book_hotel": "travel", "travel_alert": "travel",
    "translate": "language", "weather": "utilities", "alarm": "utilities", "timer": "utilities",
    "restaurant_reservation": "dining", "calories": "dining", "nutrition_info": "dining",
}
SYSTEM_PROMPTS = {
    "banking": "You are a careful retail-banking assistant. Answer only banking questions, never give financial advice, and keep answers to two sentences.",
    "travel": "You are a travel-desk assistant. Help with flights, hotels, and itineraries in two sentences.",
    "language": "You are a translation assistant. Translate accurately and note the target language.",
    "utilities": "You are a smart-home assistant for alarms, timers, and weather. Be concise.",
    "dining": "You are a dining assistant for reservations and nutrition. Be concise.",
    "general": "You are a helpful assistant. Answer in two sentences.",
}


def domain_for(intent: str) -> str:
    for prefix, dom in DOMAIN_OF_PREFIX.items():
        if intent.startswith(prefix):
            return dom
    return "general"


DEMO_QUERIES = [
    "i need to move 500 dollars from savings to checking",
    "what's the status of my flight to oslo tomorrow",
    "how do i say good morning in japanese",
    "set a timer for twelve minutes",
    "what is the airspeed velocity of an unladen swallow",  # likely out of scope -> escalate
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="clinc150")
    ap.add_argument("--featurizer", default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--escalate-threshold", type=float, default=2.0)
    ap.add_argument("--no-llm", action="store_true", help="skip Ollama generation, route only")
    ap.add_argument("--runs-dir", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--queries", nargs="*", default=None)
    args = ap.parse_args()

    run_dir = Path(args.runs_dir) / f"{args.dataset}__{args.featurizer}__seed{args.seed}"
    tm = CoalescedTsetlinMachine.load(run_dir / "tm.npz")
    boolz = Booleanizer.load(run_dir / "booleanizer.npz")
    intents = json.loads((run_dir / "intents.json").read_text())
    feat = build_featurizer(args.featurizer)
    controller = ClauseDrivenController(feat, boolz, tm, intents, escalate_threshold=args.escalate_threshold)

    llm = None if args.no_llm else OllamaClient()
    if llm is not None and not llm.available():
        print("[note] Ollama not reachable; running route-only.")
        llm = None

    queries = args.queries or DEMO_QUERIES
    for q in queries:
        decision = controller.decide(q, write_receipt=True)
        print("\n" + "=" * 78)
        print("QUERY:   ", q)
        if decision.abstained:
            print("DECISION: escalate to human (margin %.1f below threshold %.1f)" % (decision.margin, args.escalate_threshold))
        else:
            dom = domain_for(decision.route_name)
            print(f"ROUTE:    {decision.route_name}  ->  domain '{dom}'  (margin {decision.margin:.1f})")
            print(f"FIRED:    {len(decision.firing_clause_ids)} clauses, e.g. {decision.firing_clause_ids[:6]}")
            if llm is not None:
                ans = llm.generate(q, system=SYSTEM_PROMPTS[dom])
                print("LLM:     ", ans)
        r = decision.receipt
        if r is not None:
            print("RECEIPT:  model=%s route=%s margin=%.1f sig=%s..." % (r.model_version_id, r.route_name, r.margin, r.signature[:16]))


if __name__ == "__main__":
    main()
