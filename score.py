"""
score.py - mark every detective's answers automatically.

This is the ONLY file allowed to open answer_key.json, the secret list.
It compares each detective's accusations with the secret list, like a
teacher marking an exam.

Detectives marked:
  1. Isolation Forest alone      (free, runs every time)
  2. Autoencoder alone           (free, runs every time)
  3. Isolation Forest + Claude   (only if python agent.py has been run)

Run it with:   python score.py
"""

import json
from pathlib import Path

import isolation_forest
import neural_net

HERE = Path(__file__).parent
ANSWER_KEY_FILE = HERE / "answer_key.json"
AGENT_RESULTS_FILE = HERE / "results" / "agent_run.json"


def load_answer_key(path=ANSWER_KEY_FILE):
    return json.loads(Path(path).read_text())


def score(suspects, answer_key):
    """Compare a list of accused customers with the secret list."""
    criminals = {case["customer_id"] for case in answer_key["fraud"]}
    caught = [c for c in suspects if c in criminals]
    false_alarms = [c for c in suspects if c not in criminals]
    missed = sorted(criminals - set(suspects))
    return caught, false_alarms, missed


def metrics(suspects, answer_key):
    """The two numbers every fraud team looks at.

    recall    = of all the criminals, how many were caught?
    precision = of everyone accused, how many were really criminals?
    """
    caught, false_alarms, missed = score(suspects, answer_key)
    recall = len(caught) / (len(caught) + len(missed))
    precision = len(caught) / len(suspects) if suspects else None
    return {"caught": caught, "false_alarms": false_alarms, "missed": missed,
            "recall": recall, "precision": precision}


def ranking_metrics(ranked_ids, answer_key, queue_sizes=(5, 10)):
    """Mark a full ranking (most suspicious first), as used in the experiments.

    precision@k / recall@k: if analysts check only the top k customers,
                            how many of those are criminals / how many
                            criminals are in that top k?
    average precision:      one number for the whole ranking: 1.0 means
                            every criminal is ranked above every innocent.
    """
    criminals = {case["customer_id"] for case in answer_key["fraud"]}
    kinds = {case["customer_id"]: case.get("kind", "traveller")
             for case in answer_key["innocent_but_strange"]}

    hits, precisions = 0, []
    for rank, customer_id in enumerate(ranked_ids, start=1):
        if customer_id in criminals:
            hits += 1
            precisions.append(hits / rank)
    result = {"average_precision": sum(precisions) / len(criminals)}

    for k in queue_sizes:
        top = ranked_ids[:k]
        caught = len(criminals & set(top))
        result[f"precision@{k}"] = caught / k
        result[f"recall@{k}"] = caught / len(criminals)
        # Which kinds of innocent look-alikes fooled the detector into its top k?
        result[f"fooled_by@{k}"] = sorted(kinds[c] for c in top if c in kinds)
    return result


def report(name, suspects, answer_key):
    m = metrics(suspects, answer_key)
    all_criminals = len(m["caught"]) + len(m["missed"])
    print(f"Detective: {name}\n")
    print(f"  Accused:         {', '.join(suspects) or 'nobody'}")
    print(f"  Caught:          {', '.join(m['caught']) or 'nobody'}")
    print(f"  False alarms:    {', '.join(m['false_alarms']) or 'none'}")
    print(f"  Missed:          {', '.join(m['missed']) or 'none'}")
    print(f"\n  Recall:     {len(m['caught'])} of {all_criminals} criminals caught    = {m['recall']:.0%}")
    if m["precision"] is None:
        print("  Precision:  nobody was accused, so it can't be measured")
    else:
        print(f"  Precision:  {len(m['caught'])} of {len(suspects)} accusations correct  = {m['precision']:.0%}")
    print()
    return m


def main():
    answer_key = load_answer_key()

    report("Isolation Forest", list(isolation_forest.find_suspects().index), answer_key)
    report("Autoencoder (neural network)", list(neural_net.find_suspects().index), answer_key)

    if not AGENT_RESULTS_FILE.exists():
        print("(No agent results yet. Run python agent.py first.)")
        return
    results = json.loads(AGENT_RESULTS_FILE.read_text(encoding="utf-8"))
    accused = [r["customer_id"] for r in results if r["verdict"] == "fraud"]
    report("Isolation Forest + Claude agent", accused, answer_key)
    for r in results:
        if r["error"]:
            print(f"  Note: {r['customer_id']} has no verdict ({r['error']})")


if __name__ == "__main__":
    main()
