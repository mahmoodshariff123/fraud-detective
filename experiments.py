"""
experiments.py - Stage 6: a fair test on banks the detectors have never seen.

While building, we looked at one bank (seed 42) again and again, and even
chose the neural network's settings by looking at it. Scores on that bank
may be too good to be true. So here every detector is tested on brand-new
banks (seeds 1-10) at two difficulty levels:

  easy  3 stolen accounts + 2 travellers          (like our main bank)
  hard  3 stolen accounts + 13 innocent look-alikes (travellers, new devices,
        night-shift workers, big family payments)

How each detector is marked on each bank:
  ML detectors   accuse their top 5 customers.
  Claude agent   investigates Isolation Forest's top 10 and accuses only
                 the ones it calls fraud (needs API access; costs money).

Run it with:
  python experiments.py                            ML detectors only: free, about 2 minutes
  python experiments.py --with-agent --banks 2     also Claude, on the first 2 banks per level

Results go to results/experiments.csv (every bank) and
results/experiments_summary.md (the averages, ready for the README).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import isolation_forest
import neural_net
import plant_fraud
import score

HERE = Path(__file__).parent
BANK_DIR = HERE / "experiments" / "banks"
RESULTS_DIR = HERE / "results"
SEEDS = range(1, 11)        # 10 fresh banks per level; seed 42 is left out on purpose
LEVELS = ["easy", "hard"]
ACCUSE_TOP = 5              # ML detectors accuse their top 5
AGENT_QUEUE = 10            # the agent checks Isolation Forest's top 10

DETECTORS = {
    "Isolation Forest": isolation_forest.rank_customers,
    "Autoencoder": neural_net.rank_customers,
}


def make_bank(level, seed):
    """Build one fresh bank (or reuse it if it's already built). Returns its file paths."""
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    db_file = BANK_DIR / f"{level}_seed{seed}.db"
    key_file = BANK_DIR / f"{level}_seed{seed}_answer_key.json"
    if not (db_file.exists() and key_file.exists()):
        plant_fraud.build_bank(seed, level, str(db_file), str(key_file))
    return db_file, key_file


def mark_accusations(accused, answer_key):
    """Precision, recall and which innocents were wrongly accused."""
    m = score.metrics(accused, answer_key)
    kinds = {c["customer_id"]: c.get("kind", "traveller") for c in answer_key["innocent_but_strange"]}
    wrongly_accused = [kinds.get(c, "normal customer") for c in m["false_alarms"]]
    return {
        "precision": m["precision"],
        "recall": m["recall"],
        "innocents_accused": len(m["false_alarms"]),
        "fooled_by": ";".join(sorted(wrongly_accused)),
    }


def run_ml_detectors(level, seed):
    db_file, key_file = make_bank(level, seed)
    answer_key = score.load_answer_key(key_file)
    rows = []
    for name, rank in DETECTORS.items():
        ranked = list(rank(str(db_file)).index)
        rows.append({
            "level": level, "seed": seed, "detector": name,
            **mark_accusations(ranked[:ACCUSE_TOP], answer_key),
            "average_precision": score.ranking_metrics(ranked, answer_key)["average_precision"],
            "cost_usd": 0.0,
        })
    return rows


def run_agent(level, seed, client, policies):
    import agent
    db_file, key_file = make_bank(level, seed)
    queue = list(isolation_forest.rank_customers(str(db_file)).index[:AGENT_QUEUE])
    investigations = [agent.investigate(c, client, policies, db_file=db_file) for c in queue]
    accused = [r["customer_id"] for r in investigations if r["verdict"] == "fraud"]
    row = {
        "level": level, "seed": seed, "detector": "Isolation Forest + Claude agent",
        **mark_accusations(accused, score.load_answer_key(key_file)),
        "average_precision": None,
        "cost_usd": round(sum(r["cost_usd"] for r in investigations), 4),
        "errors": sum(1 for r in investigations if r["error"]),
    }
    return row, investigations


def summarise(table):
    """Average every detector's scores over all banks, as a markdown table."""
    lines = [
        "| Level | Detector | Banks | Precision | Recall | Avg. precision | Innocents accused per bank | Cost per bank |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (level, detector), group in table.groupby(["level", "detector"], sort=False):
        def pct(column):
            values = group[column].dropna()
            if values.empty:
                return "n/a"
            return f"{values.mean():.0%} ± {values.std(ddof=0):.0%}"
        lines.append(
            f"| {level} | {detector} | {len(group)} | {pct('precision')} | {pct('recall')} | "
            f"{pct('average_precision')} | {group['innocents_accused'].mean():.1f} | "
            f"${group['cost_usd'].mean():.2f} |"
        )

    # Which kinds of innocent customers fooled each detector, over all banks.
    lines += ["", "Innocent customers wrongly accused, by kind (total over all banks):", ""]
    for (level, detector), group in table.groupby(["level", "detector"], sort=False):
        kinds = pd.Series([k for cell in group["fooled_by"] for k in cell.split(";") if k])
        counts = ", ".join(f"{kind} {n}" for kind, n in kinds.value_counts().items()) or "none"
        lines.append(f"- {level}, {detector}: {counts}")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Test every detector on fresh banks.")
    parser.add_argument("--with-agent", action="store_true", help="also run the Claude agent (costs money)")
    parser.add_argument("--banks", type=int, default=len(SEEDS), help="how many banks per level")
    parser.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS, help="which difficulty levels")
    args = parser.parse_args()
    seeds = list(SEEDS)[:args.banks]
    levels = args.levels

    rows = []
    for level in levels:
        for seed in seeds:
            print(f"{level} bank, seed {seed}: ML detectors...", flush=True)
            rows += run_ml_detectors(level, seed)

    if args.with_agent:
        import anthropic
        from policy_search import PolicySearch
        from set_key import load_saved_key
        load_saved_key()
        client, policies = anthropic.Anthropic(), PolicySearch()
        logs = {}
        for level in levels:
            for seed in seeds:
                print(f"{level} bank, seed {seed}: Claude agent investigates {AGENT_QUEUE} customers...", flush=True)
                row, investigations = run_agent(level, seed, client, policies)
                rows.append(row)
                logs[f"{level}_seed{seed}"] = investigations
                # Save after every bank, so a crash never loses paid-for work.
                RESULTS_DIR.mkdir(exist_ok=True)
                (RESULTS_DIR / f"agent_experiments_{'_'.join(levels)}_{len(seeds)}banks.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
                print(f"   precision {row['precision'] or 0:.0%}, recall {row['recall']:.0%}, ${row['cost_usd']:.2f}")

    # The full free run owns the main files; any other run gets its own name, so it never overwrites them.
    full_run = levels == LEVELS and args.banks == len(SEEDS) and not args.with_agent
    tag = "" if full_run else "_" + "_".join(levels) + f"_{args.banks}banks" + ("_agent" if args.with_agent else "")
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"experiments{tag}.csv", index=False)
    summary = summarise(table)
    (RESULTS_DIR / f"experiments_summary{tag}.md").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
