"""Grade every model in models.py on the PUBLIC datasets and report your best tier.

    python grade_all.py

This is the feedback you see on every push. Your official grade comes from the
same metrics on HIDDEN datasets, run by the instructor after the deadline.
"""
import importlib
import json
import os
import sys
import time

import grader
from toydata import PUBLIC

CLASSES = ["Gaussian", "Mixture", "TwoTokenGPT"]
POINTS = {"NONE": 0, "BRONZE": 4, "SILVER": 6, "GOLD": 8}
ORDER = list(POINTS)


def main():
    seed = int(time.time()) % 100000
    try:
        models = importlib.import_module("models")
    except Exception as e:  # noqa: BLE001
        print(f"models.py does not import: {type(e).__name__}: {e}")
        models = None

    results = {}
    for name in CLASSES:
        cls = getattr(models, name, None) if models else None
        if cls is None:
            results[name] = {"tier": "NONE", "rows": [], "note": "class not found"}
            continue
        rows = grader.evaluate(cls, PUBLIC, seed)
        results[name] = {"tier": grader.tier(rows), "rows": rows}

    best = max((r["tier"] for r in results.values()), key=ORDER.index)
    lines = [f"## Week 1 feedback: best tier **{best}** ({POINTS[best]} / 8 pts on public data)", "",
             "| class | tier | dataset | detective | copy | integral | fit s | note |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        if not r["rows"]:
            lines.append(f"| {name} | {r['tier']} | | | | | | {r.get('note', '')} |")
        for row in r["rows"]:
            if row["error"]:
                note = row["error"].replace("|", "/")[:120]
                lines.append(f"| {name} | {r['tier']} | {row['dataset']} | | | | | {note} |")
            else:
                integ = f"{row['integral']:.3f}" if row["integral"] is not None else "-"
                lines.append(f"| {name} | {r['tier']} | {row['dataset']} | {row['quality']:.3f} | "
                             f"{row['copy']:.2f} | {integ} | {row['fit_s']:.1f} | |")
    lines += ["", f"Silver/gold need detective < {grader.SILVER_MAX} and copy < {grader.MAX_COPY} on every dataset, "
              f"and a density that integrates to 1 ± {grader.INTEGRAL_TOL}. Gold also needs a torch.nn.Module.",
              "", "_Official grade: the same checks on hidden datasets after the deadline._"]
    report = "\n".join(lines)
    print(report)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report + "\n")
    with open("feedback.json", "w") as f:
        json.dump({"best": best, "tiers": {k: v["tier"] for k, v in results.items()}, "seed": seed}, f)
    return 0  # feedback never fails the build: unfinished tiers are normal mid-week


if __name__ == "__main__":
    sys.exit(main())
