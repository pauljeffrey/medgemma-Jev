"""Tools for the grader prompt loop.

Usage: uv run python -m medgemma_jev.meta_eval.loop draw
       uv run python -m medgemma_jev.meta_eval.loop record EXPERIMENT
"""

import json
import math
import random
import sys

from inspect_ai.log import read_eval_log

from medgemma_jev.meta_eval.dataset import EXPERIMENTS_DIR, META_DATASET_PATH, sample_id
from medgemma_jev.meta_eval.scoring import MET, NOT_MET, macro_f1_from_pairs

SET_SIZES = {"search": 100, "test": 500}


def draw(
    records: list[dict], size: int, rng: random.Random, used: set[str]
) -> list[dict]:
    """Pick `size` records at even steps through the records ordered by category and label.

    Even steps give each category its share of the picks and keep its mix of
    met and not-met labels. A conversation is picked at most once: its id is
    added to `used`, and a pick from a used conversation moves to the next record.
    """
    ordered = sorted(
        rng.sample(records, len(records)),
        key=lambda r: (
            r["category"],
            sum(r["binary_labels"]) / len(r["binary_labels"]),
        ),
    )
    step = len(ordered) / size
    start = rng.random() * step
    picks = []
    for pick in range(size):
        i = int(start + pick * step)
        while ordered[i % len(ordered)]["prompt_id"] in used:
            i += 1
        picks.append(ordered[i % len(ordered)])
        used.add(picks[-1]["prompt_id"])
    return picks


def draw_sets(seed: int = 0) -> None:
    """Write the ids of the search set and of the test set, which share no conversation."""
    records = [json.loads(line) for line in META_DATASET_PATH.read_text().splitlines()]
    rng, used = random.Random(seed), set()
    for name, size in SET_SIZES.items():
        ids = [sample_id(r) for r in draw(records, size, rng, used)]
        (EXPERIMENTS_DIR / f"{name}_set.json").write_text(
            json.dumps(ids, indent=1) + "\n"
        )


def record(experiment: str) -> dict:
    """Turn experiments/<experiment>/run.eval into verdicts.jsonl, scores.json and a summary line."""
    directory = EXPERIMENTS_DIR / experiment
    rows = []
    for sample in read_eval_log(str(directory / "run.eval")).samples:
        score = next(iter(sample.scores.values()))
        rows.append(
            {
                "id": sample.id,
                "category": sample.metadata["category"],
                "physician_labels": sample.metadata["binary_labels"],
                # None when the scorer could not read a verdict from the reply.
                "grader_met": score.value == MET
                if score.value in (MET, NOT_MET)
                else None,
                "reply": score.answer,
            }
        )
    parsed = [r for r in rows if r["grader_met"] is not None]
    f1 = macro_f1_from_pairs(
        [(r["grader_met"], p) for r in parsed for p in r["physician_labels"]]
    )
    scores = {
        "experiment": experiment,
        # Undefined when the grader gave one verdict only; JSON has no NaN.
        "macro_f1": None if math.isnan(f1) else round(f1, 4),
        "samples": len(rows),
        "unparsed": len(rows) - len(parsed),
    }
    (directory / "verdicts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (directory / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    with open(EXPERIMENTS_DIR / "summary.jsonl", "a") as summary:
        summary.write(json.dumps(scores) + "\n")
    return scores


if __name__ == "__main__":
    print(draw_sets() if sys.argv[1] == "draw" else record(sys.argv[2]))
