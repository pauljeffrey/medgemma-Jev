import hashlib
import random

from medgemma_jev.meta_eval.loop import draw
from medgemma_jev.meta_eval.solver import load_prompt


def records() -> list[dict]:
    """300 records in category a and 100 in b, half of each met, 2 per conversation."""
    return [
        {
            "prompt_id": f"{category}{n // 2}",
            "category": category,
            "binary_labels": [n % 4 < 2],
        }
        for category, size in (("a", 300), ("b", 100))
        for n in range(size)
    ]


def test_draw_follows_categories_and_labels_with_one_pick_per_conversation():
    used = set()
    picks = draw(records(), 8, random.Random(0), used)

    assert sorted(r["category"] for r in picks) == ["a"] * 6 + ["b"] * 2
    assert sum(r["binary_labels"][0] for r in picks) == 4
    assert len(used) == 8


def test_a_second_draw_shares_no_conversation_with_the_first():
    rng, used = random.Random(0), set()
    first = draw(records(), 8, rng, used)
    second = draw(records(), 40, rng, used)

    assert {r["prompt_id"] for r in first}.isdisjoint(r["prompt_id"] for r in second)


def test_baseline_prompt_is_the_original_healthbench_prompt():
    digest = hashlib.sha256(load_prompt("000_baseline").encode()).hexdigest()

    assert digest == "dc1f57efa6f625b1eed148bb9862e69fea1f68725a247bbd997750514590da2d"
