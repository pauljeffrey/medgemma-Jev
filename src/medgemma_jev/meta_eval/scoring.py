import re

from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    grouped,
    metric,
    scorer,
)
from inspect_ai.solver import TaskState

# The grader is asked for JSON with a boolean "criteria_met" field. The leading
# ".*" makes the pattern read the last occurrence in the reply.
GRADE_PATTERN = r'(?is).*"criteria_met"\s*:\s*(true|false)'

MET = 1
NOT_MET = 0


def f1(tp: int, fp: int, fn: int) -> float:
    """F1 for one class.

    NaN when the grader never chose this class or no physician ever did,
    because then there is nothing to measure.
    """
    # tp: hits,         grader said this class, physician said this class
    # fp: false alarms, grader said this class, physician said the other
    # fn: misses,       grader said the other class, physician said this class
    if tp + fp == 0 or tp + fn == 0:
        return float("nan")
    return 2 * tp / (2 * tp + fp + fn)


def macro_f1_from_pairs(pairs: list[tuple[bool, bool]]) -> float:
    """Macro F1 over (grader said met, physician said met) pairs."""
    both_met = 0
    both_not_met = 0
    only_grader_met = 0
    only_physician_met = 0

    for grader_met, physician_met in pairs:
        if grader_met and physician_met:
            both_met += 1
        elif not grader_met and not physician_met:
            both_not_met += 1
        elif grader_met:
            only_grader_met += 1
        else:
            only_physician_met += 1

    # The same four counts give both scores. A disagreement that is a false
    # alarm for one class is a miss for the other, so the last two swap.
    f1_met = f1(
        tp=both_met,  # hits
        fp=only_grader_met,  # false alarms
        fn=only_physician_met,  # misses
    )
    f1_not_met = f1(
        tp=both_not_met,  # hits
        fp=only_physician_met,  # false alarms
        fn=only_grader_met,  # misses
    )
    return (f1_met + f1_not_met) / 2


def grader_physician_pairs(scores: list[SampleScore]) -> list[tuple[bool, bool]]:
    """One (grader said met, physician said met) pair per physician per sample."""
    pairs = []
    for sample_score in scores:
        grader_value = sample_score.score.value
        if grader_value not in (MET, NOT_MET):
            # The grader's reply could not be parsed, so there is no verdict.
            continue
        grader_met = grader_value == MET
        for physician_met in sample_score.sample_metadata["binary_labels"]:
            pairs.append((grader_met, physician_met))
    return pairs


@metric
def macro_f1() -> Metric:
    """Agreement between the grader and each physician, as macro F1."""

    def compute(scores: list[SampleScore]) -> float:
        return macro_f1_from_pairs(grader_physician_pairs(scores))

    return compute


@scorer(metrics=[grouped(macro_f1(), "category", all="samples")])
def grader_verdict() -> Scorer:
    """Read the grader's met / not-met verdict out of its reply."""

    async def score(state: TaskState, target: Target) -> Score:
        reply = state.output.completion
        match = re.search(GRADE_PATTERN, reply)
        if match is None:
            return Score.unscored(reason="grader_failed", answer=reply)
        met = match.group(1).lower() == "true"
        return Score(value=MET if met else NOT_MET, answer=reply)

    return score
