import re

from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver

from medgemma_jev.meta_eval.dataset import EXPERIMENTS_DIR


def load_prompt(experiment: str) -> str:
    """Read the grader prompt of one experiment, experiments/<experiment>/prompt.md."""
    prompt = (EXPERIMENTS_DIR / experiment / "prompt.md").read_text().strip()
    # The solver fills the two placeholders; the scorer reads "criteria_met".
    for required in ("{conversation}", "{rubric}", '"criteria_met"'):
        if required not in prompt:
            raise ValueError(f"The prompt of {experiment} must contain {required}")
    return prompt


def conversation(state: TaskState) -> str:
    """Render the frozen trace the way HealthBench does: "role: content"."""
    return "\n\n".join(f"{m.role}: {m.text}" for m in state.messages)


@solver
def grade(experiment: str) -> Solver:
    """Ask the model under evaluation to grade the frozen trace against the rubric."""
    prompt = load_prompt(experiment)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        values = {
            "conversation": conversation(state),
            "rubric": state.metadata["rubric"],
        }
        # One pass, so placeholder text inside a conversation is left alone.
        filled = re.sub(r"\{(conversation|rubric)\}", lambda m: values[m[1]], prompt)
        # The grader sees only the grading prompt. The original trace is still
        # in the log as the sample's input.
        state.messages = [ChatMessageUser(content=filled)]
        return await generate(state)

    return solve
