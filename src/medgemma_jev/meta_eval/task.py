from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig

from medgemma_jev.meta_eval import grade, grader_verdict, load_meta_dataset


@task
def healthbench_meta_eval() -> Task:
    """Measure how closely a grader model agrees with physicians.

    The model named by --model is the grader under evaluation.
    """
    return Task(
        dataset=load_meta_dataset(),
        solver=grade(),
        scorer=grader_verdict(),
        # Temperature 0 so that repeated runs of the same grader are comparable.
        config=GenerateConfig(temperature=0.0),
    )
