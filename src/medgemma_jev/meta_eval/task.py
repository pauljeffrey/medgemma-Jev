from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig

from medgemma_jev.meta_eval import grade, grader_verdict, load_meta_dataset


@task
def healthbench_meta_eval(
    experiment: str = "000_baseline", sample_set: str | None = None
) -> Task:
    """Measure how closely a grader model agrees with physicians.

    The model named by --model is the grader under evaluation. It grades with
    experiments/<experiment>/prompt.md. -T sample_set=search or test grades
    only that fixed set of samples.
    """
    return Task(
        dataset=load_meta_dataset(sample_set),
        solver=grade(experiment),
        scorer=grader_verdict(),
        # Temperature 0 so that repeated runs of the same grader are comparable.
        config=GenerateConfig(temperature=0.0),
    )
