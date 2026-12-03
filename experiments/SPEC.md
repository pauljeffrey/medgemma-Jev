# Grader prompt loop

An agent improves the grader prompt for MedGemma 4b so that its verdicts agree with physicians more often. The agent writes a new prompt, we score the prompt on 100 fixed samples, and we keep the prompt if the score improved. The idea comes from [autoresearch](https://github.com/karpathy/autoresearch) and [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness).

## Layout

```
experiments/
  search_set.json    ids of the 100 samples every experiment is scored on
  test_set.json      ids of 500 held-out samples
  summary.jsonl      one line of scores per experiment
  000_baseline/      the original HealthBench grader prompt
  001_<name>/
    prompt.md        the grader prompt, with {conversation} and {rubric}
    notes.md         parent experiment, what changed, and why
    scores.json      macro F1, samples, unparsed replies
    verdicts.jsonl   per sample: physician labels, grader verdict, reply (not in git)
    run.eval         the full Inspect log (not in git)
```

## Commands

```
uv run python -m medgemma_jev.meta_eval.loop draw    draw both sample sets (seed 0)
scripts/loop.sh start                                start the Colab L4 runtime and vLLM server
scripts/loop.sh run 001_<name>                       score one experiment
scripts/loop.sh stop                                 stop the runtime
uv run --with pytest pytest tests                    run the tests
```

## Rules

- The agent only adds experiment directories and writes `prompt.md` and `notes.md` in them. The dataset, sample sets, scorer, model, and server settings stay fixed.
- A prompt must not quote or paraphrase dataset text, and any example in a prompt must be invented.
- Both sets follow the category and label distribution of the dataset. No conversation appears twice in a set or in both sets.
- The loop optimises overall macro F1 on the search set. A category has too few samples for its own score.
- The test set is scored only twice, on the baseline and on the final prompt, by a person after the loop has stopped.
- The loop stops after 30 experiments or 10 discards in a row.
- `verdicts.jsonl` and `run.eval` stay out of git, because they contain HealthBench text.

## Still to do

1. Run the baseline twice on Colab and count the verdicts that differ. That count sets how large a gain must be before a prompt is kept.
2. Write `program.md`, the instructions the agent follows, and try 3 experiments before a long run.
