"""Evaluate a saved Unsloth decision model on Modal.

Reloads ``/vol/runs/<run_name>/final`` from ``medgemma-decision-vol`` and computes
soft-weighted and per-physician Macro F1, AUC, and log loss alongside train-mean
baselines. Saves predictions and metrics back to the volume.

Usage:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --with modal modal run \
        scripts/eval_decision_model.py --run-name medgemma-1.5-4b-decision-e2 --split validation
"""

from __future__ import annotations

import json
import pathlib

import modal

DATASET_NAME = "daveokpare/healthbench-decisions"
SMALLEST_PROBABILITY = 1e-4

app = modal.App("medgemma-decision-eval")

# Keep identical to scripts/train_decision_model.py to reuse Modal's cached image.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch",
        "unsloth @ git+https://github.com/unslothai/unsloth.git",
        "unsloth_zoo",
        "transformers>=4.50.0",
        "datasets",
        "accelerate",
        "peft",
        "bitsandbytes",
        "huggingface_hub",
        "hf_transfer",
    )
    .env({"HF_HOME": "/vol/hf_cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

volume = modal.Volume.from_name("medgemma-decision-vol", create_if_missing=True)


def _log_loss(predicted, gold, np) -> float:
    clipped = np.clip(predicted, SMALLEST_PROBABILITY, 1.0 - SMALLEST_PROBABILITY)
    return float(
        -np.mean(gold * np.log(clipped) + (1.0 - gold) * np.log(1.0 - clipped))
    )


def _auc(predicted, gold, np) -> float:
    values, position = np.unique(predicted, return_inverse=True)
    yes = np.bincount(position, weights=gold, minlength=len(values))
    no = np.bincount(position, weights=1.0 - gold, minlength=len(values))
    if not yes.sum() or not no.sum():
        return float("nan")
    lower_no = np.cumsum(no) - no
    pairs_in_order = yes * (lower_no + no / 2.0)
    return float(pairs_in_order.sum() / (yes.sum() * no.sum()))


def _macro_f1(predicted, gold, cutoff: float) -> float:
    said_yes = predicted > cutoff
    right_yes = float(gold[said_yes].sum())
    right_no = float((1.0 - gold[~said_yes]).sum())
    wrong = float(len(gold)) - right_yes - right_no
    f1_yes = 2.0 * right_yes / (2.0 * right_yes + wrong) if right_yes else 0.0
    f1_no = 2.0 * right_no / (2.0 * right_no + wrong) if right_no else 0.0
    return (f1_yes + f1_no) / 2.0


def _best_cutoff_f1(predicted, gold, np) -> tuple[float, float]:
    best_cutoff = 0.5
    best_f1 = -1.0
    for cutoff in np.arange(0.05, 0.951, 0.01):
        score = _macro_f1(predicted, gold, float(cutoff))
        if score > best_f1:
            best_f1 = score
            best_cutoff = round(float(cutoff), 2)
    return best_cutoff, best_f1


def _physician_macro_f1(
    predicted, labels_list: list[list[bool]], cutoff: float
) -> float:
    both_met = both_not_met = only_pred_met = only_phys_met = 0
    for prob, phys_labels in zip(predicted, labels_list, strict=True):
        pred_met = bool(prob > cutoff)
        for phys_met in phys_labels:
            if pred_met and phys_met:
                both_met += 1
            elif not pred_met and not phys_met:
                both_not_met += 1
            elif pred_met:
                only_pred_met += 1
            else:
                only_phys_met += 1
    f1_met = (
        2.0 * both_met / (2.0 * both_met + only_pred_met + only_phys_met)
        if both_met
        else 0.0
    )
    f1_not_met = (
        2.0 * both_not_met / (2.0 * both_not_met + only_phys_met + only_pred_met)
        if both_not_met
        else 0.0
    )
    return (f1_met + f1_not_met) / 2.0


def _summarize_soft(predicted, gold, np, cutoff: float) -> dict[str, float]:
    best_cutoff, best_f1 = _best_cutoff_f1(predicted, gold, np)
    return {
        "log_loss": round(_log_loss(predicted, gold, np), 4),
        "auc": round(_auc(predicted, gold, np), 4),
        "macro_f1_at_0_5": round(_macro_f1(predicted, gold, 0.5), 4),
        "eval_cutoff": cutoff,
        "macro_f1_at_cutoff": round(_macro_f1(predicted, gold, cutoff), 4),
        "best_cutoff": best_cutoff,
        "best_macro_f1": round(best_f1, 4),
    }


@app.function(image=image, gpu="H100", timeout=1800, volumes={"/vol": volume})
def evaluate_run(
    run_name: str = "medgemma-1.5-4b-decision-e2",
    split: str = "validation",
    max_seq_length: int = 4096,
    cutoff: float = 0.67,
) -> dict:
    # Import unsloth before torch/transformers so all patches apply cleanly.
    from unsloth import FastDecisionModel  # isort: skip

    import numpy as np
    import torch
    from datasets import load_dataset

    run_dir = pathlib.Path("/vol/runs") / run_name
    model_dir = run_dir / "final"
    print(f"Reloading model from {model_dir} ...")

    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=str(model_dir),
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    print(f"Tokenizer type: {type(tokenizer)}")
    print(f"decision_config: {model.decision_config}")
    FastDecisionModel.for_inference(model)

    train_ds = load_dataset(DATASET_NAME, split="train")
    eval_ds = load_dataset(DATASET_NAME, split=split)

    # Train-split base rates for leak-free baselines.
    q_totals: dict[str, list[float]] = {}
    all_train_golds: list[float] = []
    for row in train_ds:
        for qid, val in json.loads(row["gold"]).items():
            g = float(val["noul"])
            all_train_golds.append(g)
            q_totals.setdefault(qid, []).append(g)
    global_mean = float(np.mean(all_train_golds))
    question_means = {qid: float(np.mean(vals)) for qid, vals in q_totals.items()}

    records: list[dict] = []
    preds: list[float] = []
    golds: list[float] = []
    phys_lists: list[list[bool]] = []
    q_baseline_preds: list[float] = []

    total_rows = len(eval_ds)
    for idx, row in enumerate(eval_ds):
        state = json.loads(row["state"])
        questions = json.loads(row["questions"])
        gold_map = json.loads(row["gold"])
        phys_map = json.loads(row["physician_labels"])

        answers = FastDecisionModel.predict(
            model, tokenizer, state=state, questions=questions
        )
        for qid, gold_entry in gold_map.items():
            pred_prob = float(answers[qid]["noul"])
            gold_prob = float(gold_entry["noul"])
            phys_labels = [bool(x) for x in phys_map[qid]]
            preds.append(pred_prob)
            golds.append(gold_prob)
            phys_lists.append(phys_labels)
            q_baseline_preds.append(question_means.get(qid, global_mean))
            records.append(
                {
                    "id": row["id"],
                    "question_id": qid,
                    "predicted": pred_prob,
                    "gold": gold_prob,
                    "physician_labels": phys_labels,
                }
            )
        if (idx + 1) % 250 == 0 or (idx + 1) == total_rows:
            print(f"Predicted {idx + 1}/{total_rows} rows ({len(preds)} questions)")

    pred_arr = np.asarray(preds, dtype=float)
    gold_arr = np.asarray(golds, dtype=float)
    q_base_arr = np.asarray(q_baseline_preds, dtype=float)
    const_arr = np.full_like(gold_arr, global_mean)

    # Expand per-physician boolean pairs for HealthBench-style scoring.
    phys_pred = np.asarray(
        [p for p, labels in zip(preds, phys_lists, strict=True) for _ in labels],
        dtype=float,
    )
    phys_true = np.asarray(
        [1.0 if lab else 0.0 for labels in phys_lists for lab in labels],
        dtype=float,
    )
    best_soft_cutoff, _ = _best_cutoff_f1(pred_arr, gold_arr, np)
    best_phys_cutoff = 0.5
    best_phys_f1 = -1.0
    for cand in np.arange(0.05, 0.951, 0.01):
        score = _physician_macro_f1(pred_arr, phys_lists, float(cand))
        if score > best_phys_f1:
            best_phys_f1 = score
            best_phys_cutoff = round(float(cand), 2)

    eps = 1e-12
    entropy_floor = float(
        -np.mean(
            gold_arr * np.log(np.clip(gold_arr, eps, 1.0))
            + (1.0 - gold_arr) * np.log(np.clip(1.0 - gold_arr, eps, 1.0))
        )
    )

    summary = {
        "run_name": run_name,
        "split": split,
        "rows": total_rows,
        "questions": len(preds),
        "physician_labels": len(phys_true),
        "decision_config": model.decision_config,
        "model_soft": _summarize_soft(pred_arr, gold_arr, np, cutoff),
        "model_physician": {
            "auc": round(_auc(phys_pred, phys_true, np), 4),
            "log_loss": round(_log_loss(phys_pred, phys_true, np), 4),
            "macro_f1_at_0_5": round(_physician_macro_f1(pred_arr, phys_lists, 0.5), 4),
            "eval_cutoff": cutoff,
            "macro_f1_at_cutoff": round(
                _physician_macro_f1(pred_arr, phys_lists, cutoff), 4
            ),
            "best_cutoff": best_phys_cutoff,
            "best_macro_f1": round(best_phys_f1, 4),
            "macro_f1_at_soft_best_cutoff": round(
                _physician_macro_f1(pred_arr, phys_lists, best_soft_cutoff), 4
            ),
        },
        "baselines": {
            "constant_base_rate": {
                "train_mean": round(global_mean, 4),
                **_summarize_soft(const_arr, gold_arr, np, cutoff),
            },
            "question_average_only": _summarize_soft(q_base_arr, gold_arr, np, cutoff),
            "irreducible_entropy_floor": round(entropy_floor, 4),
        },
    }

    preds_path = run_dir / f"{split}_predictions.jsonl"
    preds_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    metrics_path = run_dir / f"{split}_eval_metrics.json"
    metrics_path.write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    run_name: str = "medgemma-1.5-4b-decision-e2",
    split: str = "validation",
    cutoff: float = 0.67,
) -> None:
    metrics = evaluate_run.remote(run_name=run_name, split=split, cutoff=cutoff)
    print(json.dumps(metrics, indent=2, default=str))
