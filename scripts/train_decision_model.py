"""Fine-tune MedGemma 1.5 4B as a decision model on Modal via Unsloth.

Targets ``unsloth/medgemma-1.5-4b-it`` on ``daveokpare/healthbench-decisions``.
H100 SXM5 (80 GB, $4.29/hr) is both fastest and cheapest: this run is deeply
compute-bound (B * S ~ 3,050 >> B_crit = 295 tok), and BF16 LoRA at B=2, S=4096
peaks ~40 GiB without gradient checkpointing (-32.7% FLOPs/tok: 20.18G -> 13.58G).

Never call ``FastDecisionModel.split_holdout`` on ``train`` (shared ``prompt_id``
leaks conversations across splits); use ``validation`` and opt into ``test`` via
``--eval-test``. To use a named Modal secret instead of local ``HF_TOKEN``, swap
``secrets`` for ``[modal.Secret.from_name("huggingface-secret")]``.

Usage:
    modal run scripts/train_decision_model.py --smoke-samples 256 --max-steps 10
    modal run scripts/train_decision_model.py
    modal run scripts/train_decision_model.py --eval-test
"""

from __future__ import annotations

import json
import os
import pathlib

import modal

MODEL_NAME = "unsloth/medgemma-1.5-4b-it"
DATASET_NAME = "daveokpare/healthbench-decisions"

app = modal.App("medgemma-decision-train")

# GitHub main includes Gemma 3 + Clef FORCE_FLOAT32 fix (#14439 / PRs #14485, #14640).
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
secrets = (
    [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})]
    if os.environ.get("HF_TOKEN")
    else []
)


@app.function(
    image=image, gpu="H100", timeout=7200, volumes={"/vol": volume}, secrets=secrets
)
def train(
    run_name: str = "medgemma-1.5-4b-decision",
    epochs: float = 2.0,
    max_steps: int = -1,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    head_lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 16,
    max_seq_length: int = 4096,
    head_max_len: int = 1024,
    load_in_4bit: bool = False,
    gradient_checkpointing: bool = False,
    smoke_samples: int = 0,
    eval_test: bool = False,
    seed: int = 3407,
) -> dict:
    # Import unsloth before torch/transformers/peft so all patches apply cleanly.
    from unsloth import (  # isort: skip
        DecisionTrainer,
        FastDecisionModel,
        is_bfloat16_supported,
    )

    import torch
    from datasets import load_dataset
    from transformers import TrainingArguments

    def _with_object_states(ds):
        return [{**row, "state": json.loads(row["state"])} for row in ds]

    run_dir = pathlib.Path("/vol/runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=load_in_4bit,
        token=os.environ.get("HF_TOKEN"),
    )

    # Defaults (max_len=512, head_max_len=192) clip/drop most rows on this dataset.
    model.decision_config["max_len"] = max_seq_length
    model.decision_config["head_max_len"] = head_max_len
    print(f"Tokenizer type: {type(tokenizer)}")
    print(f"decision_config: {model.decision_config}")

    model = FastDecisionModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0,
        use_gradient_checkpointing="unsloth" if gradient_checkpointing else False,
        random_state=seed,
    )

    train_ds = load_dataset(DATASET_NAME, split="train")
    val_ds = load_dataset(DATASET_NAME, split="validation")
    if smoke_samples > 0:
        train_ds = train_ds.select(range(min(smoke_samples, len(train_ds))))
        val_ds = val_ds.select(range(min(max(16, smoke_samples // 4), len(val_ds))))

    train_items, train_report = FastDecisionModel.build_dataset(
        _with_object_states(train_ds), tokenizer, model
    )
    eval_items, eval_report = FastDecisionModel.build_dataset(
        _with_object_states(val_ds), tokenizer, model
    )
    print(f"Train build report: {train_report}")
    print(f"Val build report: {eval_report}")

    trainer = DecisionTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_items,
        eval_dataset=eval_items,
        head_learning_rate=head_lr,
        args=TrainingArguments(
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            num_train_epochs=epochs,
            max_steps=max_steps,
            learning_rate=lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,
            weight_decay=0.01,
            bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(),
            train_sampling_strategy="group_by_length",
            eval_strategy="no",
            save_strategy="no",
            logging_steps=1 if 0 < max_steps <= 50 else 10,
            output_dir=str(run_dir / "checkpoints"),
            report_to="none",
            seed=seed,
        ),
    )
    trainer.train()

    cal_metrics = FastDecisionModel.calibrate(model, tokenizer, eval_items)
    val_metrics = FastDecisionModel.evaluate(model, tokenizer, eval_items)

    test_report = test_metrics = None
    if eval_test:
        test_ds = load_dataset(DATASET_NAME, split="test")
        if smoke_samples > 0:
            test_ds = test_ds.select(
                range(min(max(16, smoke_samples // 4), len(test_ds)))
            )
        test_items, test_report = FastDecisionModel.build_dataset(
            _with_object_states(test_ds), tokenizer, model
        )
        print(f"Test build report: {test_report}")
        test_metrics = FastDecisionModel.evaluate(model, tokenizer, test_items)

    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "model_name": MODEL_NAME,
        "dataset_name": DATASET_NAME,
        "run_name": run_name,
        "hyperparameters": {
            "epochs": epochs,
            "max_steps": max_steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "lr": lr,
            "head_lr": head_lr,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "max_seq_length": max_seq_length,
            "head_max_len": head_max_len,
            "load_in_4bit": load_in_4bit,
            "smoke_samples": smoke_samples,
            "gradient_checkpointing": gradient_checkpointing,
            "eval_test": eval_test,
            "seed": seed,
        },
        "tokenizer_type": type(tokenizer).__name__,
        "decision_config": model.decision_config,
        "build_reports": {
            "train": train_report,
            "validation": eval_report,
            "test": test_report,
        },
        "calibration": cal_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "artifact_dir": str(final_dir),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    volume.commit()

    # Run sanity check after saving so a formatting quirk cannot lose the checkpoint.
    try:
        FastDecisionModel.for_inference(model)
        sample = val_ds[0]
        sample_pred = FastDecisionModel.predict(
            model,
            tokenizer,
            state=json.loads(sample["state"]),
            questions=json.loads(sample["questions"]),
        )
        print("Sample gold:", sample["gold"])
        print("Sample pred:", sample_pred)
    except Exception as exc:  # noqa: BLE001
        print(f"Sanity check predict failed: {exc}")

    return summary


@app.local_entrypoint()
def main(
    run_name: str = "medgemma-1.5-4b-decision",
    epochs: float = 2.0,
    max_steps: int = -1,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    head_lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 16,
    max_seq_length: int = 4096,
    head_max_len: int = 1024,
    load_in_4bit: bool = False,
    gradient_checkpointing: bool = False,
    smoke_samples: int = 0,
    eval_test: bool = False,
    seed: int = 3407,
) -> None:
    metrics = train.remote(
        run_name=run_name,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        head_lr=head_lr,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        max_seq_length=max_seq_length,
        head_max_len=head_max_len,
        load_in_4bit=load_in_4bit,
        gradient_checkpointing=gradient_checkpointing,
        smoke_samples=smoke_samples,
        eval_test=eval_test,
        seed=seed,
    )
    print(json.dumps(metrics, indent=2, default=str))
