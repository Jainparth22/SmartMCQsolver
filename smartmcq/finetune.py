"""
Your fine-tuning finding, re-tested on grouped folds.

    python -m smartmcq.finetune

Three ways to use the same RoBERTa-base on the same folds:
  frozen   only the new scoring layer learns
  LoRA     the scoring layer and small low-rank updates (r=16) learn
  full     every weight learns
Your original used DeBERTa; this repeats the comparison, not those numbers.
Each finished fold is saved, so an interrupted run carries on where it stopped.
"""
import json
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoModelForMultipleChoice, AutoTokenizer

from .data import OPTIONS, answers, folds, load, strip_instructions
from .evaluate import RESULTS
from .features import ROBERTA_NAME
from .metrics import accuracy, map_at_3

LENGTH, BATCH, EPOCHS, SEED = 96, 4, 2, 42
PROGRESS = Path.home() / ".cache" / "smartmcq" / "finetune_folds.json"


def encode(rows):
    tokenizer = AutoTokenizer.from_pretrained(ROBERTA_NAME)
    questions = [strip_instructions(r["prompt"]) for r in rows for _ in OPTIONS]
    options = [r[c] for r in rows for c in OPTIONS]
    enc = tokenizer(questions, options, padding="max_length", truncation=True, max_length=LENGTH, return_tensors="pt")
    return enc.input_ids.view(len(rows), 5, -1), enc.attention_mask.view(len(rows), 5, -1)


def build(mode):
    torch.manual_seed(SEED)
    model = AutoModelForMultipleChoice.from_pretrained(ROBERTA_NAME)
    if mode == "frozen":
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "classifier" in name or "pooler" in name
        return model, 1e-3
    if mode == "LoRA":
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["query", "value"],
                            modules_to_save=["classifier", "pooler"], task_type=TaskType.SEQ_CLS)
        return get_peft_model(model, config), 1e-4
    return model, 2e-5


def train_and_score(mode, ids, mask, target, train, val):
    model, lr = build(mode)
    model.to("cuda")
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(parameters, lr=lr)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(SEED)
    model.train()
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(train)
        losses = []
        for start in range(0, len(order), BATCH):
            index = torch.from_numpy(order[start:start + BATCH])
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids[index].cuda(), attention_mask=mask[index].cuda()).logits
                loss = nn.functional.cross_entropy(logits, target[index].cuda())
            losses.append(loss.item())
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        # A failed run shows up here: loss stuck near ln(5) = 1.61, or not finite.
        finite = [x for x in losses if np.isfinite(x)]
        print(f"{mode}: epoch {epoch} loss by quarter "
              + " ".join(f"{np.mean(q):.3f}" for q in np.array_split(finite, 4))
              + f", not finite {len(losses) - len(finite)}, scale {scaler.get_scale():.0f}", flush=True)
    model.eval()

    def score(index):
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for start in range(0, len(index), 16):
                part = torch.from_numpy(index[start:start + 16])
                out.append(model(input_ids=ids[part].cuda(), attention_mask=mask[part].cuda()).logits.float().cpu())
        return torch.cat(out).numpy()

    on_val, on_train = score(val), score(train[:400])
    trainable = sum(p.numel() for p in parameters)
    del model
    torch.cuda.empty_cache()
    return on_val, on_train, trainable


def main():
    rows = load("train")
    ids, mask = encode(rows)
    target = torch.from_numpy(answers(rows))
    output = RESULTS / "finetune.json"
    report = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    done = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
    for mode in ("frozen", "LoRA", "full"):
        if mode in report:
            continue
        finished = done.setdefault(mode, [])
        for number, (train, val) in enumerate(folds(rows, "grouped"), 1):
            if number <= len(finished):
                continue
            on_val, on_train, trainable = train_and_score(mode, ids, mask, target, train, val)
            truth = answers([rows[i] for i in val])
            finished.append({"map3": map_at_3(on_val, truth), "accuracy": accuracy(on_val, truth),
                             "map3_on_training_rows": map_at_3(on_train, answers([rows[i] for i in train[:400]])),
                             "trainable_parameters": int(trainable)})
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            PROGRESS.write_text(json.dumps(done), encoding="utf-8")
            print(f"{mode}: fold {number} MAP@3 {finished[-1]['map3']:.3f} "
                  f"(on training rows {finished[-1]['map3_on_training_rows']:.3f})", flush=True)
        column = lambda key: [fold[key] for fold in finished]
        report[mode] = {"map3_mean": round(float(np.mean(column("map3"))), 4),
                        "map3_std": round(float(np.std(column("map3"))), 4),
                        "accuracy_mean": round(float(np.mean(column("accuracy"))), 4),
                        "map3_on_training_rows": round(float(np.mean(column("map3_on_training_rows"))), 4),
                        "trainable_parameters": finished[-1]["trainable_parameters"], "epochs": EPOCHS}
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"RESULT {mode:8} MAP@3 {report[mode]['map3_mean']:.3f} ± {report[mode]['map3_std']:.3f}", flush=True)

if __name__ == "__main__":
    main()
