"""
Fine-Tuning Script for ISL Gloss-to-English Translation
=======================================================
Supports both mT5-small and Flan-T5-small models.

Usage:
    python src/train_model.py --model mt5     --epochs 20 --batch_size 8
    python src/train_model.py --model flan_t5 --epochs 20 --batch_size 8
"""

import os
import sys
import argparse
import csv
import json
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset_utils import load_dataset, split_dataset, prepare_for_model

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

MODEL_CONFIG = {
    "mt5": {
        "model_name": "google/mt5-small",
        "prefix": "translate ISL gloss to English: ",
        "output_dir": "models/mt5_isl",
        "max_input_length": 48,
        "max_target_length": 48,
        "direction": "gloss2en",
    },
    "flan_t5": {
        "model_name": "google/flan-t5-small",
        "prefix": "Translate the following Indian Sign Language gloss sequence to natural English: ",
        "output_dir": "models/flan_t5_isl",
        "max_input_length": 48,
        "max_target_length": 48,
        "direction": "gloss2en",
    },
    "flan_t5_en2gloss": {
        "model_name": "google/flan-t5-small",
        "prefix": "Translate English to ISL gloss: ",
        "output_dir": "models/flan_t5_en2gloss",
        "max_input_length": 48,
        "max_target_length": 48,
        "direction": "en2gloss",
    },
    "mt5_en2gloss": {
        "model_name": "google/mt5-small",
        "prefix": "translate English to ISL gloss: ",
        "output_dir": "models/mt5_en2gloss",
        "max_input_length": 48,
        "max_target_length": 48,
        "direction": "en2gloss",
    },
}


def train(model_key: str, epochs: int = 20, batch_size: int = 8, lr: float = 5e-4, resume: bool = False):
    try:
        import torch
        from torch.utils.data import Dataset as TorchDataset
        from transformers import (
            AutoTokenizer, AutoModelForSeq2SeqLM,
            DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments,
        )
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        print("Run:  pip install torch transformers datasets sentencepiece")
        sys.exit(1)

    cfg = MODEL_CONFIG[model_key]
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "isl_dataset.csv")

    print(f"\n{'='*60}")
    print(f"  Training Model : {cfg['model_name']}")
    print(f"  Epochs         : {epochs}")
    print(f"  Batch Size     : {batch_size}")
    print(f"{'='*60}\n")

    # Load train/val splits directly if available for exact consistency
    train_csv = os.path.join(base_dir, "data", "train.csv")
    val_csv   = os.path.join(base_dir, "data", "val.csv")
    if os.path.isfile(train_csv) and os.path.isfile(val_csv):
        train_raw = load_dataset(train_csv)
        val_raw   = load_dataset(val_csv)
    else:
        raw = load_dataset(data_path)
        train_raw, val_raw, _ = split_dataset(raw)

    if cfg.get("direction") == "en2gloss":
        train_data = [
            {"input_text": cfg["prefix"] + x["english"], "target_text": x["gloss"]}
            for x in train_raw
        ]
        val_data = [
            {"input_text": cfg["prefix"] + x["english"], "target_text": x["gloss"]}
            for x in val_raw
        ]
    else:
        train_data = prepare_for_model(train_raw, cfg["prefix"])
        val_data   = prepare_for_model(val_raw,   cfg["prefix"])

    if "mt5" in model_key:
        local_mt5 = os.path.join(base_dir, "pretrained_mt5_small")
        model_source = local_mt5 if os.path.isdir(local_mt5) else cfg["model_name"]
    else:
        model_source = cfg["model_name"]

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model     = AutoModelForSeq2SeqLM.from_pretrained(model_source)

    class ISLSeq2SeqDataset(TorchDataset):
        def __init__(self, items):
            texts = [x["input_text"] for x in items]
            targets = [x["target_text"] for x in items]
            enc = tokenizer(
                texts,
                max_length=cfg["max_input_length"],
                truncation=True,
                padding="max_length",
            )
            lbl = tokenizer(
                text_target=targets,
                max_length=cfg["max_target_length"],
                truncation=True,
                padding="max_length",
            )
            pad_id = tokenizer.pad_token_id
            self.input_ids = enc["input_ids"]
            self.attention_mask = enc["attention_mask"]
            self.labels = [
                [(tok if tok != pad_id else -100) for tok in seq]
                for seq in lbl["input_ids"]
            ]

        def __len__(self):
            return len(self.input_ids)

        def __getitem__(self, idx):
            return {
                "input_ids": self.input_ids[idx],
                "attention_mask": self.attention_mask[idx],
                "labels": self.labels[idx],
            }

    train_dataset = ISLSeq2SeqDataset(train_data)
    val_dataset   = ISLSeq2SeqDataset(val_data)

    output_dir = os.path.join(base_dir, cfg["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    import inspect
    arg_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in arg_params else "evaluation_strategy"

    training_kwargs = {
        "output_dir": output_dir,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "learning_rate": lr,
        "warmup_steps": 10,
        "weight_decay": 0.01,
        "logging_steps": 5,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "predict_with_generate": True,
        "fp16": torch.cuda.is_available(),
        "report_to": "none",
    }
    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)

    trainer_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    tok_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        **{tok_key: tokenizer},
    )

    start = time.time()
    trainer.train(resume_from_checkpoint=resume)
    elapsed = time.time() - start

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training metadata
    meta = {
        "model_key": model_key,
        "model_name": cfg["model_name"],
        "epochs": epochs,
        "batch_size": batch_size,
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "training_time_seconds": round(elapsed, 2),
    }
    with open(os.path.join(output_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅ Model saved to: {output_dir}")
    print(f"   Training time : {elapsed:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ISL Gloss-to-English model")
    parser.add_argument("--model",      choices=["mt5", "flan_t5", "flan_t5_en2gloss", "mt5_en2gloss"], default="mt5")
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch_size", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=5e-4)
    parser.add_argument("--resume",     action="store_true")
    args = parser.parse_args()
    train(args.model, args.epochs, args.batch_size, args.lr, args.resume)
