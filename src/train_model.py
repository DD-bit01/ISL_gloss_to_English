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
        "max_input_length": 64,
        "max_target_length": 64,
    },
    "flan_t5": {
        "model_name": "google/flan-t5-small",
        "prefix": "Translate the following Indian Sign Language gloss sequence to natural English: ",
        "output_dir": "models/flan_t5_isl",
        "max_input_length": 128,
        "max_target_length": 64,
    },
}


def train(model_key: str, epochs: int = 20, batch_size: int = 8, lr: float = 5e-4):
    try:
        import torch
        from transformers import (
            AutoTokenizer, AutoModelForSeq2SeqLM,
            DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments,
        )
        from datasets import Dataset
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

    # Load and split data
    raw = load_dataset(data_path)
    train_raw, val_raw, _ = split_dataset(raw)
    train_data = prepare_for_model(train_raw, cfg["prefix"])
    val_data   = prepare_for_model(val_raw,   cfg["prefix"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model     = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])

    def tokenize_fn(examples):
        model_inputs = tokenizer(
            examples["input_text"],
            max_length=cfg["max_input_length"],
            truncation=True,
            padding="max_length",
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                examples["target_text"],
                max_length=cfg["max_target_length"],
                truncation=True,
                padding="max_length",
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_dataset = Dataset.from_list(train_data).map(tokenize_fn, batched=True)
    val_dataset   = Dataset.from_list(val_data).map(tokenize_fn, batched=True)

    output_dir = os.path.join(base_dir, cfg["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_steps=10,
        weight_decay=0.01,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    start = time.time()
    trainer.train()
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
    parser.add_argument("--model",      choices=["mt5", "flan_t5"], default="mt5")
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch_size", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=5e-4)
    args = parser.parse_args()
    train(args.model, args.epochs, args.batch_size, args.lr)
