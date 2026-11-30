"""
Dataset Utilities for ISL Gloss-to-English Translation
=======================================================
Loads, splits, and preprocesses the parallel gloss dataset.
"""

import os
import csv
import random
from typing import Optional


def load_dataset(csv_path: str) -> list[dict]:
    """Load the dataset from CSV file."""
    dataset = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset.append({
                "gloss": row["gloss"].strip(),
                "english": row["english"].strip(),
                "tense": row.get("tense", "present").strip(),
                "sentence_type": row.get("sentence_type", "statement").strip(),
            })
    return dataset


def split_dataset(dataset: list[dict], train_ratio=0.7, val_ratio=0.15, seed=42):
    """Split dataset into train, val, and test sets."""
    random.seed(seed)
    data = dataset.copy()
    random.shuffle(data)
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return data[:train_end], data[train_end:val_end], data[val_end:]


def save_split(split: list[dict], path: str):
    """Save a dataset split to CSV."""
    if not split:
        return
    fieldnames = ["gloss", "english", "tense", "sentence_type"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(split)
    print(f"Saved {len(split)} examples to {path}")


def prepare_for_model(dataset: list[dict], prefix: str = "translate ISL gloss to English: ") -> list[dict]:
    """Format examples for seq2seq model (adds instruction prefix)."""
    return [
        {
            "input_text": prefix + item["gloss"],
            "target_text": item["english"],
            "tense": item["tense"],
            "sentence_type": item["sentence_type"],
        }
        for item in dataset
    ]


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base, "data", "isl_dataset.csv")
    dataset = load_dataset(csv_path)
    print(f"Loaded {len(dataset)} examples")
    train, val, test = split_dataset(dataset)
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    save_split(train, os.path.join(base, "data", "train.csv"))
    save_split(val,   os.path.join(base, "data", "val.csv"))
    save_split(test,  os.path.join(base, "data", "test.csv"))
