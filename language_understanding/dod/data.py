"""GLUE data pipeline mirroring the ESM/WUDI expert recipe.

* tokenize with max_len (default 128), truncation only;
* sequential 90/10 split of the training split (10% = dev, for model selection),
  matching ``ESM-RoBERTa/utils.py::GLUEDataLoader.load_dataset``;
* official validation split is the test set (mnli -> validation_matched).
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dataclasses import dataclass
from typing import Optional

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class TaskSpec:
    keys: tuple
    num_labels: int
    metric: str
    test_split: str = "validation"


TASKS = {
    "cola": TaskSpec(("sentence", None), 2, "matthews_correlation"),
    "sst2": TaskSpec(("sentence", None), 2, "accuracy"),
    "mrpc": TaskSpec(("sentence1", "sentence2"), 2, "avg_acc_f1"),
    "stsb": TaskSpec(("sentence1", "sentence2"), 1, "avg_pearson_spearman"),
    "qqp": TaskSpec(("question1", "question2"), 2, "avg_acc_f1"),
    "mnli": TaskSpec(("premise", "hypothesis"), 3, "accuracy", "validation_matched"),
    "qnli": TaskSpec(("question", "sentence"), 2, "accuracy"),
    "rte": TaskSpec(("sentence1", "sentence2"), 2, "accuracy"),
}


def build_datasets(task: str, tokenizer: PreTrainedTokenizerBase, max_len: int = 128, val_ratio: float = 0.1):
    spec = TASKS[task]
    key_a, key_b = spec.keys
    raw = load_dataset("glue", task)

    def tokenize(examples):
        return tokenizer(
            examples[key_a],
            examples[key_b] if key_b else None,
            max_length=max_len,
            truncation=True,
            padding=False,
        )

    keep = {"input_ids", "attention_mask", "label"}
    raw = raw.map(tokenize, batched=True)
    raw = raw.remove_columns([c for c in raw["train"].column_names if c not in keep])

    n_train = len(raw["train"])
    n_dev = int(val_ratio * n_train)
    train_split = raw["train"].select(range(n_train - n_dev))
    dev_split = raw["train"].select(range(n_train - n_dev, n_train))
    test_split = raw[spec.test_split]
    return train_split, dev_split, test_split, spec


class PadCollator:
    """Pad to a fixed length (``max_len``) or to the batch max (dynamic)."""

    def __init__(self, pad_token_id: int, max_len: Optional[int]):
        self.pad_token_id = pad_token_id
        self.max_len = max_len

    def __call__(self, features):
        length = self.max_len or max(len(f["input_ids"]) for f in features)
        input_ids = torch.full((len(features), length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(features), length), dtype=torch.long)
        for i, f in enumerate(features):
            ids = torch.tensor(f["input_ids"], dtype=torch.long)
            input_ids[i, : len(ids)] = ids
            attention_mask[i, : len(ids)] = 1
        labels = torch.tensor([f["label"] for f in features], dtype=torch.float if isinstance(features[0]["label"], float) else torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class LengthBucketSampler(torch.utils.data.Sampler):
    """Shuffle-then-sort batching: similar lengths share a batch, so dynamic
    padding cuts the padded token count without changing the example set."""

    def __init__(self, lengths, batch_size, shuffle=True, seed=42, chunk_mult=50):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.chunk_size = batch_size * chunk_mult
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        import numpy as np

        rng = np.random.RandomState(self.seed + self.epoch)
        order = rng.permutation(len(self.lengths)) if self.shuffle else np.arange(len(self.lengths))
        batches = []
        for start in range(0, len(order), self.chunk_size):
            chunk = sorted(order[start:start + self.chunk_size].tolist(),
                           key=lambda i: self.lengths[i])
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j:j + self.batch_size])
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


def make_loader(
    dataset,
    tokenizer,
    batch_size: int,
    max_len: Optional[int],
    shuffle: bool,
    num_workers: int = 0,
    bucket: bool = False,
    seed: int = 42,
):
    collator = PadCollator(tokenizer.pad_token_id, max_len)
    kwargs = dict(collate_fn=collator, num_workers=num_workers, pin_memory=True, drop_last=False)
    if bucket:
        lengths = [len(ids) for ids in dataset["input_ids"]]
        sampler = LengthBucketSampler(lengths, batch_size, shuffle=shuffle, seed=seed)
        return DataLoader(dataset, batch_sampler=sampler, **kwargs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **kwargs)
