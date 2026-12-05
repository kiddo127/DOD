"""Karpathy-split datasets and CLIP transforms.

Training samples one image at a time and picks one of its captions per item,
so a batch never contains two rows of the same image (which would create false
negatives for the standard single-positive CLIP loss).
"""

from __future__ import annotations

import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD


def build_train_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size, scale=(0.8, 1.0), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD),
        ]
    )


def build_eval_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD),
        ]
    )


def load_index(root: str) -> dict:
    with open(os.path.join(root, "index.json")) as f:
        return json.load(f)


class TrainDataset(Dataset):
    def __init__(self, items: list[dict], image_root: str, transform, seed: int = 42):
        self.items = items
        self.image_root = image_root
        self.transform = transform
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        caps = item["captions"]
        choice = (self.seed * 1_000_003 + self.epoch * 9_176 + index * 13) % len(caps)
        image = Image.open(os.path.join(self.image_root, item["filename"])).convert("RGB")
        return self.transform(image), caps[choice]


class EvalImageDataset(Dataset):
    def __init__(self, items: list[dict], image_root: str, transform):
        self.items = items
        self.image_root = image_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        image = Image.open(os.path.join(self.image_root, self.items[index]["filename"])).convert("RGB")
        return self.transform(image), index


class EvalTextDataset(Dataset):
    """Flat captions; index j belongs to image j // len(captions)."""

    def __init__(self, items: list[dict]):
        self.texts: list[str] = []
        self.image_ids: list[int] = []
        for i, item in enumerate(items):
            for caption in item["captions"]:
                self.texts.append(caption)
                self.image_ids.append(i)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int):
        return self.texts[index]


def tokenize_captions(tokenizer, captions) -> torch.Tensor:
    return tokenizer(list(captions))
