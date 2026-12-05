# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
"""ImageNet dataset and the stock DeiT transforms.

This is the faithful DeiT data pipeline: original-resolution JPEGs decoded on
the CPU, then timm's ImageNet train transform (RandomResizedCrop -> flip ->
RandAugment -> ToTensor -> Normalize -> RandomErasing) or the standard
resize/center-crop evaluation transform.
"""

import os

from torchvision import datasets, transforms
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import create_transform


def build_dataset(is_train, args):
    if args.data_set != "IMNET":
        raise ValueError(f"only IMNET is supported, got {args.data_set}")
    transform = build_transform(is_train, args)
    root = os.path.join(args.data_path, "train" if is_train else "val")
    dataset = datasets.ImageFolder(root, transform=transform)
    return dataset, 1000


def build_transform(is_train, args):
    if is_train:
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
        )
        if args.input_size <= 32:
            transform.transforms[0] = transforms.RandomCrop(args.input_size, padding=4)
        return transform

    t = []
    if args.input_size > 32:
        size = int(args.input_size / args.eval_crop_ratio)
        t.append(transforms.Resize(size, interpolation=3))
        t.append(transforms.CenterCrop(args.input_size))
    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)
