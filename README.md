# Dimension-Ordered Dropout: Shaping Knowledge Density for Scalable Vision Transformers

DOD trains a single model while, at every step, sampling a per-head truncation point uniformly over the dimension prefixes and keeping the first *d'* dimensions (a small set of core dimensions is always retained). This induces a long-tailed knowledge-density profile along parameter dimensions, from which a spectrum of compact subnetworks is extracted by retaining leading dimensions (Dimension-Ordered Pruning, DOP) — with **no fine-tuning**.

This repository applies DOD to four settings and compares it with five elastic-width training methods — SNN, US-Net, OFA, MatFormer and FjORD — each in its final configuration and FLOP-matched to full-width training.

| domain | task | backbone / benchmark |
| --- | --- | --- |
| [image_classification](image_classification/) | image classification | DeiT-B/S/T, ImageNet-1k |
| [image_text_retrieval](image_text_retrieval/) | bidirectional image–text retrieval | OpenCLIP ViT-B/16, Flickr30K / COCO-2014 |
| [language_understanding](language_understanding/) | text classification / regression | RoBERTa-base, GLUE |
| [segmentation](segmentation/) | semantic segmentation | Swin-T + UPerNet, ADE20K |


Unified default recipe (the three downstream settings): core ratio `r=1/8`,
no full-width anchor, and an order-only dimension sort applied before training
(on by default; function-preserving at full width, and not part of DOD itself —
disable with the corresponding `--no-*` flag / by clearing `load_from`).
