# DOD: Dimension-Ordered Dropout for Scalable Models

Official code for **Dimension-Ordered Dropout: Shaping Knowledge Density for
Scalable Vision Transformers** (Longhua Li, Jiaxuan Cao, Lei Qi, Xin Geng, Qi Tian).

DOD trains a single model while, at every step, sampling a per-head truncation
point uniformly over the dimension prefixes and keeping the first *d'*
dimensions (a small set of core dimensions is always retained). This induces a
long-tailed knowledge-density profile along parameter dimensions, from which a
spectrum of compact subnetworks is extracted by retaining leading dimensions
(Dimension-Ordered Pruning, DOP) — with **no fine-tuning**. Attention keeps the
full head-dimension scale at every width.

This repository applies DOD to four downstream settings and compares it with
five elastic-width training methods — SNN, US-Net, OFA, MatFormer and FjORD —
each in its final configuration and FLOP-matched to full-width training.

| domain | task | backbone / benchmark |
| --- | --- | --- |
| [image_classification](image_classification/) | image classification | DeiT-B/S/T, ImageNet-1k |
| [image_text_retrieval](image_text_retrieval/) | bidirectional image–text retrieval | OpenCLIP ViT-B/16, Flickr30K / COCO-2014 |
| [language_understanding](language_understanding/) | text classification / regression | RoBERTa-base, GLUE |
| [segmentation](segmentation/) | semantic segmentation | Swin-T + UPerNet, ADE20K |

Each folder has its own `README.md` with setup, training / evaluation commands
and implementation details, plus a `requirements.txt`.

Optional implementation detail (not part of DOD): the pretrained dimensions can
be re-ordered once by activation statistics before training; this is
function-preserving at full width and is disabled by default.
