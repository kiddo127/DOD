#!/usr/bin/env python
"""Nested-prefix dimension ordering for pretrained OpenCLIP ViT-B/16.

Order-only stage (same idea as roberta-dod's nested_init order_only):
  * QK pair: per-head channels sorted by var(q) + var(k)
  * VO pair: per-head channels sorted by var(context = A V)
  * MLP:     hidden units sorted by post-GELU activation variance

Each is a paired permutation, so the full-width function is unchanged exactly.
The reordered state dict is saved and can be loaded before DOD training with
`train.py --init-state <path>`.
"""

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from clipdod.data import load_index
from clipdod.model import load_openai_clip
from open_clip import get_tokenizer
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD


class CalibImages(Dataset):
    def __init__(self, items, image_root, transform):
        self.items = items
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        img = Image.open(os.path.join(self.image_root, item["filename"])).convert("RGB")
        return self.transform(img)


def accum(sum_, sumsq, x):
    """x: [M, ...] flattened samples; accumulate first and second moments."""
    sum_.add_(x.sum(dim=0).double())
    sumsq.add_((x.double() ** 2).sum(dim=0))


def variance(sum_, sumsq, count):
    mean = sum_ / count
    return (sumsq / count - mean ** 2).clamp_min_(0.0).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=os.environ.get("CLIP_DOD_WEIGHTS", "checkpoints/ViT-B-16.pt"))
    p.add_argument("--data-root", default=os.environ.get("CLIP_DOD_DATA_ROOT", "data/flickr30k"))
    p.add_argument("--num-images", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default="outs/nested_init/flickr30k/sorted_state.pt")
    p.add_argument("--max-images", type=int, default=None,
                   help="alias for --num-images (kept for readability)")
    args = p.parse_args()
    if args.max_images is not None:
        args.num_images = args.max_images
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    index = load_index(args.data_root)
    items = index["train"]
    n = min(args.num_images, len(items))
    chosen = random.sample(items, n)
    image_root = os.path.join(args.data_root, "images")
    transform = transforms.Compose([
        transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD),
    ])
    image_ds = CalibImages(chosen, image_root, transform)
    image_loader = DataLoader(image_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)
    tokenizer = get_tokenizer("ViT-B-16")
    captions = [item["captions"][i % len(item["captions"])] for i, item in enumerate(chosen)]
    text_batches = [captions[s:s + args.batch_size] for s in range(0, len(captions), args.batch_size)]

    model = load_openai_clip(args.weights, device=args.device).eval()
    vis_blocks = model.visual.transformer.resblocks
    txt_blocks = model.transformer.resblocks
    towers = {"vision": vis_blocks, "text": txt_blocks}

    hooks = []
    caps = {}  # (tower, layer) -> {"xa": [...], "h": [...]}

    def make_xa_hook(tower, layer):
        def hook(module, inputs, output):
            caps[(tower, layer)]["xa"].append(output.detach())
        return hook

    def make_hook(tower, layer):
        def hook(module, inputs, output):
            caps[(tower, layer)]["h"].append(output.detach())
        return hook

    for tower, blocks in towers.items():
        for i, block in enumerate(blocks):
            caps[(tower, i)] = {"xa": [], "h": []}
            hooks.append(block.ln_1.register_forward_hook(make_xa_hook(tower, i)))
            hooks.append(block.mlp[1].register_forward_hook(make_hook(tower, i)))

    # Accumulators
    acc = {}
    for tower, blocks in towers.items():
        H = blocks[0].attn.num_heads
        hd = blocks[0].attn.head_dim
        Ffn = blocks[0].mlp[0].out_features
        for i in range(len(blocks)):
            acc[(tower, i)] = {
                "q_sum": torch.zeros(H, hd, dtype=torch.float64, device=args.device),
                "q_sq": torch.zeros(H, hd, dtype=torch.float64, device=args.device),
                "k_sum": torch.zeros(H, hd, dtype=torch.float64, device=args.device),
                "k_sq": torch.zeros(H, hd, dtype=torch.float64, device=args.device),
                "c_sum": torch.zeros(H, hd, dtype=torch.float64, device=args.device),
                "c_sq": torch.zeros(H, hd, dtype=torch.float64, device=args.device),
                "h_sum": torch.zeros(Ffn, dtype=torch.float64, device=args.device),
                "h_sq": torch.zeros(Ffn, dtype=torch.float64, device=args.device),
                "qk_count": 0.0, "c_count": 0.0, "h_count": 0.0,
            }

    def process(tower, mask=None):
        for i, block in enumerate(towers[tower]):
            xa = caps[(tower, i)]["xa"].pop()
            h = caps[(tower, i)]["h"].pop()
            # transformer blocks run seq-first: [S, B, C]
            S, B, C = xa.shape
            H = block.attn.num_heads
            hd = block.attn.head_dim
            W = block.attn.in_proj_weight
            b = block.attn.in_proj_bias
            qkv = F.linear(xa, W, b)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(S, B, H, hd).permute(1, 2, 0, 3)  # [B,H,S,hd]
            k = k.view(S, B, H, hd).permute(1, 2, 0, 3)
            v = v.view(S, B, H, hd).permute(1, 2, 0, 3)
            q_bs = q.permute(0, 2, 1, 3)  # [B,S,H,hd]
            k_bs = k.permute(0, 2, 1, 3)
            h_bs = h.permute(1, 0, 2)     # [B,S,F]
            if mask is None:
                qm = q_bs.reshape(-1, H, hd)
                km = k_bs.reshape(-1, H, hd)
                hm = h_bs.reshape(-1, h.shape[-1])
            else:
                qm = q_bs[mask]
                km = k_bs[mask]
                hm = h_bs[mask]
            a = acc[(tower, i)]
            accum(a["q_sum"], a["q_sq"], qm)
            accum(a["k_sum"], a["k_sq"], km)
            a["qk_count"] += qm.shape[0]
            scores = torch.matmul(
                q.reshape(B * H, S, hd), k.reshape(B * H, S, hd).transpose(1, 2)
            ) * (hd ** -0.5)
            if mask is not None:
                # causal mask is the same for all batches
                scores = scores + model.attn_mask.to(scores.dtype)
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v.reshape(B * H, S, hd)).reshape(B, H, S, hd)
            ctx_bs = ctx.permute(0, 2, 1, 3)  # [B,S,H,hd]
            cm = ctx_bs.reshape(-1, H, hd) if mask is None else ctx_bs[mask]
            accum(a["c_sum"], a["c_sq"], cm)
            a["c_count"] += cm.shape[0]
            accum(a["h_sum"], a["h_sq"], hm)
            a["h_count"] += hm.shape[0]

    with torch.no_grad():
        for batch in image_loader:
            batch = batch.to(args.device, non_blocking=True)
            model.encode_image(batch)
            process("vision", None)
        for batch in text_batches:
            tok = tokenizer(batch).to(args.device)
            model.encode_text(tok)
            mask = tok != 0
            process("text", mask)
    for handle in hooks:
        handle.remove()

    orders = {}
    for tower, blocks in towers.items():
        for i, block in enumerate(blocks):
            a = acc[(tower, i)]
            qv = variance(a["q_sum"], a["q_sq"], a["qk_count"])
            kv = variance(a["k_sum"], a["k_sq"], a["qk_count"])
            cv = variance(a["c_sum"], a["c_sq"], a["c_count"])
            hv = variance(a["h_sum"], a["h_sq"], a["h_count"])
            qk = torch.argsort(qv + kv, dim=-1, descending=True, stable=True)
            vo = torch.argsort(cv, dim=-1, descending=True, stable=True)
            mlp = torch.argsort(hv, dim=0, descending=True, stable=True)
            orders[(tower, i)] = {"qk": qk.cpu(), "vo": vo.cpu(), "mlp": mlp.cpu()}

    # Full-width reference before applying permutations (2 images / 2 captions).
    ref_imgs = next(iter(image_loader))[:2].to(args.device)
    ref_tok = tokenizer(captions[:2]).to(args.device)
    with torch.no_grad():
        ref_img = model.encode_image(ref_imgs, normalize=True)
        ref_txt = model.encode_text(ref_tok, normalize=True)

    # Apply paired permutations.
    for tower, blocks in towers.items():
        for i, block in enumerate(blocks):
            o = orders[(tower, i)]
            W = block.attn.in_proj_weight.data
            bw = block.attn.in_proj_bias.data
            C = block.attn.embed_dim
            H = block.attn.num_heads
            hd = block.attn.head_dim
            Wn = W.clone()
            bn = bw.clone()
            qk = o["qk"].to(W.device)
            vo = o["vo"].to(W.device)
            for h in range(H):
                idx = torch.arange(h * hd, (h + 1) * hd, device=W.device)
                p = qk[h]
                Wn[idx] = W[idx][p]
                bn[idx] = bw[idx][p]
                Wn[C + idx] = W[C + idx][p]
                bn[C + idx] = bw[C + idx][p]
                pv = vo[h]
                Wn[2 * C + idx] = W[2 * C + idx][pv]
                bn[2 * C + idx] = bw[2 * C + idx][pv]
                block.attn.out_proj.weight.data[:, idx] = block.attn.out_proj.weight.data[:, idx][:, pv].clone()
            W.copy_(Wn)
            bw.copy_(bn)
            fc, proj = block.mlp[0], block.mlp[2]
            pm = o["mlp"].to(fc.weight.device)
            fc.weight.data = fc.weight.data[pm].clone()
            fc.bias.data = fc.bias.data[pm].clone()
            proj.weight.data = proj.weight.data[:, pm].clone()

    with torch.no_grad():
        out_img = model.encode_image(ref_imgs, normalize=True)
        out_txt = model.encode_text(ref_tok, normalize=True)
    drift_img = (ref_img - out_img).abs().max().item()
    drift_txt = (ref_txt - out_txt).abs().max().item()
    print(f"[sort] full-width drift image={drift_img:.3e} text={drift_txt:.3e}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    meta = {
        "num_images": n,
        "num_texts": len(captions),
        "score": "qk: var(q)+var(k); vo: var(context); mlp: var(post-GELU)",
        "full_width_drift_image": drift_img,
        "full_width_drift_text": drift_txt,
    }
    torch.save({"model": model.state_dict(), "meta": meta,
                "orders": {f"{t}_{i}": {k: v for k, v in o.items()} for (t, i), o in orders.items()}},
               args.output)
    with open(os.path.join(os.path.dirname(os.path.abspath(args.output)), "sort_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[sort] saved {args.output}")


if __name__ == "__main__":
    main()
