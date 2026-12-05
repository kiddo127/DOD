import os

import torch

from clipdod.elastic.configs import SubnetConfig, full_config
from clipdod.elastic.model import active_params, build_elastic_model, full_width, set_config
from clipdod.model import load_openai_clip

WEIGHTS = "models/ViT-B-16.pt"


def main():
    if not os.path.exists(WEIGHTS):
        print("test_elastic_full_width_equiv SKIP (weights missing)")
        return
    torch.manual_seed(0)
    plain = load_openai_clip(WEIGHTS, device="cpu").eval()
    elastic = build_elastic_model(WEIGHTS, device="cpu").eval()
    assert set(plain.state_dict()) == set(elastic.state_dict())
    assert active_params(elastic, full_config())["total"] == sum(p.numel() for p in plain.parameters())

    img = torch.randn(1, 3, 224, 224)
    txt = torch.randint(0, 49408, (1, 77))
    with torch.no_grad():
        p = plain(img, txt)
        e = elastic(img, txt)
    for a, b in zip(p, e):
        assert (a - b).abs().max().item() < 1e-6

    # encode_* paths
    with torch.no_grad():
        pi = plain.encode_image(img, normalize=True)
        ei = elastic.encode_image(img, normalize=True)
        pt = plain.encode_text(txt, normalize=True)
        et = elastic.encode_text(txt, normalize=True)
    assert (pi - ei).abs().max().item() < 1e-6
    assert (pt - et).abs().max().item() < 1e-6

    # forced gather at full width
    for block in elastic.transformer.resblocks:
        block.attn.force_gather = True
    for block in elastic.visual.transformer.resblocks:
        block.attn.force_gather = True
    with torch.no_grad():
        eg = elastic(img, txt)
    assert (p[0] - eg[0]).abs().max().item() < 1e-6
    assert (p[1] - eg[1]).abs().max().item() < 1e-6

    for cfg in (
        SubnetConfig(0.5, 0.5, 0.5, "floor"),
        SubnetConfig(1.0, 0.5, 1.0, "floor"),
        SubnetConfig(0.5, 1.0, 1.0, "floor"),
        SubnetConfig(1.0, 1.0, 0.5, "ceil"),
        SubnetConfig(0.2, 0.2, 0.2, "ceil"),
    ):
        set_config(elastic, cfg)
        with torch.no_grad():
            out = elastic(img, txt)
        assert out[0].shape == (1, 512) and out[1].shape == (1, 512)
        assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
    full_width(elastic)
    print("test_elastic_full_width_equiv OK")


if __name__ == "__main__":
    main()
