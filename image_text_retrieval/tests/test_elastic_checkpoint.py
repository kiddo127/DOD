import os
import tempfile

import torch

from clipdod.elastic.configs import SubnetConfig
from clipdod.elastic.model import build_elastic_model, set_config
from clipdod.model import load_openai_clip

WEIGHTS = "models/ViT-B-16.pt"


def main():
    if not os.path.exists(WEIGHTS):
        print("test_elastic_checkpoint SKIP (weights missing)")
        return
    torch.manual_seed(0)
    cfg = SubnetConfig(0.5, 0.5, 0.5, "floor")
    model = build_elastic_model(WEIGHTS, device="cpu").eval()
    set_config(model, cfg)
    img = torch.randn(1, 3, 224, 224)
    txt = torch.randint(0, 49408, (1, 77))
    with torch.no_grad():
        ref = model(img, txt)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "elastic.pt")
        torch.save(model.state_dict(), path)
        state = torch.load(path, map_location="cpu")

        plain = load_openai_clip(WEIGHTS, device="cpu")
        plain.load_state_dict(state, strict=True)

        fresh = build_elastic_model(WEIGHTS, device="cpu").eval()
        fresh.load_state_dict(state, strict=True)
        set_config(fresh, cfg)
        with torch.no_grad():
            out = fresh(img, txt)
    assert (ref[0] - out[0]).abs().max().item() < 1e-6
    assert (ref[1] - out[1]).abs().max().item() < 1e-6
    print("test_elastic_checkpoint OK")


if __name__ == "__main__":
    main()
