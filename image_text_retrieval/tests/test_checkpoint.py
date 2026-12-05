import os
import tempfile

import torch

from clipdod.model import build_model, load_model_state, save_checkpoint

WEIGHTS = "models/ViT-B-16.pt"


def main():
    if not os.path.exists(WEIGHTS):
        print("test_checkpoint SKIP (weights missing)")
        return
    torch.manual_seed(0)
    model = build_model("dod", WEIGHTS, device="cpu", kernel_ratio=0.25)
    model.eval()
    img = torch.randn(1, 3, 224, 224)
    txt = torch.randint(0, 49408, (1, 77))
    with torch.no_grad():
        before = model(img, txt)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        save_checkpoint(model, path, epoch=0)
        plain = build_model("baseline", WEIGHTS, device="cpu")
        ckpt = torch.load(path, map_location="cpu")
        load_model_state(plain, ckpt["model"])
        patched = build_model("dod", WEIGHTS, device="cpu", kernel_ratio=0.25)
        load_model_state(patched, ckpt["model"])
        patched.eval()
        with torch.no_grad():
            after = patched(img, txt)
    assert (before[0] - after[0]).abs().max().item() < 1e-6
    assert (before[1] - after[1]).abs().max().item() < 1e-6
    print("test_checkpoint OK")


if __name__ == "__main__":
    main()
