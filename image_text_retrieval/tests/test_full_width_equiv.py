import os

import torch

from clipdod.model import load_openai_clip, patch_model

WEIGHTS = "models/ViT-B-16.pt"


def main():
    if not os.path.exists(WEIGHTS):
        print("test_full_width_equiv SKIP (weights missing)")
        return
    torch.manual_seed(0)
    plain = load_openai_clip(WEIGHTS, device="cpu").eval()
    img = torch.randn(1, 3, 224, 224)
    txt = torch.randint(0, 49408, (1, 77))
    keys_plain = set(plain.state_dict())
    patched = patch_model(plain, kernel_ratio=0.25)
    assert keys_plain == set(patched.state_dict())
    patched.eval()
    with torch.no_grad():
        i0, t0, s0 = plain(img, txt)
        i1, t1, s1 = patched(img, txt)
    assert (i0 - i1).abs().max().item() < 1e-6
    assert (t0 - t1).abs().max().item() < 1e-6
    assert (s0 - s1).abs().max().item() < 1e-9

    # forced gather path at full width
    for block in patched.transformer.resblocks:
        block.attn.force_gather = True
    for block in patched.visual.transformer.resblocks:
        block.attn.force_gather = True
    with torch.no_grad():
        i2, t2, _ = patched(img, txt)
    assert (i0 - i2).abs().max().item() < 1e-6
    assert (t0 - t2).abs().max().item() < 1e-6

    # after a training-style sliced forward, encode_* must return to full width
    for block in patched.transformer.resblocks:
        block.attn.force_gather = False
    for block in patched.visual.transformer.resblocks:
        block.attn.force_gather = False
    patched.train()
    with torch.no_grad():
        patched(img, txt)  # samples a random width
    patched.eval()
    from clipdod.retrieval import _prepare_width

    _prepare_width(patched)
    with torch.no_grad():
        image_features = patched.encode_image(img, normalize=True)
    assert (image_features - i0).abs().max().item() < 1e-6
    print("test_full_width_equiv OK")


if __name__ == "__main__":
    main()
