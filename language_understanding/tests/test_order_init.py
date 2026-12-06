"""Smoke tests for dod/order_init.py (order-only, function-preserving).

Run: python tests/test_order_init.py
"""

import copy
import os
import tempfile

import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from dod.order_init import OrderInitConfig, RobertaOrderInit


def tiny_model():
    cfg = RobertaConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=128, vocab_size=100,
                        max_position_embeddings=32, num_labels=2)
    torch.manual_seed(0)
    return RobertaForSequenceClassification(cfg).eval()


def rand_batches(n=4, bs=3, seq=12, vocab=100):
    torch.manual_seed(1)
    out = []
    for _ in range(n):
        ids = torch.randint(1, vocab, (bs, seq))
        mask = torch.ones_like(ids)
        mask[:, -2:] = 0
        out.append({"input_ids": ids, "attention_mask": mask})
    return out


def make_init(model, **over):
    cfg = OrderInitConfig(device="cpu", calib_size=4, heldout_size=4, **over)
    init = RobertaOrderInit(model=copy.deepcopy(model), cfg=cfg)
    b = rand_batches()
    init.set_calibration(b)
    init.set_heldout(b)
    return init, b


def test_full_width_preserved():
    init, _ = make_init(tiny_model())
    init.reconstruct()
    d = init.drift()
    print("drift:", d)
    assert d["heldout_hidden_nmse"] < 1e-5, d
    assert d["heldout_hidden_cosine"] > 0.9999, d


def test_deterministic():
    base = tiny_model()
    a, _ = make_init(base)
    b, _ = make_init(base)
    a.reconstruct(); b.reconstruct()
    for (ka, va), (kb, vb) in zip(a.model.state_dict().items(), b.model.state_dict().items()):
        assert ka == kb and torch.equal(va, vb), ka


def test_save_roundtrip():
    init, _ = make_init(tiny_model())
    init.reconstruct()
    with tempfile.TemporaryDirectory() as d:
        init.save(d)
        assert os.path.exists(os.path.join(d, "pytorch_model.bin"))
        assert os.path.exists(os.path.join(d, "order_init_log.json"))
        fresh = tiny_model()
        fresh.load_state_dict(torch.load(os.path.join(d, "pytorch_model.bin")), strict=False)
        # full-width function must match the ordered model
        x = rand_batches(n=1)[0]
        with torch.no_grad():
            ha = init.model.roberta(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
            hb = fresh.roberta(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
        assert (ha - hb).abs().max().item() < 1e-5


if __name__ == "__main__":
    test_full_width_preserved()
    test_deterministic()
    test_save_roundtrip()
    print("ALL ORDER-INIT TESTS PASSED")
