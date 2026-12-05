import os
from types import SimpleNamespace

import torch

from clipdod.elastic.configs import ELASTIC_METHODS, eval_grid, full_config
from clipdod.elastic.model import active_params, build_elastic_model, full_width, set_config
from clipdod.elastic.train import compute_subnet_losses

WEIGHTS = "models/ViT-B-16.pt"


def make_args(method):
    return SimpleNamespace(
        method=method, seed=0, widths="0.25,0.5,0.75,1.0", w_min=0.25,
        num_sample=4, prog_epochs=10, elastic_depth=12,
        matformer_scales="0.125,0.25,0.5,1.0",
        fjord_p=("0.5" if method == "fjord" else "0.2,0.4,0.6,0.8,1.0"),
        fjord_continuous=False,
        grad_accum=1, bf16=False, kd_ratio=1.0, kd_lambda=0.5, kd_t=4.0,
    )


def main():
    if not os.path.exists(WEIGHTS):
        print("test_elastic_train_step SKIP (weights missing)")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = build_elastic_model(WEIGHTS, device=device)
    model.train()
    images = torch.randn(2, 3, 224, 224, device=device)
    tokens = torch.randint(0, 49408, (2, 77), device=device)

    class CountingAdamW(torch.optim.AdamW):
        n_steps = 0

        def step(self, *a, **kw):
            self.n_steps += 1
            return super().step(*a, **kw)

    for method in ELASTIC_METHODS:
        args = make_args(method)
        kd = SimpleNamespace(kd_ratio=args.kd_ratio, kd_lambda=args.kd_lambda, kd_t=args.kd_t)
        opt = CountingAdamW(model.parameters(), lr=1e-5)
        opt.n_steps = 0
        for it in range(2):
            opt.zero_grad(set_to_none=True)
            loss, n = compute_subnet_losses(model, images, tokens, method, 0, it, args, kd)
            assert loss == loss and abs(loss) < 1e3, (method, loss)
            assert n >= 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        assert opt.n_steps == 2, (method, opt.n_steps)
        full_width(model)
        assert model.elastic.vision.cfg == full_config()
        print(f"[ok] {method} loss={loss:.4f} subnets={n}")

    args = make_args("usnet")
    params = [active_params(model, c)["total"] for c in eval_grid("usnet", args)]
    assert all(a <= b for a, b in zip(params, params[1:])), params
    print("test_elastic_train_step OK")


if __name__ == "__main__":
    main()
