import torch

from clipdod.width import DODWidth, TowerWidth


def main():
    width = DODWidth(head_dim=64, kernel_ratio=0.25, seed=0)
    assert width.core_width() == 16 and width.leaf_len() == 48
    samples = [width.sample() for _ in range(20000)]
    assert min(samples) >= 16 and max(samples) <= 64
    assert len(set(samples)) > 30

    width.set_fixed_width(32)
    assert width.prepare_forward(training=True) == 32
    assert width.prepare_forward(training=False) == 32
    width.set_fixed_width(None)
    assert width.prepare_forward(training=False) == 64
    width.force_full = True
    assert width.prepare_forward(training=True) == 64

    width.set_fixed_width(64)
    vis = TowerWidth(width, 12)
    txt = TowerWidth(width, 8)
    assert vis.ffn_point == 3072 and txt.ffn_point == 2048
    width.set_fixed_width(32)
    assert vis.ffn_point == 32 * 12 * 4 and txt.ffn_point == 32 * 8 * 4

    small = DODWidth(head_dim=4, kernel_ratio=0.5, fixed_width=2)
    tw = TowerWidth(small, 2)
    idx = tw.attn_index(torch.device("cpu")).tolist()
    assert idx == [0, 1, 4, 5], idx
    print("test_width OK")


if __name__ == "__main__":
    main()
