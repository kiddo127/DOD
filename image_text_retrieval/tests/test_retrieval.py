import torch

from clipdod.retrieval import retrieval_metrics


def main():
    # 2 images, 2 captions each. Perfect diagonal matching.
    img = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    txt = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    m = retrieval_metrics(img, txt, caps=2, ks=(1, 2))
    assert m["i2t_r1"] == 100.0 and m["t2i_r1"] == 100.0, m

    # image 0's two positives are outranked by both negatives -> R@1 = 50%
    img = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    txt = torch.tensor([[0.5, 0.0], [0.4, 0.0], [0.9, 0.85], [0.8, 0.75]])
    m = retrieval_metrics(img, txt, caps=2, ks=(1, 2))
    assert abs(m["i2t_r1"] - 50.0) < 1e-6, m
    assert m["i2t_r2"] == 50.0, m
    print("test_retrieval OK")


if __name__ == "__main__":
    main()
