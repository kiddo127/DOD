import torch
import torch.nn.functional as F

from clipdod.elastic.losses import (
    kd_kl,
    soft_ce,
    symmetric_kd,
    symmetric_soft_ce,
    task_loss,
)


def main():
    torch.manual_seed(0)
    teacher = torch.randn(8, 8)
    student = torch.randn(8, 8, requires_grad=True)

    assert abs(kd_kl(teacher, teacher).item()) < 1e-5

    p = F.softmax(teacher, dim=-1)
    got = soft_ce(student, p)
    ref = -(p * F.log_softmax(student, dim=-1)).sum(-1).mean()
    assert abs(got.item() - ref.item()) < 1e-6

    t_detached = teacher.detach().requires_grad_(True)
    loss = symmetric_kd(student, student, t_detached, t_detached, temperature=4.0)
    loss.backward()
    assert student.grad is not None and student.grad.abs().max().item() > 0
    assert t_detached.grad is None

    si = torch.randn(8, 8)
    st = si.t()
    got = symmetric_soft_ce(si, st, F.softmax(teacher, -1), F.softmax(teacher, -1))
    ref = 0.5 * (soft_ce(si, F.softmax(teacher, -1)) + soft_ce(st, F.softmax(teacher, -1)))
    assert abs(got.item() - ref.item()) < 1e-6

    ti, tt = torch.randn(4, 4), torch.randn(4, 4)
    labels = torch.arange(4)
    ref_task = (F.cross_entropy(ti, labels) + F.cross_entropy(tt, labels)) / 2
    assert abs(task_loss(ti, tt).item() - ref_task.item()) < 1e-6
    print("test_elastic_losses OK")


if __name__ == "__main__":
    main()
