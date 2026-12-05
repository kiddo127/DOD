"""Train one elastic-width supernet with one of five baselines.

Supported methods: SNN, US-Net, OFA, MatFormer, Fjord. They all share the same
elastic DeiT supernet (``elastic/model.py``) and differ only in which subnets are
sampled per optimisation step (``elastic/subnets.py``) and how the losses are
combined (``elastic/train.py``).

Example:
    python main_elastic.py --elastic-method snn --model deit_tiny_patch16_224 \
        --data-path /path/to/imagenet --batch-size 256 --epochs 158 \
        --output_dir output/snn_tiny --eval-subnets
"""

import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from timm.data import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from timm.utils import ModelEma, NativeScaler, get_state_dict

import utils
from datasets import build_dataset
from engine import evaluate
from arg_parser import get_common_args_parser
from samplers import RASampler

from elastic.model import build_elastic_model
from elastic.subnets import eval_grid, full_config
from elastic.train import evaluate_subnets, train_one_epoch_elastic


ELASTIC_METHODS = ["snn", "usnet", "ofa", "matformer", "fjord"]


def get_elastic_args_parser():
    parser = get_common_args_parser()
    g = parser.add_argument_group("elastic supernet")
    g.add_argument("--elastic-method", default="snn", choices=ELASTIC_METHODS)
    g.add_argument("--widths", default="0.25,0.5,0.75,1.0",
                   help="discrete width multipliers for SNN / OFA")
    g.add_argument("--w-min", default=0.25, type=float,
                   help="min width for US-Net / OFA schedule")
    g.add_argument("--num-sample", default=4, type=int,
                   help="US-Net subnets per batch (includes max and min)")
    g.add_argument("--prog-epochs", default=20, type=int,
                   help="OFA progressive-shrinking epochs")
    g.add_argument("--matformer-scales", default="0.125,0.25,0.5,1.0",
                   help="nested FFN width fractions for MatFormer")
    g.add_argument("--fjord-p", default="0.2,0.4,0.6,0.8,1.0",
                   help="ordered-dropout p values for Fjord")
    g.add_argument("--fjord-substeps", default=2, type=int,
                   help="reuse each data batch for N Fjord updates with different p "
                        "(data loading is amortised; per-update FLOPs and the epoch "
                        "count are unchanged)")
    g.add_argument("--kd-ratio", default=1.0, type=float, help="OFA KD weight")
    g.add_argument("--kd-lambda", default=0.5, type=float, help="Fjord self-distillation weight")
    g.add_argument("--kd-t", default=4.0, type=float, help="KD temperature (OFA / Fjord)")
    g.add_argument("--eval-subnets", action="store_true",
                   help="sweep the subnet grid at the final epoch")
    g.add_argument("--eval-subnets-period", default=0, type=int,
                   help="also sweep subnets every N epochs (0 = final epoch only)")
    g.add_argument("--eval-max-batches", default=0, type=int,
                   help="debug: only evaluate the first N batches (0 = full val set)")
    g.add_argument("--no-resume-scheduler", action="store_false", dest="resume_scheduler",
                   help="when resuming, rebuild the LR schedule from --epochs")
    g.set_defaults(resume_scheduler=True)
    g.add_argument("--prefetch-factor", default=8, type=int,
                   help="DataLoader prefetch_factor per worker (0 disables prefetch)")
    g.add_argument("--max-iter", default=0, type=int,
                   help="debug: limit iterations per epoch (0 = full epoch)")
    return parser


def _build_loaders(args):
    dataset_train, args.nb_classes = build_dataset(is_train=True, args=args)
    dataset_val, _ = build_dataset(is_train=False, args=args)

    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        if args.repeated_aug:
            sampler_train = RASampler(dataset_train, num_replicas=num_tasks,
                                      rank=global_rank, shuffle=True)
        else:
            sampler_train = torch.utils.data.DistributedSampler(
                dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        if args.dist_eval:
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    prefetch = args.prefetch_factor if args.num_workers > 0 and args.prefetch_factor > 0 else None
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True,
        persistent_workers=args.num_workers > 0, prefetch_factor=prefetch)
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val, batch_size=int(1.5 * args.batch_size),
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=False,
        persistent_workers=args.num_workers > 0, prefetch_factor=prefetch)
    return data_loader_train, data_loader_val, len(dataset_val)


class _LimitedLoader:
    """View of a DataLoader capped at ``n`` batches (Fjord substeps)."""

    def __init__(self, loader, n):
        self._loader = loader
        self._n = min(int(n), len(loader))
        self.sampler = getattr(loader, "sampler", None)
        self.dataset = getattr(loader, "dataset", None)

    def __len__(self):
        return self._n

    def __iter__(self):
        import itertools
        return itertools.islice(iter(self._loader), self._n)


def _eval_loader(loader, args):
    n = getattr(args, "eval_max_batches", 0)
    if n and n > 0:
        import itertools
        return list(itertools.islice(loader, n))
    return loader


def main(args):
    utils.init_distributed_mode(args)
    print(args)
    print("elastic method:", args.elastic_method)

    device = torch.device(args.device)
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    data_loader_train, data_loader_val, n_val = _build_loaders(args)
    print(f"nb_classes={args.nb_classes}  val={n_val}")

    substeps = int(getattr(args, "fjord_substeps", 1)) if args.elastic_method == "fjord" else 1
    if substeps > 1:
        n_batches = len(data_loader_train) // substeps
        data_loader_train = _LimitedLoader(data_loader_train, n_batches)
        print(f"fjord substeps={substeps}: {n_batches} batches/epoch x {substeps} "
              f"updates = {n_batches * substeps} updates/epoch (epochs unchanged)")

    print(f"Creating elastic supernet: {args.model} ({args.elastic_method})")
    model = build_elastic_model(args.model, num_classes=args.nb_classes)
    model.to(device)
    args.elastic_depth = len(model.blocks)

    model_ema = None
    if args.model_ema:
        model_ema = ModelEma(model, decay=args.model_ema_decay,
                             device="cpu" if args.model_ema_force_cpu else "", resume="")

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("supernet parameters:", n_parameters)

    if not args.unscale_lr:
        args.lr = args.lr * args.batch_size * utils.get_world_size() / 512.0

    optimizer = create_optimizer(args, model_without_ddp)
    loss_scaler = NativeScaler()
    lr_scheduler, _ = create_scheduler(args, optimizer)

    mixup_active = args.mixup > 0 or args.cutmix > 0.0 or args.cutmix_minmax is not None
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix,
            cutmix_minmax=args.cutmix_minmax, prob=args.mixup_prob,
            switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)
        criterion = SoftTargetCrossEntropy()
    else:
        mixup_fn = None
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing) \
            if args.smoothing > 0 else torch.nn.CrossEntropyLoss()

    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    max_accuracy = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_without_ddp.load_state_dict(checkpoint["model"])
        max_accuracy = checkpoint.get("max_accuracy", 0.0)
        if not args.eval and "optimizer" in checkpoint and "lr_scheduler" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            if getattr(args, "resume_scheduler", True):
                lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            else:
                print("resume: rebuilt LR schedule for the new --epochs "
                      f"({args.epochs}), starting at epoch {checkpoint['epoch'] + 1}")
            args.start_epoch = checkpoint["epoch"] + 1
            if args.model_ema and "model_ema" in checkpoint:
                utils._load_checkpoint_for_ema(model_ema, checkpoint["model_ema"])
            if "scaler" in checkpoint:
                loss_scaler.load_state_dict(checkpoint["scaler"])
            lr_scheduler.step(args.start_epoch)

    val_loader = _eval_loader(data_loader_val, args)

    if args.eval:
        model_without_ddp.set_subnet(full_config())
        stats = evaluate(val_loader, model, device)
        print(f"* full-width acc@1 {stats['acc1']:.2f} acc@5 {stats['acc5']:.2f}")
        if args.eval_subnets:
            grid = eval_grid(args.elastic_method, args)
            json_path = str(output_dir / "eval_subnets.json") if output_dir else None
            evaluate_subnets(val_loader, model, device, grid, args, json_path)
        return

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        epoch_start = time.time()
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch_elastic(
            model, criterion, data_loader_train, optimizer, device, epoch, loss_scaler,
            args.clip_grad, model_ema, mixup_fn, args=args, max_iter=args.max_iter,
            raw_model=model_without_ddp)

        lr_scheduler.step(epoch)
        if output_dir:
            checkpoint = {
                "model": model_without_ddp.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
                "model_ema": get_state_dict(model_ema),
                "scaler": loss_scaler.state_dict(),
                "args": args,
                "max_accuracy": max_accuracy,
            }
            name = f"checkpoint_{epoch}.pth" if (epoch + 1) % 10 == 0 else "checkpoint.pth"
            utils.save_on_master(checkpoint, output_dir / name)

        log_stats = {f"train_{k}": v for k, v in train_stats.items()}
        log_stats["epoch"] = epoch
        log_stats["n_parameters"] = n_parameters
        log_stats["epoch_time_sec"] = round(time.time() - epoch_start, 1)

        is_last = (epoch + 1) == args.epochs
        if (epoch + 1) % args.eval_period == 0 or is_last:
            model_without_ddp.set_subnet(full_config())
            test_stats = evaluate(val_loader, model, device)
            print(f"* full-width acc@1 {test_stats['acc1']:.2f} acc@5 {test_stats['acc5']:.2f}")
            if max_accuracy < test_stats["acc1"]:
                max_accuracy = test_stats["acc1"]
                if output_dir:
                    utils.save_on_master({
                        "model": model_without_ddp.state_dict(), "epoch": epoch,
                        "max_accuracy": max_accuracy, "args": args,
                    }, output_dir / "best_checkpoint.pth")
            log_stats.update({f"test_{k}": v for k, v in test_stats.items()})

            do_sweep = args.eval_subnets and (
                is_last or (args.eval_subnets_period > 0
                            and (epoch + 1) % args.eval_subnets_period == 0))
            if do_sweep:
                grid = eval_grid(args.elastic_method, args)
                json_path = str(output_dir / "eval_subnets.json") if output_dir else None
                evaluate_subnets(val_loader, model, device, grid, args, json_path)

        if output_dir and utils.is_main_process():
            with open(output_dir / "log.txt", "a") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    print(f"Training time {datetime.timedelta(seconds=int(total_time))}")


if __name__ == "__main__":
    parser = get_elastic_args_parser()
    args = parser.parse_args()
    main(args)
