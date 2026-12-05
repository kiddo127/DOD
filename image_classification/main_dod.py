"""Train a Vision Transformer with Dimension-Ordered Dropout (DOD) on ImageNet-1k.

DOD keeps the residual-stream width and the number of attention heads fixed and
applies a contiguous truncation inside every attention head and every MLP hidden
layer. For a head of full width ``d_h`` and a configured core ratio
``r = k / d_h``, each forward pass samples an integer width
``d_h' ~ Uniform{k, k+1, ..., d_h}`` and keeps only the first ``d_h'``
dimensions (an ordered prefix). The same retention ratio is applied to the MLP
hidden width. The attention scale stays at the full ``head_dim ** -0.5``.

Every forward only reads a prefix of the projection matrices, so autograd still
produces gradients for the full parameter tensors: one supernet is trained and
the nested prefix subnetworks are extracted at inference without fine-tuning.
"""

import argparse
import datetime
import json
import time
from pathlib import Path

from timm.data import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from timm.utils import NativeScaler, get_state_dict, ModelEma

import numpy as np
import torch
import torch.backends.cudnn as cudnn

import utils
from arg_parser import get_common_args_parser
from datasets import build_dataset
from engine import train_one_epoch, evaluate
from models_dod import create_model
from samplers import RASampler


def get_args_parser():
    parser = argparse.ArgumentParser('DOD training and evaluation', add_help=False,
                                     parents=[get_common_args_parser()])
    parser.add_argument('--kernel_ratio', type=float, default=0.25,
                        help='core ratio r = k / head_dim; minimum retained fraction '
                             'of each attention head and MLP width')
    parser.add_argument('--pretrained', action='store_true',
                        help='initialise from the DeiT ImageNet-1k checkpoint')
    return parser


def main(args):
    utils.init_distributed_mode(args)
    print(args)

    device = torch.device(args.device)
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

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

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True)
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val, batch_size=int(1.5 * args.batch_size),
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=False)

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix,
            cutmix_minmax=args.cutmix_minmax, prob=args.mixup_prob,
            switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    print(f"Creating model: {args.model}")
    model = create_model(args.model, pretrained=args.pretrained,
                         num_classes=args.nb_classes, kernel_ratio=args.kernel_ratio)

    model_ema = None
    if args.model_ema:
        model_ema = ModelEma(model, decay=args.model_ema_decay,
                             device='cpu' if args.model_ema_force_cpu else '', resume='')

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    if not args.unscale_lr:
        args.lr = args.lr * args.batch_size * utils.get_world_size() / 512.0
    if getattr(args, 'opt_fused', False):
        args.opt_args = {**(getattr(args, 'opt_args', None) or {}), 'fused': True}

    optimizer = create_optimizer(args, model_without_ddp)
    loss_scaler = NativeScaler()
    lr_scheduler, _ = create_scheduler(args, optimizer)

    if mixup_active:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    if args.bce_loss:
        criterion = torch.nn.BCEWithLogitsLoss()

    output_dir = Path(args.output_dir) if args.output_dir else None
    max_accuracy = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        model_without_ddp.load_state_dict(checkpoint['model'])
        max_accuracy = checkpoint.get('max_accuracy', 0.0)
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint \
                and 'epoch' in checkpoint:
            args.start_epoch = checkpoint['epoch'] + 1
            if args.model_ema and 'model_ema' in checkpoint:
                utils._load_checkpoint_for_ema(model_ema, checkpoint['model_ema'])
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
        lr_scheduler.step(args.start_epoch)

    if args.eval:
        test_stats = evaluate(data_loader_val, model, device)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: "
              f"{test_stats['acc1']:.1f}%")
        return

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch, loss_scaler,
            args.clip_grad, model_ema, mixup_fn,
            set_training_mode=args.train_mode, args=args)

        lr_scheduler.step(epoch)
        if output_dir:
            if (epoch + 1) % 10 == 0:
                checkpoint_paths = [output_dir / 'checkpoint_{}.pth'.format(epoch)]
            else:
                checkpoint_paths = [output_dir / 'checkpoint.pth']
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'model_ema': get_state_dict(model_ema),
                    'scaler': loss_scaler.state_dict(),
                    'args': args,
                    'max_accuracy': max_accuracy,
                }, checkpoint_path)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     'epoch': epoch, 'n_parameters': n_parameters}

        if (epoch + 1) % args.eval_period == 0:
            test_stats = evaluate(data_loader_val, model, device)
            print(f"Accuracy of the network on the {len(dataset_val)} test images: "
                  f"{test_stats['acc1']:.1f}%")
            if max_accuracy < test_stats["acc1"]:
                max_accuracy = test_stats["acc1"]
                if output_dir:
                    utils.save_on_master({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'epoch': epoch,
                        'model_ema': get_state_dict(model_ema),
                        'scaler': loss_scaler.state_dict(),
                        'args': args,
                        'max_accuracy': max_accuracy,
                    }, output_dir / 'best_checkpoint.pth')
            print(f'Max accuracy: {max_accuracy:.2f}%')
            log_stats.update({f'test_{k}': v for k, v in test_stats.items()})

        if output_dir and utils.is_main_process():
            with (output_dir / 'log.txt').open('a') as f:
                f.write(json.dumps(log_stats) + '\n')

    total_time = time.time() - start_time
    print('Training time {}'.format(datetime.timedelta(seconds=int(total_time))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('DOD training and evaluation script',
                                     parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
