from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

"""
Training entry for GCN6 + lightweight dynamic graph model.

This script follows a typical "HRNet-style" training pipeline:
    - Parse config (YAML + CLI overrides)
    - Build model, dataset, optimizer, scheduler
    - Train/validate loops with checkpointing and W&B logging

Notes:
    - This file intentionally keeps training logic self-contained for reproducibility.
    - Comments are written in a paper/open-source style: explain intent, inputs/outputs,
      and key design choices, without modifying the actual implementation.
"""

import argparse
import os
import pprint
import shutil
import wandb
import random
import numpy as np
import time

import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms

import _init_paths
from config import cfg
from config import update_config
from core.loss import JointsMSELoss, HeatmapLoss, GFL
from core.function_cutmix_part import train_cutmix, validate
from utils.utils import get_optimizer, save_checkpoint, create_logger, get_model_summary

import dataset
import models


def parse_args():
    """
    Parse command line arguments.

    Returns:
        argparse.Namespace with fields:
            - cfg: path to experiment YAML
            - opts: config overrides
            - modelDir/logDir/dataDir/prevModelDir: optional output roots
    """
    parser = argparse.ArgumentParser(description='Train GCN6 Lightweight Dynamic Graph Model')
    parser.add_argument('--cfg',
                        help='experiment configure file name',
                        required=True,
                        type=str)
    parser.add_argument('opts',
                        help="Modify config options using the command-line",
                        default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument('--modelDir',
                        help='model directory',
                        type=str,
                        default='')
    parser.add_argument('--logDir',
                        help='log directory',
                        type=str,
                        default='')
    parser.add_argument('--dataDir',
                        help='data directory',
                        type=str,
                        default='')
    parser.add_argument('--prevModelDir',
                        help='prev Model directory',
                        type=str,
                        default='')
    args = parser.parse_args()
    return args


def seed_everything(seed):
    """Set random seeds for reproducibility."""
    import os, random, numpy as np, torch
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _parse_device_ids(gpus_cfg):
    """
    Parse GPU ids from config.

    Args:
        gpus_cfg: None / int / list[int] / str (comma/semicolon separated)
    Returns:
        List[int] device ids.
    """
    if gpus_cfg is None:
        return list(range(torch.cuda.device_count()))
    if isinstance(gpus_cfg, (list, tuple)):
        return [int(x) for x in gpus_cfg]
    if isinstance(gpus_cfg, str):
        s = gpus_cfg.strip()
        if not s:
            return list(range(torch.cuda.device_count()))
        parts = [p for p in s.replace(';', ',').split(',') if p != '']
        return [int(p) for p in parts]
    if isinstance(gpus_cfg, int):
        return [gpus_cfg]
    return list(range(torch.cuda.device_count()))


def log_model_info(model, logger):
    """
    Log model-side graph configuration for traceability.

    This function is intentionally conservative: it only inspects attributes if they
    exist (supports multiple model variants).
    """
    if not hasattr(model.module, 'channelformer'):
        return
    
    channelformer = model.module.channelformer
    
    # Model variants:
    # - Newer variants may expose `gcn_refiner` directly.
    # - Older variants may nest it under `hierarchical_transformer`.
    if hasattr(channelformer, 'gcn_refiner'):
        gcn_refiner = channelformer.gcn_refiner
    elif hasattr(channelformer, 'hierarchical_transformer'):
        gcn_refiner = channelformer.hierarchical_transformer.gcn_refiner
    else:
        return
        
    # Summarize static vs dynamic graph blocks and their key hyper-parameters.
    static_layers = 0
    dynamic_layers = 0
    for i, layer in enumerate(gcn_refiner):
        if hasattr(layer, 'static_edge_index'):
            if layer.static_edge_index is not None:
                static_layers += 1
            else:
                dynamic_layers += 1
        if hasattr(layer, 'dynamic_k'):
            logger.info(f"Layer {i}: Dynamic-K={layer.dynamic_k}, Dynamic-Ratio={layer.dynamic_ratio}")
    
    logger.info(f"[Model Info] Static GCN Layers: {static_layers}, Dynamic GCN Layers: {dynamic_layers}")
    
    # Static edge count (if applicable).
    if len(gcn_refiner) > 0 and hasattr(gcn_refiner[0], 'static_edge_index') and gcn_refiner[0].static_edge_index is not None:
        num_static_edges = gcn_refiner[0].static_edge_index.shape[1]
        logger.info(f"[Model Info] Static edges: {num_static_edges}")


def monitor_dynamic_graph_stats(model, epoch, logger):
    """
    Log per-epoch dynamic graph settings (k, ratio) when available.

    This is a lightweight sanity check to ensure any curriculum/schedule is applied.
    """
    try:
        if not hasattr(model.module, 'channelformer'):
            return
        
        channelformer = model.module.channelformer
        
        # Support both direct and nested access patterns.
        if hasattr(channelformer, 'gcn_refiner'):
            gcn_refiner = channelformer.gcn_refiner
        elif hasattr(channelformer, 'hierarchical_transformer'):
            gcn_refiner = channelformer.hierarchical_transformer.gcn_refiner
        else:
            return
            
        dynamic_info = []
        for i, layer in enumerate(gcn_refiner):
            if hasattr(layer, 'dynamic_k') and hasattr(layer, 'dynamic_ratio'):
                dynamic_info.append(f"L{i}(k={layer.dynamic_k},r={layer.dynamic_ratio:.2f})")
        
        if dynamic_info:
            logger.info(f"[Epoch {epoch}] Dynamic Graph Config: {', '.join(dynamic_info)}")
    except Exception as e:
        logger.warning(f"Failed to monitor dynamic graph stats: {e}")


def main():
    args = parse_args()
    update_config(cfg, args)
    seed_everything(cfg.SEED)

    logger, final_output_dir, tb_log_dir = create_logger(cfg, args.cfg, 'train')
    logger.info(pprint.pformat(args))
    logger.info(cfg)

    # Experiment tracking (Weights & Biases).
    config_dict = dict(yaml=args.cfg)
    exp_name = args.cfg.split('/')[-1].split('.')[0]
    project_name = "KITPose-GCN6-LightDynamic"
    wandb.init(
        project=project_name,
        name=exp_name,
        config=config_dict,
        entity="moran809-jiangnan-university",
    )
    wandb_log = dict()

    # CUDNN/Determinism settings (see cfg.CUDNN.*).
    cudnn.benchmark = cfg.CUDNN.BENCHMARK
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED

    # Build model.
    logger.info(f"Creating model: {cfg.MODEL.NAME}")
    model = eval('models.' + cfg.MODEL.NAME + '.get_pose_net')(cfg, is_train=True)

    # Snapshot the model definition for exact reproducibility of experiments.
    this_dir = os.path.dirname(__file__)
    shutil.copy2(
        os.path.join(this_dir, '../lib/models', cfg.MODEL.NAME + '.py'),
        final_output_dir)

    # Model summary (parameter count / FLOPs-like summary when supported).
    dump_input = torch.rand((1, 3, cfg.MODEL.IMAGE_SIZE[1], cfg.MODEL.IMAGE_SIZE[0]))
    logger.info(get_model_summary(model, dump_input))

    # GPU setup.
    device_ids = _parse_device_ids(cfg.GPUS)
    logger.info(f"Using GPUs: {device_ids}")
    model = torch.nn.DataParallel(model, device_ids=device_ids).cuda()

    # Log graph-related configuration for traceability.
    log_model_info(model, logger)

    # Loss function for keypoint heatmap regression.
    criterion_kpt = HeatmapLoss(use_target_weight=cfg.LOSS.USE_TARGET_WEIGHT).cuda()

    # Data pipeline.
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_dataset = eval('dataset.' + cfg.DATASET.DATASET)(
        cfg, cfg.DATASET.ROOT, cfg.DATASET.TRAIN_SET, True,
        transforms.Compose([transforms.ToTensor(), normalize])
    )
    valid_dataset = eval('dataset.' + cfg.DATASET.DATASET)(
        cfg, cfg.DATASET.ROOT, cfg.DATASET.TEST_SET, False,
        transforms.Compose([transforms.ToTensor(), normalize])
    )

    def _worker_init_fn(worker_id: int):
        """Deterministic dataloader worker seeding (best-effort)."""
        base_seed = torch.initial_seed() % 2**32
        random.seed(base_seed)
        np.random.seed(base_seed)
        torch.manual_seed(base_seed)

    g_train = torch.Generator()
    g_train.manual_seed(cfg.SEED)
    g_valid = torch.Generator()
    g_valid.manual_seed(cfg.SEED + 12345)

    world_gpus = max(1, len(device_ids))
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.TRAIN.BATCH_SIZE_PER_GPU * world_gpus,
        shuffle=cfg.TRAIN.SHUFFLE,
        num_workers=cfg.WORKERS,
        pin_memory=cfg.PIN_MEMORY,
        worker_init_fn=_worker_init_fn,
        generator=g_train
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=cfg.TEST.BATCH_SIZE_PER_GPU * world_gpus,
        shuffle=False,
        num_workers=cfg.WORKERS,
        pin_memory=cfg.PIN_MEMORY,
        worker_init_fn=_worker_init_fn,
        generator=g_valid
    )

    best_perf = 0.0
    best_model = False
    last_epoch = -1

    optimizer = get_optimizer(cfg, model)
    begin_epoch = cfg.TRAIN.BEGIN_EPOCH
    checkpoint_file = os.path.join(final_output_dir, 'checkpoint.pth')

    # Auto-resume training from the latest checkpoint in output directory.
    if cfg.AUTO_RESUME and os.path.exists(checkpoint_file):
        logger.info(f"=> loading checkpoint '{checkpoint_file}'")
        checkpoint = torch.load(checkpoint_file)
        begin_epoch = checkpoint['epoch']
        best_perf = checkpoint['perf']
        last_epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        logger.info(f"=> loaded checkpoint '{checkpoint_file}' (epoch {checkpoint['epoch']})")

    # Learning-rate scheduler.
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, cfg.TRAIN.LR_STEP, cfg.TRAIN.LR_FACTOR, last_epoch=last_epoch
    ) if cfg.TRAIN.LR_SCHEDULER == 'MultiStepLR' else torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg.TRAIN.END_EPOCH, eta_min=cfg.TRAIN.LR_END, last_epoch=last_epoch
    )

    # Training loop.
    logger.info("Starting training...")
    start_time = time.time()
    
    for epoch in range(begin_epoch, cfg.TRAIN.END_EPOCH):
        epoch_start_time = time.time()
        
        # Graph curriculum/schedule: gradually increase dynamic connectivity and mixing,
        # optionally freezing static edge weights in early epochs to stabilize optimization.
        warm = 20
        t = min(1.0, max(0.0, (epoch + 1) / float(warm)))  # normalized progress in [0, 1]
        dyn_k_start, dyn_k_end = 1, 3
        dyn_k = int(round(dyn_k_start + t * (dyn_k_end - dyn_k_start)))
        dyn_ratio = 0.05 + t * (0.25 - 0.05)
        freeze_static = (epoch < warm)
        
        try:
            model.module.set_graph_schedule(dynamic_k=dyn_k,
                                            dynamic_ratio=dyn_ratio,
                                            freeze_static=freeze_static)
            logger.info(f"[GraphSchedule] freeze={freeze_static}, k={dyn_k}, ratio={dyn_ratio:.2f}")
        except Exception as e:
            logger.warning(f"set_graph_schedule failed: {e}")
        
        # Log applied dynamic graph settings for this epoch.
        monitor_dynamic_graph_stats(model, epoch, logger)
        
        # Log learning rate(s).
        current_lrs = [param_group['lr'] for param_group in optimizer.param_groups]
        lr_msg = ", ".join([f"group{i}:{lr:.8f}" for i, lr in enumerate(current_lrs)])
        logger.info(f"Epoch [{epoch}/{cfg.TRAIN.END_EPOCH-1}] LR: [{lr_msg}]")

        # Train one epoch.
        wandb_train_log = train_cutmix(
            cfg, train_loader, model, criterion_kpt, optimizer, epoch, final_output_dir
        )

        # Validate.
        perf_indicator, wandb_val_log = validate(
            cfg, valid_loader, valid_dataset, model, criterion_kpt,
            final_output_dir, tb_log_dir, log_type=cfg.LOG_TYPE
        )

        # Step LR scheduler.
        lr_scheduler.step()

        # Timing.
        epoch_time = time.time() - epoch_start_time
        total_time = time.time() - start_time
        logger.info(f"Epoch [{epoch}] Time: {epoch_time:.2f}s, Total: {total_time/3600:.2f}h")

        # Aggregate logging payload.
        wandb_log.update(wandb_train_log)
        wandb_log.update(wandb_val_log)
        wandb_log['lr'] = optimizer.param_groups[0]['lr']
        wandb_log['epoch'] = epoch
        wandb_log['best_map'] = best_perf
        wandb_log['epoch_time'] = epoch_time
        wandb_log['total_time_hours'] = total_time / 3600
        
        # Optional graph diagnostics (if exposed by the model).
        if hasattr(model.module, 'channelformer'):
            channelformer = model.module.channelformer
            if hasattr(channelformer, 'gcn_refiner'):
                gcn_refiner = channelformer.gcn_refiner
            else:
                gcn_refiner = None
            
            if gcn_refiner is not None and len(gcn_refiner) > 0:
                # Record per-layer dynamic hyper-parameters.
                for i, layer in enumerate(gcn_refiner):
                    if hasattr(layer, 'dynamic_k'):
                        wandb_log[f'dynamic_k_layer_{i}'] = layer.dynamic_k
                        wandb_log[f'dynamic_ratio_layer_{i}'] = layer.dynamic_ratio
            
            # Track learnable gates (useful for debugging training stability).
            if hasattr(channelformer, 'gcn_output_gate'):
                wandb_log['gcn_output_gate'] = channelformer.gcn_output_gate.item()
            if hasattr(channelformer, 'context_module') and hasattr(channelformer.context_module, 'ca_gate'):
                wandb_log['ca_gate'] = channelformer.context_module.ca_gate.item()
        
        wandb.log(data=wandb_log, step=epoch)

        # Periodic checkpoints (in addition to "best model" snapshots).
        if (epoch + 1) % 20 == 0:
            periodic_checkpoint_state = {
                'epoch': epoch + 1,
                'model': cfg.MODEL.NAME,
                'state_dict': model.state_dict(),
                'best_state_dict': model.module.state_dict(),
                'perf': perf_indicator,
                'optimizer': optimizer.state_dict(),
            }
            periodic_checkpoint_file = os.path.join(final_output_dir, f'checkpoint_epoch_{epoch+1}.pth')
            logger.info(f"=> saving periodic checkpoint to '{periodic_checkpoint_file}'")
            torch.save(periodic_checkpoint_state, periodic_checkpoint_file)

        # Track best validation metric (higher is better).
        if perf_indicator >= best_perf:
            best_perf = perf_indicator
            best_model = True
            logger.info(f"*** New best performance: {best_perf:.4f} at epoch {epoch} ***")
        else:
            best_model = False

        # Save checkpoint (and best model when applicable).
        logger.info(f'=> saving checkpoint to {final_output_dir}')
        save_checkpoint({
            'epoch': epoch + 1,
            'model': cfg.MODEL.NAME,
            'state_dict': model.state_dict(),
            'best_state_dict': model.module.state_dict(),
            'perf': perf_indicator,
            'optimizer': optimizer.state_dict(),
        }, best_model, final_output_dir)

    # Training completed.
    total_training_time = time.time() - start_time
    logger.info(f"Training completed! Total time: {total_training_time/3600:.2f} hours")
    logger.info(f"Best performance: {best_perf:.4f}")

    # Save final model weights.
    final_model_state_file = os.path.join(final_output_dir, 'final_state.pth')
    logger.info(f'=> saving final model state to {final_model_state_file}')
    torch.save(model.module.state_dict(), final_model_state_file)

    # Final summary metrics to W&B.
    wandb.log({
        'final_best_performance': best_perf,
        'total_training_hours': total_training_time / 3600,
        'total_epochs': cfg.TRAIN.END_EPOCH - begin_epoch,
    })


if __name__ == '__main__':
    main() 