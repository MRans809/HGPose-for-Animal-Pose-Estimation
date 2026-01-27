"""
Test script for HKITPose-part with CutMix and adaptive graph schedule (adaW).

This script is intended to be a clean, minimal reproduction used together with
the paper. It:
    - loads a trained HKITPose-part model,
    - restores the final graph-schedule hyper-parameters used at the end
      of training (dynamic_k, dynamic_ratio, freeze_static),
    - and runs evaluation using the CutMix-aware validation pipeline.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os
import pprint

import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms

import _init_paths  # noqa: F401
from config import cfg, update_config
from core.loss import JointsMSELoss
from core.function_cutmix_part import validate
from utils.utils import create_logger

import dataset
import models.hkitpose_part


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Test keypoints network (HKITPose-part + adaW)'
    )
    parser.add_argument(
        '--cfg',
        help='experiment config file',
        required=True,
        type=str,
    )
    parser.add_argument(
        'opts',
        help='Modify config options from the command-line',
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument('--modelDir', help='model directory', type=str, default='')
    parser.add_argument('--logDir', help='log directory', type=str, default='')
    parser.add_argument('--dataDir', help='data directory', type=str, default='')
    parser.add_argument('--prevModelDir', help='prev Model directory', type=str, default='')
    args = parser.parse_args()
    return args


def restore_graph_schedule(model, logger):
    """
    Restore graph schedule hyper-parameters to match the best training state.
    """
    final_dynamic_k = 3
    final_dynamic_ratio = 0.25
    freeze_static = False

    logger.info(
        "=> Restoring Graph Schedule params: "
        f"dynamic_k={final_dynamic_k}, dynamic_ratio={final_dynamic_ratio}, "
        f"freeze_static={freeze_static}"
    )

    try:
        # Preferred: top-level helper on the model.
        if hasattr(model.module, 'set_graph_schedule'):
            model.module.set_graph_schedule(
                dynamic_k=final_dynamic_k,
                dynamic_ratio=final_dynamic_ratio,
                freeze_static=freeze_static,
            )
            logger.info("   >>> Success via model.set_graph_schedule")

        # Fallback: call the head directly if exposed.
        elif hasattr(model.module, 'channelformer') and hasattr(
            model.module.channelformer, 'set_graph_schedule'
        ):
            model.module.channelformer.set_graph_schedule(
                final_dynamic_k, final_dynamic_ratio, freeze_static
            )
            logger.info("   >>> Success via channelformer.set_graph_schedule")

        else:
            logger.warning(
                "   >>> Method 'set_graph_schedule' not found. "
                "Testing with default graph parameters."
            )
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(f"   >>> Error while setting graph schedule: {e}")


def main():
    """Entry point: build model, restore schedule, and run evaluation."""
    args = parse_args()
    update_config(cfg, args)

    logger, final_output_dir, tb_log_dir = create_logger(
        cfg, args.cfg, phase='valid'
    )

    logger.info(pprint.pformat(args))
    logger.info(cfg)

    # CUDNN settings.
    cudnn.benchmark = cfg.CUDNN.BENCHMARK
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED

    # Build model.
    model = eval('models.' + cfg.MODEL.NAME + '.get_pose_net')(
        cfg, is_train=False
    )

    # Load pretrained weights.
    if cfg.TEST.MODEL_FILE:
        logger.info('=> loading model from {}'.format(cfg.TEST.MODEL_FILE))
        model.load_state_dict(torch.load(cfg.TEST.MODEL_FILE), strict=False)
    else:
        model_state_file = os.path.join(final_output_dir, 'model_best.pth')
        logger.info('=> loading model from {}'.format(model_state_file))
        model.load_state_dict(torch.load(model_state_file))

    model = torch.nn.DataParallel(model, device_ids=cfg.GPUS).cuda()

    # Restore final graph schedule hyper-parameters.
    restore_graph_schedule(model, logger)

    # Loss for keypoint heatmaps.
    criterion = JointsMSELoss(
        use_target_weight=cfg.LOSS.USE_TARGET_WEIGHT
    ).cuda()

    # Validation data loader.
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    valid_dataset = eval('dataset.' + cfg.DATASET.DATASET)(
        cfg,
        cfg.DATASET.ROOT,
        cfg.DATASET.TEST_SET,
        False,
        transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ]),
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=cfg.TEST.BATCH_SIZE_PER_GPU * len(cfg.GPUS),
        shuffle=False,
        num_workers=cfg.WORKERS,
        pin_memory=True,
    )

    # Run evaluation.
    validate(
        config=cfg,
        val_loader=valid_loader,
        val_dataset=valid_dataset,
        model=model,
        criterion_kpts=criterion,
        output_dir=final_output_dir,
        tb_log_dir=tb_log_dir,
        log_type=cfg.LOG_TYPE,
    )


if __name__ == '__main__':
    main()
