from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

"""
Training/validation utilities with CutMix augmentation for heatmap-based keypoint models.

This module contains:
    - CutMix augmentation tailored for keypoint heatmaps, including target_weight updates
      to handle occluded/mixed keypoints under the CutMix region.
    - A training loop (`train_cutmix`) that supports:
        (i) main keypoint heatmap loss,
        (ii) auxiliary intermediate supervision, and
        (iii) part-level weak supervision built from dynamic clustering assignments.
    - A validation loop (`validate`) that reports metrics through the dataset evaluator.

The goal of these comments is to document intent and tensor shapes in a paper/open-source
style, while keeping the implementation unchanged.
"""

import time
import logging
import os

import numpy as np
import torch

from core.evaluate import accuracy
from core.inference import get_final_preds
from core.inference import get_max_preds
from utils.transforms import flip_back
from utils.vis import save_debug_images
logger = logging.getLogger(__name__)


def cutmix_data_no_target_weight_update(input, target, target_weight, alpha=1.0, cutmix_prob=1.0):
    """
    Apply CutMix augmentation for heatmap regression without modifying target weights in-place.

    This implementation:
        - Mixes image pixels within a random rectangle.
        - Mixes heatmap targets within the corresponding downsampled rectangle.
        - Updates target weights by masking keypoints based on whether their argmax falls
          inside/outside the CutMix region (see `get_max_preds`).

    Args:
        input: input images, Tensor [B, C, H, W]
        target: target heatmaps, Tensor [B, N, H', W'] (often H'=H/4, W'=W/4)
        target_weight: per-joint weights, Tensor [B, N, 1]
        alpha: Beta distribution parameter for sampling lam
        cutmix_prob: probability to apply CutMix

    Returns:
        input_mix: mixed images, [B, C, H, W]
        target_mix: mixed heatmaps, [B, N, H', W']
        target_weight_mix_A: weights for "A image outside bbox" region, [B, N, 1]
        target_weight_mix_B: weights for "B image inside bbox" region, [B, N, 1] (or None)
        lam: area ratio for the A region (1 - bbox_area / image_area), float; if CutMix is
             not applied, lam = -1 and the function returns early.
    """

    r = np.random.rand(1)
    if alpha > 0 and r < cutmix_prob:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = -1    
        return input, target, target_weight, None, lam

    batch_size = input.size()[0]
    index = torch.randperm(batch_size, device=input.device)

    bbx1, bby1, bbx2, bby2 = rand_bbox(input.size(), lam)
    bbx1_t, bby1_t, bbx2_t, bby2_t = bbx1 // 4, bby1 // 4, bbx2 // 4, bby2 // 4

    input_A = input.clone()
    target_A = target.clone()
    target_weight_A = target_weight.clone().view(-1, target.size(1))

    input_B = input[index].clone()
    target_B = target[index].clone()
    target_weight_B = target_weight[index].clone().view(-1, target.size(1))

    input_mix = input_A
    input_mix[:, :, bbx1:bbx2, bby1:bby2] = input_B[:, :, bbx1:bbx2, bby1:bby2]

    target_mix = target_A
    target_mix[:, :, bbx1_t:bbx2_t, bby1_t:bby2_t] = target_B[:, :, bbx1_t:bbx2_t, bby1_t:bby2_t]

    # Update target weights by masking keypoints based on whether their predicted
    # location (argmax on target heatmap) falls inside the CutMix region.
    keypoints_A, _ = get_max_preds(target_A.clone().cpu().numpy())
    keypoints_B, _ = get_max_preds(target_B.clone().cpu().numpy())

    kps_A_inside_bbox = (
            (keypoints_A[:, :, 0] >= bbx1_t) *
            (keypoints_A[:, :, 0] <= bbx2_t) *
            (keypoints_A[:, :, 1] >= bby1_t) *
            (keypoints_A[:, :, 1] <= bby2_t)
    )

    kps_A_outside_bbox = torch.tensor((~kps_A_inside_bbox) * 1.0)
    target_weight_mix_A = (kps_A_outside_bbox * target_weight_A).view(-1, target.size(1), 1)

    kps_B_inside_bbox = (
            (keypoints_B[:, :, 0] >= bbx1_t) *
            (keypoints_B[:, :, 0] <= bbx2_t) *
            (keypoints_B[:, :, 1] >= bby1_t) *
            (keypoints_B[:, :, 1] <= bby2_t)
    )

    kps_B_inside_bbox = torch.tensor(kps_B_inside_bbox * 1.0)
    target_weight_mix_B = (kps_B_inside_bbox * target_weight_B).view(-1, target.size(1), 1)

    # Recompute lam as the retained area ratio of A after clamping bbox to image borders.
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1)) / (input.size()[-1] * input.size()[-2])

    return input_mix, target_mix, target_weight_mix_A, target_weight_mix_B, lam


def rand_bbox(size, lam):
    """
    Sample a CutMix rectangle.

    Args:
        size: input tensor size (expects [B, C, H, W] or compatible)
        lam: CutMix mixing ratio from Beta distribution
    Returns:
        (bbx1, bby1, bbx2, bby2): rectangle corners in image coordinates.
    """
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1 - lam)
    # cut_rat = 1 - lam
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


def cutmix_criterion(criterion, pred, target, tweighta, tweightb, lam):
    return lam * criterion(pred, target, tweighta) + (1 - lam) * criterion(pred, target, tweightb)

def train_cutmix(config, train_loader, model, criterion_kpts, optimizer, epoch,
                 output_dir):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()

    kpt_losses = AverageMeter()
    aux_losses = AverageMeter()
    bp_losses = AverageMeter()
    acc = AverageMeter()

    model.train()

    end = time.time()
    from core.loss import JointsMSELoss
    aux_criterion = JointsMSELoss(use_target_weight=config.LOSS.USE_TARGET_WEIGHT).cuda()
    
    from core.loss import JointsMSELoss
    part_criterion = JointsMSELoss(use_target_weight=config.LOSS.USE_TARGET_WEIGHT).cuda()
    part_weight = float(config.LOSS.get('PART_WEIGHT', 0.05))

    from math import cos, pi
    total_epochs = max(1, config.TRAIN.END_EPOCH)
    base_aux_weight = float(config.LOSS.get('AUX_WEIGHT', 0.1))

    for i, (input, target, target_weight, meta) in enumerate(train_loader):
        data_time.update(time.time() - end)
        m_input, m_target, m_tweia, m_tweib, lam = \
            cutmix_data_no_target_weight_update(input, target, target_weight, alpha=1.0, cutmix_prob=1.0)


        aux_heatmap, part_heatmap, final_heatmaps, assign = model(m_input)

        m_target = m_target.cuda(non_blocking=True)
        m_tweia = m_tweia.cuda(non_blocking=True)
        if m_tweib is not None:
            m_tweib = m_tweib.cuda(non_blocking=True)

        if lam < 0: 
            kpt_loss = criterion_kpts(final_heatmaps, m_target, m_tweia)
        else:  
            kpt_loss = cutmix_criterion(criterion_kpts, final_heatmaps, m_target, m_tweia, m_tweib, lam)
        
        aux_weight = base_aux_weight * 0.5 * (1.0 + cos(pi * min(epoch, total_epochs) / total_epochs))
        if aux_heatmap is not None and aux_weight > 0:
            if lam < 0:
                aux_loss = aux_criterion(aux_heatmap, m_target, m_tweia)
            else:
                aux_loss = cutmix_criterion(aux_criterion, aux_heatmap, m_target, m_tweia, m_tweib, lam)
        else:
            aux_loss = 0.0 if isinstance(kpt_loss, float) else torch.tensor(0.0, device=final_heatmaps.device)
        
        if assign is not None and part_heatmap is not None and part_weight > 0:
            # Build assignment matrix A: [B, N, P].
            A = torch.nn.functional.one_hot(assign.to(m_target.device),
                                            num_classes=part_heatmap.size(1)).float()
            # Pool keypoint GT heatmaps into part GT heatmaps: [B, P, H, W].
            counts = A.sum(dim=1).clamp_min(1e-6)  # [B,P]
            part_target = torch.bmm(A.permute(0, 2, 1),  # [B,P,N]
                                    m_target.view(m_target.size(0), m_target.size(1), -1)
                                   ).view(m_target.size(0), A.size(-1), *m_target.shape[-2:])
            part_target = part_target / counts.unsqueeze(-1).unsqueeze(-1)
            
            # Pool per-joint weights to part weights: [B, P, 1].
            part_twa = torch.bmm(A.permute(0, 2, 1), m_tweia.float()).clamp_max(1.0)  # [B,P,1]
            part_twb = part_twa  # fallback
            if m_tweib is not None:
                part_twb = torch.bmm(A.permute(0, 2, 1), m_tweib.float()).clamp_max(1.0)  # [B,P,1]
            
            # Part loss (CutMix-aware).
            if lam < 0:
                part_loss = part_criterion(part_heatmap, part_target, part_twa)
            else:
                part_loss = cutmix_criterion(part_criterion, part_heatmap, part_target, part_twa, part_twb, lam)
        else:
            part_loss = torch.tensor(0.0, device=final_heatmaps.device)

        loss = kpt_loss + aux_weight * aux_loss + part_weight * part_loss
        
        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning(f"[Epoch {epoch}][Iter {i}] Detected NaN/Inf in loss! Skipping batch.")
            continue
        if torch.isnan(final_heatmaps).any() or torch.isinf(final_heatmaps).any():
            logger.warning(f"[Epoch {epoch}][Iter {i}] Detected NaN/Inf in model output! Skipping batch.")
            continue
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.01)
        optimizer.step()

        kpt_losses.update(kpt_loss.item(), input.size(0))
        aux_losses.update((aux_loss.item() if hasattr(aux_loss, 'item') else float(aux_loss)) * aux_weight, input.size(0))
        bp_losses.update(part_loss.item() * part_weight, input.size(0))
        losses.update(loss.item(), input.size(0))

        # Accuracy is computed from final_heatmaps (not aux/part).
        _, avg_acc, cnt, pred = accuracy(final_heatmaps.detach().cpu().numpy(),
                                         m_target.detach().cpu().numpy())    # 修改1
        acc.update(avg_acc, cnt)

        batch_time.update(time.time() - end)
        end = time.time()

        if i % config.PRINT_FREQ == 0:
            msg = 'Epoch: [{0}][{1}/{2}]\t' \
                  'Time {batch_time.val:.3f}s ({batch_time.avg:.3f}s)\t' \
                  'Speed {speed:.1f} samples/s\t' \
                  'Data {data_time.val:.3f}s ({data_time.avg:.3f}s)\t' \
                  'Loss {loss.val:.5f} ({loss.avg:.5f})\t' \
                  'KptLoss {kpt_loss.val:.5f} ({kpt_loss.avg:.5f})\t' \
                  'AuxLoss(w={aux_w:.3f}) {aux_loss.val:.5f} ({aux_loss.avg:.5f})\t' \
                  'PartLoss(w={part_w:.3f}) {bp_loss.val:.5f} ({bp_loss.avg:.5f})\t' \
                  'Accuracy {acc.val:.3f} ({acc.avg:.3f})'.format(
                      epoch, i, len(train_loader), batch_time=batch_time,
                      speed=input.size(0) / batch_time.val,
                      data_time=data_time, loss=losses, kpt_loss=kpt_losses,
                      aux_loss=aux_losses, bp_loss=bp_losses, acc=acc,
                      aux_w=aux_weight, part_w=part_weight)
            logger.info(msg)

            prefix = '{}_{}'.format(os.path.join(output_dir, 'train'), i)
            # Debug images are generated from final_heatmaps.
            save_debug_images(config, m_input, meta, m_target, pred * 4, final_heatmaps,
                              prefix)
            
    # W&B logging payload (separating kpt/aux/part contributions).
    wandb_train_log = {
        "train_loss": losses.avg,
        "train_acc": acc.avg,
        "kpt_loss": kpt_losses.avg,
        "aux_loss": aux_losses.avg,
        "part_loss": bp_losses.avg,
    }
    return wandb_train_log
def validate(config, val_loader, val_dataset, model, criterion_kpts, output_dir,
             tb_log_dir, writer_dict=None, log_type='map'):
    """
    Validate on a held-out set and report dataset-specific metrics.

    Notes:
        - Uses `val_dataset.evaluate(...)` to compute metrics (e.g., mAP or PCK).
        - Supports optional flip test as in common pose-estimation baselines.
        - This function keeps the original logic; comments clarify data containers and
          bbox_id handling for evaluator compatibility.
    """
    batch_time = AverageMeter()
    losses = AverageMeter()
    acc = AverageMeter()

    model.eval()

    num_samples = len(val_dataset)
    all_preds = np.zeros(
        (num_samples, config.MODEL.NUM_JOINTS, 3),
        dtype=np.float32
    )
    all_boxes = np.zeros((num_samples, 6))

    image_path = []
    filenames = []
    imgnums = []
    bbox_ids = []  

    idx = 0
    with torch.no_grad():
        end = time.time()
        for i, (input, target, target_weight, meta) in enumerate(val_loader):

            _, _, output, _ = model(input)

            if config.TEST.FLIP_TEST:
                input_flipped = torch.from_numpy(np.flip(input.cpu().numpy(), 3).copy()).cuda()
                _, _, outputs_flipped, _ = model(input_flipped)
                output_flipped = flip_back(outputs_flipped.cpu().numpy(),
                                           val_dataset.flip_pairs)
                output_flipped = torch.from_numpy(output_flipped.copy()).cuda()
                output = (output + output_flipped) * 0.5

            target = target.cuda(non_blocking=True)
            target_weight = target_weight.cuda(non_blocking=True)

            loss = criterion_kpts(output, target, target_weight)

            num_images = input.size(0)
            losses.update(loss.item(), num_images)
            _, avg_acc, cnt, pred = accuracy(output.cpu().numpy(),
                                             target.cpu().numpy())
            acc.update(avg_acc, cnt)

            batch_time.update(time.time() - end)
            end = time.time()

            c = meta['center'].numpy()
            s = meta['scale'].numpy()
            score = meta['bbox_score'].numpy()

            # Collect metadata for evaluation.
            image_path.extend(meta['image'])
            if 'filename' in meta:
                filenames.extend(meta['filename'])
            if 'imgnum' in meta:
                imgnums.extend(meta['imgnum'])

            # bbox_id: store as a flat [B] tensor per batch, then concatenate outside the loop.
            if 'bbox_id' in meta:
                bid = meta['bbox_id']
                if torch.is_tensor(bid):
                    bid = bid.detach().to('cpu').to(torch.long).view(-1)
                else:
                    bid = torch.as_tensor(bid, dtype=torch.long).view(-1)
                bbox_ids.append(bid)

            preds, maxvals = get_final_preds(
                config, output.clone().cpu().numpy(), c, s)

            all_preds[idx:idx + num_images, :, 0:2] = preds[:, :, 0:2]
            all_preds[idx:idx + num_images, :, 2:3] = maxvals
            all_boxes[idx:idx + num_images, 0:2] = c[:, 0:2]
            all_boxes[idx:idx + num_images, 2:4] = s[:, 0:2]
            all_boxes[idx:idx + num_images, 4] = np.prod(s * 200, 1)
            all_boxes[idx:idx + num_images, 5] = score

            idx += num_images

            if i % config.PRINT_FREQ == 0:
                msg = 'Test: [{0}/{1}]\t' \
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t' \
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t' \
                      'Accuracy {acc.val:.3f} ({acc.avg:.3f})'.format(
                    i, len(val_loader), batch_time=batch_time,
                    loss=losses, acc=acc)
                logger.info(msg)

                prefix = '{}_{}'.format(os.path.join(output_dir, 'val'), i)
                save_debug_images(config, input, meta, target, pred * 4, output,
                                  prefix)

        # Concatenate bbox_ids to a single vector [N] for evaluator compatibility.
        if len(bbox_ids):
            bbox_ids = torch.cat(bbox_ids, dim=0).cpu().numpy()  # [N]
        else:
            bbox_ids = np.empty((0,), dtype=np.int64)

        name_values, perf_indicator = val_dataset.evaluate(
            config, all_preds, output_dir, all_boxes, bbox_ids, image_path,
            filenames, imgnums
        )

        model_name = config.MODEL.NAME
        _print_name_value(name_values, model_name)

        wandb_val_log = {}
        if name_values and isinstance(name_values, dict):
            if log_type == 'map':
                wandb_val_log = {
                    "val_loss": losses.avg,
                    "val_acc": acc.avg,
                    "mAP": perf_indicator,
                    "AP.5": name_values.get('Ap .5', 0),
                    "AP.75": name_values.get('AP .75', 0),
                    "AP(M)": name_values.get('AP (M)', 0),
                    "AP(L)": name_values.get('AP (L)', 0),
                    "mAR": name_values.get('AR', 0),
                    "AR.5": name_values.get('AR .5', 0),
                    "AR.75": name_values.get('AR .75', 0),
                    "AR(M)": name_values.get('AR (M)', 0),
                    "AR(L)": name_values.get('AR (L)', 0),
                }
            elif log_type == 'pck':
                wandb_val_log = {
                    "val_loss": losses.avg,
                    "val_acc": acc.avg,
                    "Head": name_values.get('Head', 0),
                    "Shoulder": name_values.get('Shoulder', 0),
                    "Elbow": name_values.get('Elbow', 0),
                    "Wrist": name_values.get('Wrist', 0),
                    "Hip": name_values.get('Hip', 0),
                    "Knee": name_values.get('Knee', 0),
                    "Ankle": name_values.get('Ankle', 0),
                    "Mouth": name_values.get('Mouth', 0),
                    "Tail": name_values.get('Tail', 0),
                    "Mean": name_values.get('Mean', 0),
                }
            else:
                wandb_val_log = {}

    return perf_indicator, wandb_val_log

def _print_name_value(name_value, full_arch_name):
    names = name_value.keys()
    values = name_value.values()
    num_values = len(name_value)
    logger.info(
        '| Arch ' +
        ' '.join(['| {}'.format(name) for name in names]) +
        ' |'
    )
    logger.info('|---' * (num_values + 1) + '|')

    if len(full_arch_name) > 15:
        full_arch_name = full_arch_name[:8] + '...'
    logger.info(
        '| ' + full_arch_name + ' ' +
        ' '.join(['| {:.3f}'.format(value) for value in values]) +
        ' |'
    )


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0
