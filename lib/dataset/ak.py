from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import math
import logging
import os

"""
AnimalKingdom (AK) dataset wrapper for animal keypoint estimation.

This file provides:
    - COCO-style keypoint DB construction for AK (23 joints).
    - Dataset metadata (flip pairs, parents, upper/lower body sets).
    - PCK-style evaluation in heatmap space with bbox/scale normalization.

Only comments/docstrings are organized for clarity; computational logic is unchanged.
"""

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json_tricks as json
from collections import OrderedDict
import json
import numpy as np
import torch
from scipy.io import loadmat, savemat

from dataset.JointsDataset import JointsDataset

logger = logging.getLogger(__name__)


class AnimalKingdomDataset(JointsDataset):
    """
    AnimalKingdom keypoint dataset (23 joints).

    Integrates with the HRNet-style `JointsDataset` base:
        - Loads COCO-format annotations for AK.
        - Builds GT DB with joints, visibility, bbox-derived center/scale.
        - Provides PCK-style evaluation for model outputs.
    """
    def __init__(self, cfg, root, image_set, is_train, transform=None):
        super().__init__(cfg, root, image_set, is_train, transform)
        # Joint ordering (23):
        # 0 Head_Mid_Top, 1 Eye_L, 2 Eye_R, 3 Mouth_Front_Top,
        # 4 Mouth_Back_L, 5 Mouth_Back_R, 6 Mouth_Front_Bottom,
        # 7 Shoulder_L, 8 Shoulder_R, 9 Elbow_L, 10 Elbow_R,
        # 11 Wrist_L, 12 Wrist_R, 13 Torso_Mid_Back,
        # 14 Hip_L, 15 Hip_R, 16 Knee_L, 17 Knee_R,
        # 18 Ankle_L, 19 Ankle_R, 20 Tail_Top_Back,
        # 21 Tail_Mid_Back, 22 Tail_End_Back.
        self.num_joints = 23
        self.flip_pairs = [[1, 2], [4, 5], [7, 8], [9, 10], [11, 12], [14, 15], [16, 17], [18, 19]]
        self.parent_ids = [3, 3, 3, 6, 6, 6, 13, 13, 13, 7, 8, 9, 10, 13, 13, 13, 14, 15, 16, 17, 13, 20, 21]
        self.use_gt_bbox = cfg.TEST.COCO_BBOX_FILE
        self.upper_body_ids = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
        self.lower_body_ids = (14, 15, 16, 17, 18, 19, 20, 21, 22)

        # logger.info('=> annotation_path:{}'.format(self._get_ann_file_keypoint()))
        self.coco = COCO(self._get_ann_file_keypoint())
        self.image_set_index = self.coco.getImgIds()
        # deal with class names
        cats = [cat['name']
                for cat in self.coco.loadCats(self.coco.getCatIds())]
        self.classes = ['__background__'] + cats
        logger.info('=> classes: {}, and the number of classes is {}'.format(self.classes, len(self.classes)))
        self.num_classes = len(self.classes)
        self._class_to_ind = dict(zip(self.classes, range(self.num_classes)))
        self._class_to_coco_ind = dict(zip(cats, self.coco.getCatIds()))
        self._coco_ind_to_class_ind = dict(
            [
                (self._class_to_coco_ind[cls], self._class_to_ind[cls])
                for cls in self.classes[1:]
            ]
        )

        self.db = self._get_db()

        if is_train and cfg.DATASET.SELECT_DATA:
            self.db = self.select_data(self.db)

        logger.info('=> load {} samples'.format(len(self.db)))

    def _get_ann_file_keypoint(self):
        """Return path to COCO-format annotation file for the given split."""
        return os.path.join(
            'data/ak/pose_estimation/annotation_coco/ak_P3_mammal/' + self.image_set + '.json'
        )

    def image_path_from_index(self, index):
        """Map integer image id to absolute image file path under `root/images`."""
        file_name = '%012d.jpg' % index

        # prefix = self.image_set

        # data_name = prefix + '.zip@' if self.data_format == 'zip' else prefix

        image_path = os.path.join(
            self.root, 'images', file_name)

        return image_path

    def _box2cs(self, box):
        x, y, w, h = box[:4]
        return self._xywh2cs(x, y, w, h)

    def _xywh2cs(self, x, y, w, h):
        center = np.zeros((2), dtype=np.float32)
        center[0] = x + w * 0.5
        center[1] = y + h * 0.5

        if w > self.aspect_ratio * h:
            h = w * 1.0 / self.aspect_ratio
        elif w < self.aspect_ratio * h:
            w = h * self.aspect_ratio
        scale = np.array(
            [w * 1.0 / self.pixel_std, h * 1.0 / self.pixel_std],
            dtype=np.float32)
        if center[0] != -1:
            scale = scale * 1.25

        return center, scale

    def _get_db(self):
        """Build GT DB by loading all COCO keypoint annotations for this split."""
        gt_db = self._load_coco_keypoint_annotations()
        return gt_db

    def _load_coco_keypoint_annotations(self):
        """Iterate over images and gather per-instance annotation entries."""
        gt_db = []
        for index in self.image_set_index:
            gt_db.extend(self._load_coco_keypoint_annotations_kernel(index))
        return gt_db

    def _load_coco_keypoint_annotations_kernel(self, index):
        """
        Load valid instances for a single image (COCO-format).

        Filters out:
            - Instances without bbox or keypoints,
            - Instances with zero keypoints,
            - Background class.
        """
        img_ann = self.coco.loadImgs(index)[0]
        width = img_ann['width']
        height = img_ann['height']
        num_joints = self.num_joints

        annIds = self.coco.getAnnIds(imgIds=index, iscrowd=False)
        objs = self.coco.loadAnns(annIds)

        # sanitize bboxes
        valid_objs = []
        for obj in objs:
            if 'bbox' not in obj:
                continue
            x, y, w, h = obj['bbox']
            x1 = np.max((0, x))
            y1 = np.max((0, y))
            x2 = np.min((width - 1, x1 + np.max((0, w - 1))))
            y2 = np.min((height - 1, y1 + np.max((0, h - 1))))
            if obj['area'] > 0 and x2 >= x1 and y2 >= y1:
                obj['clean_bbox'] = [x1, y1, x2 - x1 + 1, y2 - y1 + 1]
                valid_objs.append(obj)
        objs = valid_objs

        bbox_id = 0
        rec = []
        for obj in objs:
            if 'keypoints' not in obj:
                continue
            if 'num_keypoints' in obj and obj['num_keypoints'] == 0:
                continue
            cls = self._coco_ind_to_class_ind[obj['category_id']]
            if cls == 0:
                continue

            # ignore objs without keypoints annotation
            if max(obj['keypoints']) == 0:
                continue

            joints_3d = np.zeros((self.num_joints, 3), dtype=float)
            joints_3d_vis = np.zeros((self.num_joints, 3), dtype=float)
            for ipt in range(self.num_joints):
                joints_3d[ipt, 0] = obj['keypoints'][ipt * 3 + 0]
                joints_3d[ipt, 1] = obj['keypoints'][ipt * 3 + 1]
                joints_3d[ipt, 2] = 0
                t_vis = obj['keypoints'][ipt * 3 + 2]
                if t_vis > 1:
                    t_vis = 1
                joints_3d_vis[ipt, 0] = t_vis
                joints_3d_vis[ipt, 1] = t_vis
                joints_3d_vis[ipt, 2] = 0

            center, scale = self._box2cs(obj['clean_bbox'][:4])

            # image_file = os.path.join(self.root, 'images', self.id2name[index])
            image_dir = 'images.zip@' if self.data_format == 'zip' else 'pose_estimation/dataset'
            image_name = img_ann['file_name']
            rec.append({
                'image': os.path.join(self.root + '/' + image_dir + '/' + image_name),
                # os.path.join(self.root, image_dir, self.id2name[index]),
                'bboxes': obj['clean_bbox'][:4],
                'center': center,
                'scale': scale,
                'joints_3d': joints_3d,
                'joints_3d_vis': joints_3d_vis,
                'filename': '',
                'imgnum': 0,
                'bbox_score': 1,
                'bbox_id': bbox_id
            })
            bbox_id = bbox_id + 1
        return rec

    def evaluate(self, cfg, preds, output_dir, *args, **kwargs):
        """
        PCK-style evaluation on AnimalKingdom.

        Steps:
            1) Convert predicted coords to 1-based indexing.
            2) Use stored GT DB (`self.db`) for visibility and scale/bbox stats.
            3) Normalize joint errors by per-instance bbox-derived threshold.
            4) Report per-part and mean PCK scores.

        Returns:
            name_value: OrderedDict of metric name -> value
            perf_indicator: primary metric (Mean PCK)
        """
        # Convert 0-based index to 1-based index
        preds = preds[:, :, 0:2] + 1.0

        if output_dir:
            pred_file = os.path.join(output_dir, 'pred.mat')
            savemat(pred_file, mdict={'preds': preds})

        SC_BIAS = 1
        threshold = 0.05

        # Use the in-memory GT DB (`self.db`) instead of reloading JSON.
        # Each entry contains: 'joints_3d', 'joints_3d_vis', 'scale', 'center', etc.
        gt_list = self.db 

        # Extract visibility, GT coordinates and scale from DB entries.
        # Note: `joints_3d_vis` is [N_joints, 3]; we use one channel as visibility.
        jnt_visible = [x['joints_3d_vis'][:, 0] for x in gt_list]
        pos_gt_src = [x['joints_3d'][:, 0:2] for x in gt_list]
        scale = [x['scale'] for x in gt_list]

        # Convert to numpy for vectorized operations.
        scale = np.array(scale)
        scale = scale * 200 * math.sqrt(2)
        
        # Compute normalization threshold per instance from bbox or scale.
        threshold_bbox = []
        for item in gt_list:
            if 'bboxes' in item:
                bbox = np.array(item['bboxes'])
                bbox_thr = np.max(bbox[2:])
            else:
                # Fallback: approximate bbox size from stored scale.
                s = item['scale']
                bbox_thr = np.max(s) * 200.0 
            threshold_bbox.append(np.array(bbox_thr))
        threshold_bbox = np.array(threshold_bbox)

        # Transpose to [N_joints, N_samples] to match later computations.
        jnt_visible = np.transpose(jnt_visible, [1, 0])
        pos_pred_src = np.transpose(preds, [1, 2, 0])
        pos_gt_src = np.transpose(pos_gt_src, [1, 2, 0])
        
        # Joint name list (for grouping into body parts).
        dataset_joints = [
            ["Head_Mid_Top"], ["Eye_Left"], ["Eye_Right"], ["Mouth_Front_Top"],
            ["Mouth_Back_Left"], ["Mouth_Back_Right"], ["Mouth_Front_Bottom"],
            ["Shoulder_Left"], ["Shoulder_Right"], ["Elbow_Left"], ["Elbow_Right"],
            ["Wrist_Left"], ["Wrist_Right"], ["Torso_Mid_Back"], ["Hip_Left"],
            ["Hip_Right"], ["Knee_Left"], ["Knee_Right"], ["Ankle_Left"],
            ["Ankle_Right"], ["Tail_Top_Back"], ["Tail_Mid_Back"], ["Tail_End_Back"]
        ]
        dataset_joints = np.array(dataset_joints)
        
        # Indices of part groups used for reporting.
        head = np.where(dataset_joints == 'Head_Mid_Top')[0][0]
        lsho = np.where(dataset_joints == 'Shoulder_Left')[0][0]
        lelb = np.where(dataset_joints == 'Elbow_Left')[0][0]
        lwri = np.where(dataset_joints == 'Wrist_Left')[0][0]
        lhip = np.where(dataset_joints == 'Hip_Left')[0][0]
        lkne = np.where(dataset_joints == 'Knee_Left')[0][0]
        lank = np.where(dataset_joints == 'Ankle_Left')[0][0]

        rsho = np.where(dataset_joints == 'Shoulder_Right')[0][0]
        relb = np.where(dataset_joints == 'Elbow_Right')[0][0]
        rwri = np.where(dataset_joints == 'Wrist_Right')[0][0]
        rhip = np.where(dataset_joints == 'Hip_Right')[0][0]
        rkne = np.where(dataset_joints == 'Knee_Right')[0][0]
        rank = np.where(dataset_joints == 'Ankle_Right')[0][0]

        tmouth = np.where(dataset_joints == 'Mouth_Front_Top')[0][0]
        lmouth = np.where(dataset_joints == 'Mouth_Back_Left')[0][0]
        rmouth = np.where(dataset_joints == 'Mouth_Back_Right')[0][0]
        bmouth = np.where(dataset_joints == 'Mouth_Front_Bottom')[0][0]
        ttail = np.where(dataset_joints == 'Tail_Top_Back')[0][0]
        mtail = np.where(dataset_joints == 'Tail_Mid_Back')[0][0]
        btail = np.where(dataset_joints == 'Tail_End_Back')[0][0]

        # Joint-wise Euclidean errors.
        uv_error = pos_pred_src - pos_gt_src
        uv_err = np.linalg.norm(uv_error, axis=1)

        # Normalize errors by per-instance bbox-derived length.
        threshold_bbox *= SC_BIAS
        length = threshold_bbox
        scale = np.multiply(length, np.ones((len(uv_err), 1)))
        
        scaled_uv_err = np.divide(uv_err, scale)
        scaled_uv_err = np.multiply(scaled_uv_err, jnt_visible)
        jnt_count = np.sum(jnt_visible, axis=1)

        less_than_threshold = np.multiply((scaled_uv_err <= threshold), jnt_visible)
        
        # Avoid division by zero for joints that never appear.
        jnt_count[jnt_count == 0] = 1.0 
        
        PCKh = np.divide(100. * np.sum(less_than_threshold, axis=1), jnt_count)

        # Aggregate PCK over semantic body parts and overall mean.
        jnt_ratio = jnt_count / np.sum(jnt_count).astype(np.float64)
        name_value = [
            ('Head', PCKh[head]),
            ('Shoulder', 0.5 * (PCKh[lsho] + PCKh[rsho])),
            ('Elbow', 0.5 * (PCKh[lelb] + PCKh[relb])),
            ('Wrist', 0.5 * (PCKh[lwri] + PCKh[rwri])),
            ('Hip', 0.5 * (PCKh[lhip] + PCKh[rhip])),
            ('Knee', 0.5 * (PCKh[lkne] + PCKh[rkne])),
            ('Ankle', 0.5 * (PCKh[lank] + PCKh[rank])),
            ('Mouth', 0.25 * (PCKh[tmouth] + PCKh[lmouth] + PCKh[rmouth] + PCKh[bmouth])),
            ('Tail', (PCKh[ttail] + PCKh[mtail] + PCKh[btail]) / 3),
            ('Mean', np.sum(PCKh * jnt_ratio))
        ]
        name_value = OrderedDict(name_value)
        return name_value, name_value['Mean']
#
#     def ReturnWeight(cfg):
#         weight = torch.nn.Parameter(torch.ones((cfg.MODEL.NUM_JOINTS, 1), dtype=torch.float32).cuda())
#
#         return weight
