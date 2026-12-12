"""Stages 2, 3 and 5: shared ResNet-50 + FPN backbone, two-stage (Faster R-CNN)
detection head, and a small multi-label quality head (Sections 3.4.2-3.4.3)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                          fasterrcnn_resnet50_fpn_v2)
from torchvision.models.detection import roi_heads as _roi_heads
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .schema import DETECTOR_CLASSES, TIER_C

# ----------------------------------------------------- class-weighted loss
_CLASS_WEIGHTS = None   # set by set_class_weights(); None = plain CE


def _weighted_fastrcnn_loss(class_logits, box_regression, labels, regression_targets):
    """Copy of torchvision's fastrcnn_loss with per-class weights on the CE term."""
    labels = torch.cat(labels, dim=0)
    regression_targets = torch.cat(regression_targets, dim=0)
    w = None if _CLASS_WEIGHTS is None else _CLASS_WEIGHTS.to(class_logits.device)
    classification_loss = F.cross_entropy(class_logits, labels, weight=w)
    pos = torch.where(labels > 0)[0]
    labels_pos = labels[pos]
    N, num_classes = class_logits.shape
    box_regression = box_regression.reshape(N, box_regression.size(-1) // 4, 4)
    box_loss = F.smooth_l1_loss(box_regression[pos, labels_pos], regression_targets[pos],
                                beta=1 / 9, reduction="sum")
    return classification_loss, box_loss / labels.numel()


def set_class_weights(counts: dict):
    """counts: {class_name: number of boxes in the training split}.
    Weight = 1/sqrt(frequency), normalised to mean 1; background weight 1."""
    global _CLASS_WEIGHTS
    import math
    ws = [1.0 / math.sqrt(max(counts.get(c, 1), 1)) for c in DETECTOR_CLASSES]
    m = sum(ws) / len(ws)
    _CLASS_WEIGHTS = torch.tensor([1.0] + [x / m for x in ws], dtype=torch.float32)
    _roi_heads.fastrcnn_loss = _weighted_fastrcnn_loss   # monkey-patch


# ----------------------------------------------------------- the model
class QualityHead(nn.Module):
    """Global-average-pools two FPN levels -> MLP -> one logit per Tier C item."""

    def __init__(self, in_ch=256, n_out=len(TIER_C)):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * in_ch, 256), nn.ReLU(inplace=True),
                                 nn.Dropout(0.3), nn.Linear(256, n_out))

    def forward(self, feats):
        a = F.adaptive_avg_pool2d(feats["3"], 1).flatten(1)
        b = F.adaptive_avg_pool2d(feats["pool"], 1).flatten(1)
        return self.mlp(torch.cat([a, b], 1))


class DAPScorer(nn.Module):
    def __init__(self, init="imagenet", image_size=1024):
        super().__init__()
        n_cls = len(DETECTOR_CLASSES) + 1
        if init == "coco":
            det = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                             min_size=image_size, max_size=image_size)
            in_f = det.roi_heads.box_predictor.cls_score.in_features
            det.roi_heads.box_predictor = FastRCNNPredictor(in_f, n_cls)
        elif init == "imagenet":
            det = fasterrcnn_resnet50_fpn_v2(weights=None,
                                             weights_backbone=ResNet50_Weights.IMAGENET1K_V2,
                                             num_classes=n_cls,
                                             min_size=image_size, max_size=image_size)
        else:   # "none": random init, only for the offline smoke test
            det = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                             num_classes=n_cls,
                                             min_size=image_size, max_size=image_size)
        # drawings are small marks on a big page: allow many detections
        det.roi_heads.detections_per_img = 150
        det.roi_heads.score_thresh = 0.01     # real thresholds are per class, later
        self.det = det
        self.quality = QualityHead()
        self._cam_store = {}

    def forward(self, images, targets=None):
        """images: list of 3xHxW float tensors in [0,1].
        Training: returns dict of losses (detector) and quality logits.
        Eval: returns (detections, quality_logits)."""
        d = self.det
        orig = [im.shape[-2:] for im in images]
        im_list, targets_t = d.transform(images, targets)
        feats = d.backbone(im_list.tensors)
        if feats["3"].requires_grad:
            feats["3"].register_hook(lambda g: self._cam_store.__setitem__("grad", g))
        self._cam_store["act"] = feats["3"]
        proposals, rpn_losses = d.rpn(im_list, feats, targets_t)
        dets, det_losses = d.roi_heads(feats, proposals, im_list.image_sizes, targets_t)
        q = self.quality(feats)
        if self.training:
            return {**rpn_losses, **det_losses}, q
        dets = d.transform.postprocess(dets, im_list.image_sizes, orig)
        return dets, q


def quality_loss(logits, target, pos_weight=None):
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def grad_cam(model: DAPScorer, image: torch.Tensor, item: int) -> torch.Tensor:
    """Grad-CAM for one Tier C output on FPN level '3'. Returns HxW in [0,1]."""
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        img = image.clone().requires_grad_(True)  # makes the graph require grad
        _, q = model([img])
        q[0, item].backward()
    act, grad = model._cam_store["act"], model._cam_store["grad"]
    w = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * act).sum(1, keepdim=True))
    # feature map covers the transformed (resized) image; map back to input size
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp_min(1e-8)).detach().cpu()
