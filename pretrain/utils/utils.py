import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Callable

def reshape_image(image: torch.Tensor) -> torch.Tensor:
    """
    (B, H, W) -> (B, 3, 224, 224)
    """
    image = image.unsqueeze(1).repeat(1, 3, 1, 1)
    image = F.interpolate(image, size=(224, 224), mode='bilinear', align_corners=False)
    return image

import torch
from torch import distributed as dist

def gather_features(
    image3d_features,
    image_features=None,
    text_features=None,
    local_loss=False,
    gather_with_grad=True,
    rank=0,
    world_size=1,
):
    def _gather_feature(feature, local_loss, gather_with_grad, rank, world_size):
        if feature is None:
            return None
        
        if gather_with_grad:
            gathered = torch.cat(dist.nn.all_gather(feature), dim=0)
        else:
            gathered = [torch.zeros_like(feature) for _ in range(world_size)]
            dist.all_gather(gathered, feature)
            if not local_loss:
                gathered[rank] = feature
            gathered = torch.cat(gathered, dim=0)
        return gathered

    all_image3d_features = _gather_feature(image3d_features, local_loss, gather_with_grad, rank, world_size)
    all_image_features = _gather_feature(image_features, local_loss, gather_with_grad, rank, world_size)
    all_text_features = _gather_feature(text_features, local_loss, gather_with_grad, rank, world_size)

    return all_image3d_features, all_image_features, all_text_features

def calc_clip_loss(feat_a, feat_b, all_a, all_b, gather_loss, local_loss, logit_scale, labels):
    if gather_loss:
        if local_loss:
            logits_a = logit_scale * feat_a @ all_b.T
            logits_b = logit_scale * feat_b @ all_a.T
        else:
            logits_a = logit_scale * all_a @ all_b.T
            logits_b = logits_a.T
    else:
        logits_a = logit_scale * feat_a @ feat_b.T
        logits_b = logit_scale * feat_b @ feat_a.T

    return (F.cross_entropy(logits_a, labels) + 
            F.cross_entropy(logits_b, labels)) / 2, (logits_a + logits_b) / 2.0
