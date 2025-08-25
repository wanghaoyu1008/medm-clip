import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from transformers import PreTrainedModel, AutoModel, AutoConfig, CLIPImageProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling
from pretrain.utils.utils import gather_features, calc_clip_loss
from pretrain.utils.utils import reshape_image
from pretrain.model.configuration_clip import CLIP_Config

from typing import Optional, Tuple, Type, Dict, Any
from dataclasses import dataclass
from transformers.utils import ModelOutput

@dataclass
class CLIPModelOutput(ModelOutput):
    loss: torch.FloatTensor = None
    logits: torch.FloatTensor = None
    vision3d_output: ModelOutput = None
    language_output: ModelOutput = None

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiheadAttentionPooling(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        """
        Args:
            embed_dim: Input feature dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.query = nn.Parameter(torch.Tensor(1, 1, embed_dim))
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_normal_(self.query)
        
    def forward(self, x, key_padding_mask=None, return_attn=False):
        """
        Args:
            x:  (seq_len, batch_size, embed_dim)
            key_padding_mask:  (batch_size, seq_len)
            return_attn: bool
        Returns:
            pooled:  (batch_size, embed_dim)
        """
        batch_size = x.size(1)
        query = self.query.expand(1, batch_size, self.embed_dim)  # (1, batch_size, embed_dim)
        
        attn_output, attn_weights = self.attn(
            query=query,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            need_weights=True
        )
        pooled = self.norm(attn_output.squeeze(0))  # (batch_size, embed_dim)
        return (pooled, attn_weights) if return_attn else pooled

class CLIP(PreTrainedModel):
    config_class = CLIP_Config
    
    def __init__(self, config):
        super().__init__(config)
        image3d_load_config, IMAGE3D_MODEL_TYPE = config.prepare_image3d_model()
        if config.image3d_model_name_or_path is not None:
            self.vision_encoder3d = IMAGE3D_MODEL_TYPE.from_pretrained(config.image3d_model_name_or_path)
        else:
            image3d_config = image3d_load_config(config)
            self.vision_encoder3d = IMAGE3D_MODEL_TYPE(image3d_config)
        self.attn_pool = MultiheadAttentionPooling(
            embed_dim=config.image3d_hidden_size,
            num_heads=config.image3d_num_heads
        )
        self.mm_vision3d_proj = nn.Linear(config.image3d_hidden_size, config.hidden_size)

        TEXT_MODEL_TYPE, TOKENIZER_TYPE = config.prepare_text_model()
        self.tokenizer = TOKENIZER_TYPE.from_pretrained(config.language_model_name_or_path)
        self.text_encoder = TEXT_MODEL_TYPE.from_pretrained(config.language_model_name_or_path)
        self.mm_language_proj = nn.Linear(config.text_hidden_size, config.hidden_size)
        
        self._image = config._image
        if config._image:
            self.image_model = config.image_model
            image_load_config, IMAGE_MODEL_TYPE = config.prepare_image_model()
            self.vision_encoder = IMAGE_MODEL_TYPE.from_pretrained(config.image_model_name_or_path)
            if config.freeze_vision:
                for param in self.vision_encoder.parameters():
                    param.requires_grad_(False)
                self.vision_encoder.eval()
            self.mm_vision_proj = nn.Linear(config.image_hidden_size, config.hidden_size)
        

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.gather_loss = config.gather_loss
        self.local_loss = config.local_loss
        self.hidden_size = config.hidden_size
        self.size = config.image3d_size
        self.patch_size = config.image3d_patch_size

    def forward(
        self,
        images3d,
        input_ids=None,
        attention_mask=None,
        labels=None,
        slice_num=4,
        **kwargs
    ):
        if self._image:
            b, c, f, h, w = images3d.shape
            seq2d_len = ((self.size[1] // self.patch_size[1])
                          * (self.size[2] // self.patch_size[2]))
            hp = self.size[0] // self.patch_size[0]
            interval = (hp - 1) / (slice_num - 1)
            indices = [int(i * interval) for i in range(slice_num)]
            seq_indices = torch.tensor([(item+1)*seq2d_len for item in indices])
            slice_indices = torch.tensor([item*self.patch_size[0]+torch.randint(0, self.patch_size[0], (1,)).item() for item in indices])

        vision3d_output = self.vision_encoder3d(images3d)
        image3d_features = vision3d_output.last_hidden_state
        if self._image:
            slices_features = F.normalize(image3d_features[:, seq_indices], dim=-1)
            slices_features = slices_features.view(b, slice_num, -1, self.hidden_size).mean(dim=2)
            slices_features = F.normalize(slices_features, dim=-1)
        else:
            slices_features = None
        pooled_image3d, attn_weights = self.attn_pool(
            image3d_features.permute(1, 0, 2),  # (seq_len, batch, dim)
            return_attn=True
        )
        image3d_features = self.mm_vision3d_proj(pooled_image3d)
        image3d_features = F.normalize(image3d_features, dim=-1)

        language_output = self.text_encoder(input_ids, attention_mask)
        text_features = language_output.last_hidden_state
        text_features = text_features[:, 0]
        text_features = self.mm_language_proj(text_features)
        text_features = F.normalize(text_features, dim=-1)
        
        if self._image:
            slices = images3d.squeeze()[:, slice_indices, :, :]  # B x s x H x W
            slices = slices.permute(0, 1, 2, 3).reshape(-1, h, w)  # (B*s) x H x W
            slices = reshape_image(slices)  # (B*s) x 3 x 224 x 224
            image_features = self.vision_encoder(slices)  # (B*s) x hidden_size
            if isinstance(image_features, BaseModelOutputWithPooling):
                image_features = image_features.pooler_output
            image_features = image_features.view(b, -1, self.hidden_size)
            slices_features2d = F.normalize(image_features, dim=-1).detach()
            slices_features2d = slices_features2d.view(b, slice_num, -1, self.hidden_size)
            slices_features2d = slices_features2d.mean(dim=2)
            slices_features2d = F.normalize(slices_features2d, dim=-1)
            image_features = image_features.mean(dim=1)  # B x hidden_size
            image_features = self.mm_vision_proj(image_features)
            image_features = F.normalize(image_features, dim=-1)
        else:
            image_features = None
        
        all_image3d_features, all_image_features, all_text_features = (
            gather_features(image3d_features, image_features, text_features)
            if self.gather_loss
            else (None, None, None)
        )
        if self._image:
            all_slices_features_list = []
            all_slices_features2d_list = []
            for i in range(slice_num):
                all_slices_features, all_slices_features2d, _ = (
                    gather_features(slices_features[:, i], slices_features2d[:, i], None)
                    if self.gather_loss
                    else (None, None, None)
                )
                all_slices_features_list.append(all_slices_features)
                all_slices_features2d_list.append(all_slices_features2d)
        
        calc_loss = partial(
            calc_clip_loss,
            gather_loss = self.gather_loss,
            local_loss = self.local_loss,
            logit_scale = self.logit_scale,
            labels = labels
        )
        
        if self._image:
            loss_i = 0
            for i in range(slice_num):
                loss, _ = calc_loss(slices_features[:, i], slices_features2d[:, i].detach(), all_slices_features_list[i], all_slices_features2d_list[i].detach())
                loss_i = loss_i + loss
            loss_i = loss_i / slice_num
            loss_2d, _ = calc_loss(text_features, image_features, all_text_features, all_image_features)
            loss_3d, logits = calc_loss(image3d_features, text_features, all_image3d_features, all_text_features)
            return CLIPModelOutput(
                loss=loss_3d*0.7+loss_2d*0.1+loss_i*0.3,
                loss_3d=loss_3d,
                loss_2d=loss_2d,
                loss_i=loss_i,
                logits=logits,
                vision3d_output=vision3d_output,
                language_output=language_output,
            )
        else:
            loss, logits = calc_loss(image3d_features, text_features, all_image3d_features, all_text_features)
            return CLIPModelOutput(
                loss=loss,
                logits=logits,
                vision3d_output=vision3d_output,
                language_output=language_output,
            )

# AutoConfig.register("medm-pretrain", CLIP_Config)
# AutoModel.register(CLIP_Config, CLIP)