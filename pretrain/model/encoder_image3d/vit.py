import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig
import math
from functools import partial
from dataclasses import dataclass
from transformers.utils import ModelOutput

def vit_load_config(
        config: PretrainedConfig
) -> PretrainedConfig:
    return PretrainedConfig(
        in_channels = config.image3d_in_channels,
        spatial_dims = config.image3d_spatial_dims,
        img_size = config.image3d_size,
        patch_size = config.image3d_patch_size,
        hidden_size = config.hidden_size,
        dropout_rate = config.dropout_rate,
        pos_embed = config.image3d_pos_embed,
        num_heads = config.image3d_num_heads,
        mlp_dim = config.image3d_mlp_dim,
        num_layers = config.image3d_num_layers
    )

from typing import Any, Optional, Tuple, Union

@dataclass
class ViTOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None

import functools
import operator

def build_sincos_position_embedding(grid_size, hidden_size, spatial_dims):
    if len(grid_size) != spatial_dims:
        raise ValueError(f"grid_size should have length equal to spatial_dims. Got {len(grid_size)} and {spatial_dims}.")

    position_embeddings_list = []
    seq_len = 1
    for i in range(spatial_dims):
        length = grid_size[i]
        seq_len = seq_len * length
        pe = torch.zeros(length, hidden_size)
        position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * (-torch.log(torch.tensor(10000.0)) / hidden_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        position_embeddings_list.append(pe)
    position_embeddings = torch.ones(seq_len, hidden_size)
    for ii in range(spatial_dims):
        position_embeddings = position_embeddings * position_embeddings_list[ii].repeat(seq_len // grid_size[ii], 1)
    return position_embeddings

class PatchEmbedding(nn.Module):
    def __init__(
            self,
            in_channels,
            img_size,
            patch_size,
            hidden_size,
            dropout_rate,
            spatial_dims,
            pos_embed_type="learnable",
            use_cls_token=False
    ):
        super().__init__()
        self.use_cls_token = use_cls_token
        self.spatial_dims = spatial_dims
        self.patch_size = patch_size
        self.img_size = img_size
        self.hidden_size = hidden_size
        self.pos_embed_type = pos_embed_type
        
        if spatial_dims == 2:
            self.projection = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)
        elif spatial_dims == 3:
            self.projection = nn.Conv3d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)
        else:
            raise ValueError("Unsupported spatial dimension. Please use 2D or 3D.")
        
        # Initialize position embedding
        if isinstance(img_size, int):
            img_size = (img_size, ) * spatial_dims
        if isinstance(patch_size, int):
            patch_size = (patch_size, ) * spatial_dims
        num_patches_per_dim = tuple(img_dim // patch_dim for img_dim, patch_dim in zip(img_size, patch_size))
        num_patches = functools.reduce(operator.mul, num_patches_per_dim)
        if pos_embed_type == "learnable":
            self.positional_embedding = nn.Parameter(torch.zeros(1, num_patches, hidden_size))
        elif pos_embed_type == "sincos":
            grid_size = []
            for in_size, pa_size in zip(img_size, patch_size):
                grid_size.append(in_size // pa_size)
            with torch.no_grad():
                pos_embeddings = build_sincos_position_embedding(grid_size, hidden_size, spatial_dims)
                self.positional_embedding = nn.Parameter(pos_embeddings.float(), requires_grad=False)
        else:
            self.positional_embedding = None
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        # x: (batch_size, in_channels, *img_size)
        batch_size = x.size(0)
        if self.spatial_dims == 2:
            # (batch_size, hidden_size, img_size // patch_size, img_size // patch_size)
            x = self.projection(x)
        elif self.spatial_dims == 3:
            # (batch_size, hidden_size, img_size // patch_size, img_size // patch_size, img_size // patch_size)
            x = self.projection(x)
        
        # Flatten patches and transpose
        if self.spatial_dims == 2:
            # (batch_size, img_size // patch_size ** 2, hidden_size)
            x = x.flatten(start_dim=2, end_dim=-1).transpose(1, 2)
        elif self.spatial_dims == 3:
            # (batch_size, img_size // patch_size ** 3, hidden_size)
            x = x.flatten(start_dim=2, end_dim=-1).transpose(1, 2)
        if self.pos_embed_type == "learnable":
            x = x + self.positional_embedding[:, :(x.size(1))]
        elif self.pos_embed_type == "sincos":
            x = x + self.positional_embedding[:, :(x.size(1))]
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)
        
        x = self.dropout(x)
        return x

import math
from torch import nn, Tensor

def generate_rope_mat(d, nhead):
    if d == 2:
        angles = torch.linspace(0, 2*math.pi, nhead+1)[:-1]
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        rot_mat = torch.stack([
            torch.stack([cos, -sin], dim=1),
            torch.stack([sin,  cos], dim=1)
        ], dim=1)
    elif d == 3:
        indices = torch.arange(nhead, dtype=torch.float32)
        phi = math.pi * (3.0 - math.sqrt(5.0))
        
        y = 1 - (indices / (nhead-1 if nhead>1 else 1)) * 2
        radius = torch.sqrt(1 - y**2)
        theta = phi * indices
        
        x = torch.cos(theta) * radius
        z = torch.sin(theta) * radius
        axis = torch.stack([x, y, z], dim=1)
        
        axis = axis / torch.norm(axis, dim=1, keepdim=True)
        
        angles = torch.linspace(0, 2*math.pi, nhead+1)[:-1]
        
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        
        K = torch.zeros(nhead, 3, 3)
        K[:, 0, 1] = -axis[:, 2]
        K[:, 0, 2] =  axis[:, 1]
        K[:, 1, 0] =  axis[:, 2]
        K[:, 1, 2] = -axis[:, 0]
        K[:, 2, 0] = -axis[:, 1]
        K[:, 2, 1] =  axis[:, 0]
        
        rot_mat = (torch.eye(3).unsqueeze(0) + 
                sin[:, None, None] * K + 
                (1 - cos[:, None, None]) * (K @ K))
    return rot_mat

class RotaryPositionEmbedding(nn.Module):
    def __init__(
            self,
            nhead: int,
            dim: int,
            spatial_dims: int,
            spatial_shape: list,
            option: str = "1d",
            requires_grad: bool = False,
            mag: float = 10000.
        ):
        super().__init__()
        self.dim = dim
        self.spatial_dims = spatial_dims
        self.spatial_shape = spatial_shape
        self.option = option
        self.avg_axis_dim = (dim - 1) // self.spatial_dims + 1
        if self.option == "1d":
            inv_freq = 1.0 / (mag ** (torch.arange(0, dim, 2).float() / dim))
            inv_freq = inv_freq.contiguous().clone()
            self.inv_freq = nn.Parameter(inv_freq, requires_grad=requires_grad)
            # self.register_buffer("inv_freq", inv_freq)
        elif self.option == "3d":
            inv_freqs = []
            for i in range(self.spatial_dims):
                inv_freq = 1.0 / (mag ** (torch.arange(0, dim, 2).float() / dim))
                inv_freqs.append(inv_freq)
            inv_freqs = torch.stack(inv_freqs).contiguous().clone()
            self.inv_freqs = nn.Parameter(inv_freqs, requires_grad=requires_grad)
            # self.register_buffer("inv_freqs", inv_freqs)
        elif self.option == "rot_axis":
            inv_freqs = []
            for i in range(self.spatial_dims):
                inv_freq = 1.0 / (mag ** (torch.arange(0, dim, 2).float() / dim))
                inv_freqs.append(inv_freq)
            inv_freqs = torch.stack(inv_freqs).contiguous().clone()
            self.inv_freqs = nn.Parameter(inv_freqs, requires_grad=requires_grad)
            self.register_buffer("rot_mat", generate_rope_mat(self.spatial_dims, nhead * (2**self.spatial_dims))[:nhead])

    def _rotate_half(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(self, x: Tensor):
        B, H, S, D = x.shape
        if self.option == "1d":
            t = torch.arange(S, device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
        elif self.option == "3d":
            grids = torch.meshgrid(
                [torch.arange(dim, device=x.device).type_as(self.inv_freqs) for dim in self.spatial_shape],
                indexing='ij'
            )
            ts = torch.stack([grid.reshape(-1) for grid in grids])
            embs = torch.einsum("si,sj-> sij", ts, self.inv_freqs)
            indices = torch.arange(D // 2, device=embs.device) % self.spatial_dims
            indices = indices.view(1, 1, -1)
            emb = torch.gather(embs, dim=0, index=indices.expand(1, S, D // 2)).squeeze(0)
            emb = torch.cat((emb, emb), dim=-1)
        elif self.option == "rot_axis":
            grids = torch.meshgrid(
                [torch.arange(dim, device=x.device).type_as(self.inv_freqs) for dim in self.spatial_shape],
                indexing='ij'
            )
            ts = [grid.reshape(-1) for grid in grids]
            points = torch.stack(ts).T.unsqueeze(0)
            rot_mat = self.rot_mat.unsqueeze(1)
            ts = rot_mat @ points.unsqueeze(-1)
            ts = ts.squeeze(-1)
            embs = torch.einsum("ijs,sk-> sijk", ts, self.inv_freqs)
            indices = torch.arange(D // 2, device=embs.device) % self.spatial_dims
            indices = indices.view(1, 1, 1, -1)
            emb = torch.gather(embs, dim=0, index=indices.expand(1, H, S, D // 2)).squeeze(0)
            emb = torch.cat((emb, emb), dim=-1)

        for _ in range(x.ndim - emb.ndim):
            emb = emb.unsqueeze(0)
        return x * emb.cos() + self._rotate_half(x) * emb.sin()

    def forward(self, q: Tensor, k: Tensor):
        q = self.apply_rotary_pos_emb(q)
        k = self.apply_rotary_pos_emb(k)
        return q, k

class CustomMultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, spatial_dims: int, spatial_shape: list, dropout=0.0, batch_first=True, option=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first
        self.option = option
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.scale = self.head_dim**-0.5
        if self.option is not None:
            self.rotary_pe = RotaryPositionEmbedding(num_heads, self.head_dim, spatial_dims, spatial_shape, option)

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        if not self.batch_first:
            x = x.transpose(0, 1)
        # [B, S, C]
        if attn_mask is not None:
            attn += attn_mask
        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        
        batch_size, seq_len, hidden_size = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]    # [B, H, S, D]
        if self.option is not None:
            q, k = self.rotary_pe(q, k)
        attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        out = self.proj(out)
        return out, attn

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(
            self,
            spatial_dims,
            spatial_shape,
            d_model,
            nhead,
            dim_feedforward=2048,
            dropout=0.1,
            rope_option = None,
            position_id = None
        ):
        super().__init__()
        self.self_attn = CustomMultiheadAttention(d_model, nhead, spatial_dims, spatial_shape, dropout=dropout, option=rope_option)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.position_id = position_id

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        orig_src = src
        if self.position_id is not None:
            position_id = self.position_id.to(src.device)
            src = src.gather(
                dim=1,
                index=position_id.unsqueeze(0).unsqueeze(-1).expand(-1, -1, src.size(-1))
            )
        src2, attn = self.self_attn(
            self.norm1(src),
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask
        )
        src = orig_src + self.dropout1(src2)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(src)))))
        src = src + self.dropout2(src2)
        return src, attn

class ViT(PreTrainedModel):
    """
    config:
    in_channels
    spatial_dims
    img_size
    patch_size
    hidden_size
    dropout_rate
    pos_embed
    num_heads
    mlp_dim
    num_layers
    """
    config_class = PretrainedConfig
    def __init__(self, config):
        super().__init__(config)
        self.patch_embedding = PatchEmbedding(
            in_channels=config.in_channels,
            img_size=config.img_size,
            patch_size=config.patch_size,
            hidden_size=config.hidden_size,
            dropout_rate=config.dropout_rate,
            spatial_dims=config.spatial_dims,
            pos_embed_type=config.pos_embed
        )
        spatial_shape = [img_size // patch_size for img_size, patch_size in zip(config.img_size, config.patch_size)]
        seq_len = math.prod(spatial_shape)
        if config.pos_embed == "rope":
            self.encoder = nn.ModuleList([
                CustomTransformerEncoderLayer(
                    config.spatial_dims,
                    spatial_shape,
                    d_model=config.hidden_size,
                    nhead=config.num_heads,
                    dim_feedforward=config.mlp_dim,
                    dropout=config.dropout_rate,
                    rope_option="rot_axis"
                ) for _ in range(config.num_layers)
            ])
        else:
            self.encoder = nn.ModuleList([
                CustomTransformerEncoderLayer(
                    config.spatial_dims,
                    spatial_shape,
                    d_model=config.hidden_size,
                    nhead=config.num_heads,
                    dim_feedforward=config.mlp_dim,
                    dropout=config.dropout_rate
                ) for _ in range(config.num_layers)
            ])
        self.norm = nn.LayerNorm(config.hidden_size)
    
    def forward(self, x):
        # x: (batch_size, num_channels, *img_size)
        x = self.patch_embedding(x)
        # (batch_size, img_size // patch_size ** 3, hidden_size)
        hidden_states = []
        all_attentions = []
        for layer in self.encoder:
            x, attn = layer(x)
            hidden_states.append(x)
            all_attentions.append(attn)
        x = self.norm(x)
        return ViTOutput(x, hidden_states, all_attentions)
    

import monai.transforms as mtf
import numpy as np
class Image3DProcessor:
    def __init__(self):
        self.mean = 55.6982188356434
        self.std = 66.1943479570918

        self.transform_train = mtf.Compose(
            [
                mtf.CropForeground(),
                mtf.Resize(spatial_size=[32, 256, 256], mode="bilinear"),
                mtf.RandRotate90(prob=0.5, spatial_axes=(1, 2)),
                mtf.RandFlip(prob=0.10, spatial_axis=0),
                mtf.RandFlip(prob=0.10, spatial_axis=1),
                mtf.RandFlip(prob=0.10, spatial_axis=2),
                mtf.RandScaleIntensity(factors=0.1, prob=0.5),
                mtf.RandShiftIntensity(offsets=0.1, prob=0.5),
                mtf.ToTensor(dtype=torch.float),
            ]
        )
        self.transform_val = mtf.Compose(
            [
                mtf.CropForeground(),
                mtf.Resize(spatial_size=[32, 256, 256], mode="bilinear"),
                mtf.ToTensor(dtype=torch.float),
            ]
        )

    def __call__(self, image3d, mode):
        image3d = (image3d - self.mean) / self.std
        image3d = image3d[np.newaxis, ...]

        if mode == "train":
            image3d = self.transform_train(image3d)
        else:
            image3d = self.transform_val(image3d)
        return image3d
    
import torch.nn as nn
class EncoderModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.cache_dir_hf = config.cache_dir_hf
        self.config = None
        self.processor = None
        self.encoder = None

    def forward(self, x, select_layer, select_feature):
        features = self.encoder(x, output_hidden_states=True)
        features = features.hidden_states[select_layer]

        if select_feature == "patch":
            features = features[:, 1:]
        elif select_feature == "cls_patch":
            features = features

        return features
    
class MedMVisionModel(EncoderModel):
    def __init__(self, config):
        super().__init__(config)

        self.config = config.encoder_image3d_config
        self.processor = Image3DProcessor()
        self.encoder = ViT.from_pretrained(
            config.encoder_image3d_name_or_path,
            cache_dir=config.cache_dir_hf,
            trust_remote_code=True,
        )
        self.encoder.requires_grad_(False)

    def forward(self, x, select_layer, select_feature):
        features = self.encoder(x).hidden_states
        features = features[select_layer]

        if select_feature == "patch":
            features = features[:, 1:]
        elif select_feature == "cls_patch":
            features = features

        return features