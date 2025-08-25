import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from transformers import PreTrainedModel, AutoModel, AutoConfig
from transformers.modeling_outputs import BaseModelOutputWithPooling
from typing import Optional, Tuple, Type, Dict, Any
from dataclasses import dataclass
from pretrain.model.configuration_clip import CLIP_Config

class CLSModel(PreTrainedModel):
    config_class = CLIP_Config
    
    def __init__(self, config):
        super().__init__(config)
        image3d_load_config, IMAGE3D_MODEL_TYPE = config.prepare_image3d_model()
        
        if config.image3d_model_name_or_path is not None:
            self.vision_encoder3d = IMAGE3D_MODEL_TYPE.from_pretrained(config.image3d_model_name_or_path)
        else:
            image3d_config = image3d_load_config(config)
            self.vision_encoder3d = IMAGE3D_MODEL_TYPE(image3d_config)
        
        self.mm_vision3d_proj = nn.Linear(config.image3d_hidden_size, config.hidden_size)
        
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.cls_hidden_size),
            nn.ReLU(),
            nn.Dropout(config.cls_dropout),
            nn.Linear(config.cls_hidden_size, config.num_labels)
        )
        
        self._init_weights(self.classifier)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(
        self,
        image3d: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        image3d_features = self.vision_encoder3d(image3d).last_hidden_state.mean(dim=1)
        image3d_features = self.mm_vision3d_proj(image3d_features)
        logits = self.classifier(image3d_features)
        loss_fct = nn.BCEWithLogitsLoss()
        loss = loss_fct(logits, labels.float())
        
        if return_dict:
            return {
                "loss": loss,
                "logits": logits,
                "hidden_states": image3d_features,
            }
        else:
            return (loss, logits) if loss is not None else logits