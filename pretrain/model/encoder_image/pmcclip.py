import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig, AutoConfig
from pretrain.other_models.pmc_clip.model.blocks import ResNet, ModifiedResNet
from pretrain.other_models.pmc_clip.model.config import CLIPVisionCfg, CLIPTextCfg

class PMCCLIPModel(nn.Module):
    def __init__(self):
        super().__init__()
        model_config = AutoConfig.from_pretrained("/home/wanghy/proj/GenMed-Pretrain/pretrain/other_models/pmc_clip/model_configs/RN50_fusion4.json")
        image_config = CLIPVisionCfg(**model_config.vision_cfg)
        vision_heads = image_config.width * 32 // image_config.head_width
        self.encoder = ModifiedResNet(layers = image_config.layers, output_dim = model_config.embed_dim, heads = vision_heads)

    def forward(self, x):
        features = self.encoder(x)
        return features["image_features"]
    
    @classmethod
    def from_pretrained(cls, path, stict =True, **kwargs):
        model = cls()
        dict_path = "/ssd/wanghy/pretrained/PMC-CLIP/image_encoder(resnet50).pth"
        state_dict = torch.load(dict_path, map_location=torch.device('cpu'))
        model.encoder.load_state_dict(state_dict)
        return model