from pretrain.model.configuration_clip import CLIP_Config
from pretrain.model.modeling_clip import CLIP
from transformers import AutoModel
import torch
import os

pretrained_model = "./output/CLIP2dsiglip-1012"
config = CLIP_Config.from_pretrained(pretrained_model)
model = CLIP(config)
dict_path = os.path.join(pretrained_model, 'model_params.bin')
state_dict = torch.load(dict_path, map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.vision_encoder3d.save_pretrained("./output/CLIP2dsiglip-1012-vision")
print("ok")
# pretrained_model = "./output/CLIP-2000-vision"
# model = ViT.from_pretrained(pretrained_model)