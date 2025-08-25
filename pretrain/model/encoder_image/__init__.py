from transformers import CLIPVisionModel, SiglipVisionModel
from pretrain.model.encoder_image.biomed import CLIPVisionModel as BiomedCLIPModel
from pretrain.model.encoder_image.pmcclip import PMCCLIPModel

_IMAGE_ENCODER = {
    "biomed": (lambda x: x, BiomedCLIPModel),
    "clip": (lambda x: x, CLIPVisionModel),
    "siglip": (lambda x: x, SiglipVisionModel),
    "pmcclip": (lambda x: x, PMCCLIPModel),
}