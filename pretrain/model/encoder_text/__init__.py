from transformers import BertModel, BertTokenizer, AutoModel, AutoTokenizer
from transformers import CLIPTextModel, CLIPProcessor, SiglipTextModel, SiglipTokenizer
# import open_clip

_TEXT_ENCODER = {
    "bert": (BertModel, BertTokenizer),
    "auto": (AutoModel, AutoTokenizer),
    "clip": (CLIPTextModel, AutoTokenizer),
    "siglip": (SiglipTextModel, SiglipTokenizer)
}