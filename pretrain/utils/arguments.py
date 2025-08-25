import os
import random
from dataclasses import dataclass, field
from typing import Optional
import transformers
import numpy as np
import torch
from transformers import set_seed as hf_set_seed

@dataclass
class ModelArguments:
    pretrained_model: str = field(default=None)

    gather_loss: bool = field(default=True, metadata={"help": "Gather all distributed batch data of multiple GPUs and calculate contrastive loss together."})
    local_loss: bool = field(default=False)
    hidden_size: int = field(default=768)
    dropout_rate: float = field(default=0.0)

    image3d_model: str = field(default="vit")
    freeze_vision3d: bool = field(default=False)
    image3d_from_pretrained: bool = field(default=False)
    image3d_model_name_or_path: str = field(default=None)
    image3d_in_channels: int = field(default=1)
    image3d_size: tuple = field(default=(32, 256, 256), metadata={"type": lambda x: tuple(map(int, x.split(',')))})
    image3d_patch_size: tuple = field(default=(4, 16, 16), metadata={"type": lambda x: tuple(map(int, x.split(',')))})

    image3d_mlp_dim: int = field(default=3072)
    image3d_num_layers: int = field(default=12)
    image3d_num_heads: int = field(default=12)
    image3d_pos_embed: str = field(default="perceptron")
    image3d_spatial_dims: int = field(default=3)
    image3d_hidden_size: int = field(default=768)
    
    freeze_text: bool = field(default=False)
    max_text_len: int = field(default=128)
    vocab_size: int = field(default=30522)
    text_model: str = field(default="bert")
    language_model_name_or_path: str = field(default="./pretrained_model/bert_base_uncased/")
    text_hidden_size: int = field(default=768)

    _image: bool = field(default=False)
    freeze_vision: bool = field(default=False)
    image_model: str = field(default=None)
    image_model_name_or_path: str = field(default=None)
    image_hidden_size: int = field(default=768)
    image_in_channels: int = field(default=3)
    image_size: int = field(default=224)
    image_patch_size: int = field(default=14)
    image_pos_embed: str = field(default="perceptron")
    image_num_heads: int = field(default=12)
    image_mlp_dim: int = field(default=3072)
    image_num_layers: int = field(default=12)

    _class: bool = field(default=False)
    cls_hidden_size: int = field(default=512)
    cls_dropout: float = field(default=0.1)
    num_labels: int = field(default=18)

@dataclass
class DataArguments:
    data_root: str = field(default="./Data/data", metadata={"help": "Root directory for all data."})
    # caption data
    cap_data_path: str = field(default="./Data/data/M3D_Cap_npy/M3D_Cap.json", metadata={"help": "Path to caption data."})
    cls_data_path: str = field(default="./Data/data/")
    dataset: str = field(default="ctrate")
    max_length: int = field(default=512)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)

    ddp_backend: str = "nccl"
    ddp_find_unused_parameters: bool = False

    # config in bash file
    bf16: bool = True
    output_dir: str = "./output/CLIP"
    num_train_epochs: int = 100
    per_device_train_batch_size: int = 32 #32
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    evaluation_strategy: str = "steps"
    eval_accumulation_steps: int = 1
    eval_steps: float = 0.04 # 0.04
    save_strategy: str = "steps"
    save_steps: int = 1000
    save_total_limit: int = 1
    learning_rate: float = 1e-4 #1e-4
    weight_decay: float = 0.1
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: float = 0.001 # 0.001
    gradient_checkpointing: bool = False # train fast
    dataloader_pin_memory: bool = True # fast
    dataloader_num_workers: int = 8
    report_to: str = "tensorboard"
    resume_from_checkpoint: str = None

def set_seed(seed=42):
    """
    Sets the seed for generating random numbers to ensure reproducibility.

    Arguments:
        seed (int): The seed value to set.
    """

    # Set Python built-in random seed
    random.seed(seed)
    # Set numpy seed
    np.random.seed(seed)
    # Set PyTorch seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For GPU
    torch.backends.cudnn.deterministic = True  # Ensures deterministic behavior
    torch.backends.cudnn.benchmark = False  # Disables the auto-tuner for convolution algorithms, enabling deterministic results

    # Set random seed for OS-level operations (affects multiprocessing, etc.)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # If using other libraries like Hugging Face transformers, set seeds accordingly
    hf_set_seed(seed)
    print(f"Random seed set to {seed} for all libraries.")