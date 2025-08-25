from transformers import PretrainedConfig
from pretrain.model.encoder_image import _IMAGE_ENCODER
from pretrain.model.encoder_image3d import _IMAGE3D_ENCODER
from pretrain.model.encoder_text import _TEXT_ENCODER
from types import SimpleNamespace
from typing import Optional, Tuple, Type, Dict, Any
from transformers import PretrainedConfig

class CLIP_Config(PretrainedConfig):
    model_type = "medm-pretrain"
    
    def __init__(
        self,
        args=None,
        **kwargs
    ):
        super().__init__(**kwargs)
        if args is not None:
            self.hidden_size = args.hidden_size
            self.dropout_rate = args.dropout_rate
            self.gather_loss = args.gather_loss
            self.local_loss = args.local_loss
            
            self.image3d_model = args.image3d_model
            self.freeze_vision3d = args.freeze_vision3d
            self.image3d_from_pretrained = args.image3d_from_pretrained
            self.image3d_model_name_or_path = args.image3d_model_name_or_path
            self.image3d_in_channels = args.image3d_in_channels
            self.image3d_spatial_dims = args.image3d_spatial_dims
            self.image3d_size = args.image3d_size
            if isinstance(self.image3d_size, int):
                self.image3d_size = (self.image3d_size, ) * self.image3d_spatial_dims
            self.image3d_patch_size = args.image3d_patch_size
            if isinstance(self.image3d_patch_size, int):
                self.image3d_patch_size = (self.image3d_patch_size, ) * self.image3d_spatial_dims
            self.image3d_pos_embed = args.image3d_pos_embed
            self.image3d_num_heads = args.image3d_num_heads
            self.image3d_mlp_dim = args.image3d_mlp_dim
            self.image3d_num_layers = args.image3d_num_layers
            self.image3d_hidden_size = args.image3d_hidden_size
            
            self._image = args._image
            self.image_model = args.image_model
            self.freeze_vision = args.freeze_vision
            self.image_model_name_or_path = args.image_model_name_or_path
            self.image_hidden_size = args.image_hidden_size
            self.image_in_channels = args.image_in_channels
            self.image_spatial_dims = 2
            self.image_size = args.image_size
            self.image_patch_size = args.image_patch_size
            self.hidden_size = args.image_hidden_size
            self.image_pos_embed = args.image_pos_embed
            self.image_num_heads = args.image_num_heads
            self.image_mlp_dim = args.image_mlp_dim
            self.image_num_layers = args.image_num_layers
            
            self.text_model = args.text_model
            self.freeze_text = args.freeze_text
            self.language_model_name_or_path = args.language_model_name_or_path
            self.text_hidden_size = args.text_hidden_size
            
            self.cls_hidden_size = args.cls_hidden_size
            self.cls_dropout = args.cls_dropout
            self.num_labels = args.num_labels

    def prepare_image3d_model(self) -> Tuple[Type, ...]:
        """获取3D图像编码器配置""" 
        return self._get_encoder(
            encoder_type="3d_image",
            registry=_IMAGE3D_ENCODER,
            model_name=self.image3d_model
        )

    def prepare_image_model(self) -> Tuple[Type, ...]:
        """获取2D图像编码器配置"""
        return self._get_encoder(
            encoder_type="image",
            registry=_IMAGE_ENCODER,
            model_name=self.image_model
        )

    def prepare_text_model(self) -> Tuple[Type, ...]:
        """获取文本编码器配置"""
        return self._get_encoder(
            encoder_type="text",
            registry=_TEXT_ENCODER,
            model_name=self.text_model
        )

    def _get_encoder(
        self,
        encoder_type: str,
        registry: Dict[str, Any],
        model_name: str
    ) -> Tuple[Type, ...]:
        """通用编码器配置获取方法"""
        if model_name not in registry:
            raise ValueError(
                f"unregistered in {encoder_type}: {model_name}. "
                f"available: {list(registry.keys())}"
            )
        return registry[model_name]