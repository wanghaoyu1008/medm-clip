from transformers import CLIPVisionModel, PretrainedConfig

def biomed_load_config(
        config: PretrainedConfig
) -> PretrainedConfig:
    return PretrainedConfig(
        in_channels = config.image_in_channels,
        spatial_dims = config.image_spatial_dims,
        img_size = config.image_size,
        patch_size = config.image_patch_size,
        hidden_size = config.hidden_size,
        dropout_rate = config.dropout_rate,
        pos_embed = config.image_pos_embed,
        num_heads = config.image_num_heads,
        mlp_dim = config.image_mlp_dim,
        num_layers = config.image_num_layers
    )
