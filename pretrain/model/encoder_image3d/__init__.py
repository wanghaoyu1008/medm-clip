from pretrain.model.encoder_image3d.vit import vit_load_config, ViT

_IMAGE3D_ENCODER = {
    "vit": (vit_load_config, ViT),
}