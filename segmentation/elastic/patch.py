"""Install elastic forwards into a built mmseg EncoderDecoder (in place)."""
from .context import full_config, set_subnet
from .decoder import patch_decoder_heads
from .swin import patch_swin_backbone

__all__ = ["apply_elastic"]


def apply_elastic(model, ecfg=None):
    """Patch ``model`` in place; safe to call once. Returns metadata dict.

    ``ecfg`` is accepted for call-site symmetry with the training/eval entry
    points but is not needed by the in-place forwards.
    """
    if getattr(model, '_elastic_applied', False):
        return model._elastic_meta

    backbone = model.backbone
    if type(backbone).__name__ != 'SwinTransformer':
        raise TypeError(
            f'apply_elastic expects an mmseg SwinTransformer backbone, got '
            f'{type(backbone).__name__}')

    meta = {'backbone': patch_swin_backbone(backbone)}
    meta.update(patch_decoder_heads(model))

    model._elastic_applied = True
    model._elastic_meta = meta
    set_subnet(full_config())
    return meta
