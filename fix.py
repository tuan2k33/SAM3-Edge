"""The imgsz != 1008 fixes of SAM3, all in one place (research/NOTES.md sections 7 and 10). Importing this module applies the two decoder box patches;
apply_vit sets the ViT window and RoPE positions for a grid. set_fix(True) (the default) = the 4 fixes, set_fix(False) = stock SAM3.

    BOX_SIZE_FIX  w, h of each query's reference box given in cells / 72 (the grid patch is switched by set_fix)
    VIT_WINDOW    auto (the trained 24-window stretched over the grid), 24 (stock, padded), global or N: see resolve_window
    GLOBAL_ROPE   RoPE step of the global layers: one (one position per patch), interp (stock, squeezed into the trained span) or third
"""
import torch

from transformers.models.sam3.modeling_sam3 import Sam3DetrDecoder, Sam3SinePositionEmbedding, Sam3ViTRotaryEmbedding


_TRAIN_GRID = 72
BOX_SIZE_FIX = True
VIT_WINDOW = "auto"
GLOBAL_ROPE = "one"
_TRAIN_WINDOW = 24


def resolve_window(choice, H):
    """VIT_WINDOW for a grid of H x H patches: auto (n = max(1, H // 24) windows per side of max(24, ceil(H / n)): the trained 24-window,
    stretched instead of padded), 24 (stock: always 24, the grid padded to a multiple of 24), global (one window = H) or N (research/NOTES.md section 10)."""
    if choice == "global": return H
    if choice == "auto":
        n = max(1, H // _TRAIN_WINDOW)
        return max(_TRAIN_WINDOW, -(-H // n))
    return int(choice)


def _grid_positions(n, step):
    hh, ww = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return torch.stack([ww.flatten(), hh.flatten()], dim=-1) * step


def _get_coords_denom_fix(self, height, width, dtype, device):
    coords_h = (torch.arange(0, height, device=device, dtype=torch.float32) / (height - 1) * (_TRAIN_GRID - 1) / _TRAIN_GRID).to(dtype)
    coords_w = (torch.arange(0, width, device=device, dtype=torch.float32) / (width - 1) * (_TRAIN_GRID - 1) / _TRAIN_GRID).to(dtype)
    return coords_h, coords_w


_decoder_forward, _encode_boxes, _stock_get_coords = Sam3DetrDecoder.forward, Sam3SinePositionEmbedding.encode_boxes, Sam3DetrDecoder._get_coords


def _decoder_forward_size_fix(self, *args, **kwargs):
    shapes = kwargs.get("spatial_shapes")
    self.position_encoding.cells = (int(shapes[0, 0]), int(shapes[0, 1])) if BOX_SIZE_FIX and shapes is not None else None
    return _decoder_forward(self, *args, **kwargs)


def _encode_boxes_in_cells(self, boxes):
    cells = getattr(self, "cells", None)
    if cells:
        boxes = boxes * boxes.new_tensor([1.0, 1.0, cells[1] / _TRAIN_GRID, cells[0] / _TRAIN_GRID])
    return _encode_boxes(self, boxes)


Sam3DetrDecoder._get_coords = _get_coords_denom_fix
Sam3DetrDecoder.forward = _decoder_forward_size_fix
Sam3SinePositionEmbedding.encode_boxes = _encode_boxes_in_cells


def set_fix(on):
    global BOX_SIZE_FIX, VIT_WINDOW, GLOBAL_ROPE
    BOX_SIZE_FIX, VIT_WINDOW, GLOBAL_ROPE = (True, "auto", "one") if on else (False, "24", "interp")
    Sam3DetrDecoder._get_coords = _get_coords_denom_fix if on else _stock_get_coords


def apply_vit(backbone, Hp, Wp, device):
    """Window size and RoPE positions of every ViT layer for a grid of Hp x Wp patches, by VIT_WINDOW and GLOBAL_ROPE. With VIT_WINDOW = 24 the
    windowed layers are left as they are."""
    win = resolve_window(VIT_WINDOW, Hp)
    glob = set(getattr(backbone.config, "global_attn_indexes", ()))
    for i, layer in enumerate(backbone.layers):
        if VIT_WINDOW == str(_TRAIN_WINDOW) or i in glob or not hasattr(layer, "position_ids"):
            continue
        layer.window_size = win
        layer.position_ids = _grid_positions(win, 1).to(device)

    for layer in backbone.layers:
        if getattr(layer, "window_size", 0) != 0:
            continue
        cfg = getattr(layer, "config", backbone.config)
        scale = {"interp": cfg.window_size / Hp, "third": 1 / 3, "one": 1}[GLOBAL_ROPE]
        if hasattr(layer, "position_ids"):
            hh, ww = torch.meshgrid(torch.arange(Hp), torch.arange(Wp), indexing="ij")
            pos = torch.stack([ww.flatten(), hh.flatten()], dim=-1) * scale
            layer.position_ids = pos.to(device)
        else:
            layer.rotary_emb = Sam3ViTRotaryEmbedding(
                cfg, end_x=Hp, end_y=Wp, scale=scale
            ).to(device)
