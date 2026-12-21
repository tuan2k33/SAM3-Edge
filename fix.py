"""The imgsz != 1008 fixes of SAM3, all in one place (research/NOTES.md sections 1 and 2). Importing this module applies the two decoder box patches;
apply_vit sets the ViT window and RoPE positions for a grid. set_fix(True) (the default) = the 4 fixes, set_fix(False) = stock SAM3.

    BOX_SIZE_FIX  w, h of each query's reference box given in cells / 72 (the grid patch is switched by set_fix)
    RPB_CELLS     research only, default False: the RPB deltas (grid - box edge) given in cells / 72 (x H/72) before the log encoding
    BOX_XY_CELLS  research only, default False: the size patch also scales the box centre (x, y x H/72, the query in the 72 frame)
    GRID_FRAME    research only, default None: the RPB grid is arange(H) / GRID_FRAME (the cells placed in a GRID_FRAME-cell frame)
    SIZE_GRID     research only, default None: the grid the size patch assumes instead of the real one (mis-states the size, research/NOTES.md section 2)
    VIT_WINDOW    auto (the trained 24-window stretched over the grid), 24 (stock, padded), global or N: see resolve_window
    GLOBAL_ROPE   RoPE step of the global layers: interp (stock: the grid squeezed into the trained 0..24 span, the default), one (one position per patch); research: third, quarter, off (all 0)
    WIN_ROPE_SCALE research only, default None: the windowed layers get positions 0..w-1 times this (research/rope)
    ROPE_ASPECT   non-square grids: iso (the global layers' interp step 24/min(Hp, Wp) on both axes, patches stay square, the default) or axis
                  (24/Hp down, 24/Wp across: both axes squeezed into the trained 0..24 span); the same at Hp = Wp
    WIN_ROPE_LAYERS research only, default None: the layer indexes WIN_ROPE_SCALE applies to (None: all windowed layers)
"""
import math

import torch

from transformers.models.sam3.modeling_sam3 import Sam3DetrDecoder, Sam3SinePositionEmbedding, Sam3ViTRotaryEmbedding, box_cxcywh_to_xyxy


_TRAIN_GRID = 72
BOX_SIZE_FIX = True
SIZE_GRID = None
RPB_CELLS = False
BOX_XY_CELLS = False
GRID_FRAME = None
VIT_WINDOW = "auto"
GLOBAL_ROPE = "interp"
WIN_ROPE_SCALE = None
WIN_ROPE_LAYERS = None
ROPE_ASPECT = "iso"
_TRAIN_WINDOW = 24


def resolve_window(choice, H):
    """VIT_WINDOW for a grid of H x H patches: auto (n = max(1, H // 24) windows per side of max(24, ceil(H / n)): the trained 24-window,
    stretched instead of padded), 24 (stock: always 24, the grid padded to a multiple of 24), global (one window = H) or N (research/NOTES.md section 1)."""
    if choice == "global": return H
    if choice == "auto":
        n = max(1, H // _TRAIN_WINDOW)
        return max(_TRAIN_WINDOW, -(-H // n))
    return int(choice)


def _grid_positions(n, step):
    hh, ww = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return torch.stack([ww.flatten(), hh.flatten()], dim=-1) * step


def _get_coords_denom_fix(self, height, width, dtype, device):
    if GRID_FRAME:
        return tuple((torch.arange(0, n, device=device, dtype=torch.float32) / GRID_FRAME).to(dtype) for n in (height, width))
    coords_h = (torch.arange(0, height, device=device, dtype=torch.float32) / (height - 1) * (_TRAIN_GRID - 1) / _TRAIN_GRID).to(dtype)
    coords_w = (torch.arange(0, width, device=device, dtype=torch.float32) / (width - 1) * (_TRAIN_GRID - 1) / _TRAIN_GRID).to(dtype)
    return coords_h, coords_w


_decoder_forward, _encode_boxes, _stock_get_coords = Sam3DetrDecoder.forward, Sam3SinePositionEmbedding.encode_boxes, Sam3DetrDecoder._get_coords
_stock_rpb = Sam3DetrDecoder._get_rpb_matrix


def _decoder_forward_size_fix(self, *args, **kwargs):
    shapes = kwargs.get("spatial_shapes")
    cells = (SIZE_GRID, SIZE_GRID) if SIZE_GRID else (int(shapes[0, 0]), int(shapes[0, 1])) if shapes is not None else None
    self.position_encoding.cells = cells if BOX_SIZE_FIX else None
    return _decoder_forward(self, *args, **kwargs)


def _encode_boxes_in_cells(self, boxes):
    cells = getattr(self, "cells", None)
    if cells:
        sx, sy = (cells[1] / _TRAIN_GRID, cells[0] / _TRAIN_GRID) if BOX_XY_CELLS else (1.0, 1.0)
        boxes = boxes * boxes.new_tensor([sx, sy, cells[1] / _TRAIN_GRID, cells[0] / _TRAIN_GRID])
    return _encode_boxes(self, boxes)


def _rpb_in_cells(self, reference_boxes, spatial_shape):
    if not RPB_CELLS:
        return _stock_rpb(self, reference_boxes, spatial_shape)
    height, width = spatial_shape
    boxes_xyxy = box_cxcywh_to_xyxy(reference_boxes)
    batch_size, num_queries, _ = boxes_xyxy.shape
    coords_h, coords_w = self._get_coords(height, width, dtype=reference_boxes.dtype, device=reference_boxes.device)
    deltas_y = (coords_h.view(1, -1, 1) - boxes_xyxy.reshape(-1, 1, 4)[:, :, 1:4:2]).view(batch_size, num_queries, -1, 2) * (int(height) / _TRAIN_GRID)
    deltas_x = (coords_w.view(1, -1, 1) - boxes_xyxy.reshape(-1, 1, 4)[:, :, 0:3:2]).view(batch_size, num_queries, -1, 2) * (int(width) / _TRAIN_GRID)
    enc = lambda d: torch.sign(d * 8) * torch.log2(torch.abs(d * 8) + 1.0) / math.log2(8)
    rpb = self.box_rpb_embed_y(enc(deltas_y)).unsqueeze(3) + self.box_rpb_embed_x(enc(deltas_x)).unsqueeze(2)
    return rpb.flatten(2, 3).permute(0, 3, 1, 2).contiguous()


Sam3DetrDecoder._get_coords = _get_coords_denom_fix
Sam3DetrDecoder._get_rpb_matrix = _rpb_in_cells
Sam3DetrDecoder.forward = _decoder_forward_size_fix
Sam3SinePositionEmbedding.encode_boxes = _encode_boxes_in_cells


def set_fix(on):
    global BOX_SIZE_FIX, VIT_WINDOW, GLOBAL_ROPE
    BOX_SIZE_FIX, VIT_WINDOW, GLOBAL_ROPE = (True, "auto", "interp") if on else (False, "24", "interp")
    Sam3DetrDecoder._get_coords = _get_coords_denom_fix if on else _stock_get_coords


def apply_vit(backbone, Hp, Wp, device):
    """Window size and RoPE positions of every ViT layer for a grid of Hp x Wp patches, by VIT_WINDOW and GLOBAL_ROPE. With VIT_WINDOW = 24 the
    windowed layers are left as they are."""
    win = resolve_window(VIT_WINDOW, min(Hp, Wp))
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
        scale = {"interp": cfg.window_size / min(Hp, Wp), "third": 1 / 3, "one": 1, "quarter": 1 / 4, "off": 0}[GLOBAL_ROPE]
        if hasattr(layer, "position_ids"):
            hh, ww = torch.meshgrid(torch.arange(Hp), torch.arange(Wp), indexing="ij")
            pos = torch.stack([ww.flatten(), hh.flatten()], dim=-1) * scale
            if GLOBAL_ROPE == "interp" and ROPE_ASPECT == "axis" and Hp != Wp:
                pos = torch.stack([ww.flatten() * (cfg.window_size / Wp), hh.flatten() * (cfg.window_size / Hp)], dim=-1)
            layer.position_ids = pos.to(device)
        else:
            layer.rotary_emb = Sam3ViTRotaryEmbedding(
                cfg, end_x=Hp, end_y=Wp, scale=scale
            ).to(device)

    if WIN_ROPE_SCALE is not None:
        for i, layer in enumerate(backbone.layers):
            if getattr(layer, "window_size", 0) and hasattr(layer, "position_ids"):
                scale = WIN_ROPE_SCALE if WIN_ROPE_LAYERS is None or i in WIN_ROPE_LAYERS else 1
                layer.position_ids = (_grid_positions(layer.window_size, 1) * scale).float().to(device)
