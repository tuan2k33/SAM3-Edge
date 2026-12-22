"""The imgsz != 1008 fixes of SAM3, all in one place (research/NOTES.md sections 1 and 2). apply_vit sets the ViT window and RoPE positions for a grid.
DetrFrame runs the DETR in its trained 72 x 72 frame (a grid with both sides up to 72): there the two decoder box patches, applied when this module is
imported, are the identity; they carry the grids with a side over 72. set_fix(True) (the default) = all of them, set_fix(False) = stock SAM3.

    FRAME_BLOCK   side of the blocks of grey cells averaged into one token around the image (8: 60 tokens at 672); None = no frame

    BOX_SIZE_FIX  w, h of each query's reference box given in cells / 72 (the grid patch is switched by set_fix)
    RPB_CELLS     research only, default False: the RPB deltas (grid - box edge) given in cells / 72 (x H/72) before the log encoding
    BOX_XY_CELLS  research only, default False: the size patch also scales the box centre (x, y x H/72, the query in the 72 frame)
    GRID_FRAME    research only, default None: the RPB grid is arange(H) / GRID_FRAME (the cells placed in a GRID_FRAME-cell frame)
    SIZE_GRID     research only, default None: the grid the size patch assumes instead of the real one (mis-states the size, research/NOTES.md section 2)
    VIT_WINDOW    auto (the trained 24-window stretched over the grid, each axis on its own), 24 (stock, padded), global or N: see resolve_window
    GLOBAL_ROPE   RoPE step of the global layers: interp (stock: the grid squeezed into the trained 0..24 span, the default), one (one position per patch); research: third, quarter, off (all 0)
    WIN_ROPE_SCALE research only, default None: the windowed layers get positions 0..w-1 times this (research/rope)
    ROPE_ASPECT   non-square grids: iso (the global layers' interp step 24/min(Hp, Wp) on both axes, patches stay square, the default) or axis
                  (24/Hp down, 24/Wp across: both axes squeezed into the trained 0..24 span); the same at Hp = Wp
    WIN_ROPE_LAYERS research only, default None: the layer indexes WIN_ROPE_SCALE applies to (None: all windowed layers)
"""
import math

import torch
import torch.nn.functional as F

from transformers.masking_utils import create_bidirectional_mask
from transformers.models.sam3.modeling_sam3 import Sam3DETREncoderOutput, Sam3DetrDecoder, Sam3SinePositionEmbedding, box_cxcywh_to_xyxy


_TRAIN_GRID = 72
BOX_SIZE_FIX = True
FRAME_BLOCK = 8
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


def _grid_positions(n, step, m=None):
    hh, ww = torch.meshgrid(torch.arange(n), torch.arange(m or n), indexing="ij")
    return torch.stack([ww.flatten(), hh.flatten()], dim=-1) * step


def _get_coords_centre(self, height, width, dtype, device):
    """RPB grid: patch i of n sits at its centre minus the half patch of the trained grid, (i + 0.5) / n - 0.5 / 72. Training gives the patch centred
    at (i + 0.5) / 72 the coordinate i / 72; this keeps that offset at any n (written so that n = 72 is exactly i / 72)."""
    if GRID_FRAME:
        return tuple((torch.arange(0, n, device=device, dtype=torch.float32) / GRID_FRAME).to(dtype) for n in (height, width))
    return tuple(((torch.arange(0, n, device=device, dtype=torch.float32) + 0.5 * (1 - n / _TRAIN_GRID)) / n).to(dtype) for n in (height, width))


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


Sam3DetrDecoder._get_coords = _get_coords_centre
Sam3DetrDecoder._get_rpb_matrix = _rpb_in_cells
Sam3DetrDecoder.forward = _decoder_forward_size_fix
Sam3SinePositionEmbedding.encode_boxes = _encode_boxes_in_cells


def set_fix(on):
    global BOX_SIZE_FIX, VIT_WINDOW, GLOBAL_ROPE, FRAME_BLOCK
    BOX_SIZE_FIX, VIT_WINDOW, GLOBAL_ROPE, FRAME_BLOCK = (True, "auto", "interp", 8) if on else (False, "24", "interp", None)
    Sam3DetrDecoder._get_coords = _get_coords_centre if on else _stock_get_coords


def frame_needed(Hp, Wp):
    return bool(FRAME_BLOCK) and max(Hp, Wp) <= _TRAIN_GRID and (Hp, Wp) != (_TRAIN_GRID, _TRAIN_GRID)


def clear_frame(detr_encoder, detr_decoder):
    for hook in detr_decoder.__dict__.pop("frame_hooks", ()):
        hook.remove()
    detr_decoder.__dict__.pop("_get_rpb_matrix", None)


class DetrFrame(torch.nn.Module):
    """The DETR encoder and decoder in their trained frame of 72 x 72 cells for a smaller grid: the image tokens sit in the middle with the positions of
    those cells, the cells around them hold the features of a grey image (grey, pos: [1,C,72,72], from the ViT at 1008), averaged over blocks of
    FRAME_BLOCK x FRAME_BLOCK. A block of m equal tokens weighs in a softmax what one token with + log m on its score does."""

    def __init__(self, detr_encoder, detr_decoder, grey, pos, Hp, Wp):
        super().__init__()
        G, B = _TRAIN_GRID, FRAME_BLOCK
        y0, x0 = (G - Hp) // 2, (G - Wp) // 2
        y1, x1 = y0 + Hp, x0 + Wp
        cuts = lambda a, b: [(i, min(i + B, b)) for i in range(a, b, B)]
        blocks = [(r, c) for r in cuts(0, y0) + cuts(y1, G) for c in cuts(0, G)] + [(r, c) for r in cuts(y0, y1) for c in cuts(0, x0) + cuts(x1, G)]
        mean = lambda t: torch.stack([t[0, :, r[0]:r[1], c[0]:c[1]].float().mean((1, 2)) for r, c in blocks])[None].to(t.dtype)
        count = torch.tensor([(r[1] - r[0]) * (c[1] - c[0]) for r, c in blocks], dtype=torch.float32, device=grey.device)
        rows, cols = (torch.zeros(len(blocks), G, device=grey.device) for _ in range(2))
        for i, (r, c) in enumerate(blocks):
            rows[i, r[0]:r[1]] = 1 / (r[1] - r[0])
            cols[i, c[0]:c[1]] = 1 / (c[1] - c[0])
        self.rows, self.cols = (y0, y1), (x0, x1)
        self.register_buffer("grey", mean(grey))
        self.register_buffer("pos", torch.cat([pos[:, :, y0:y1, x0:x1].flatten(2).transpose(1, 2), mean(pos)], 1))
        self.register_buffer("log_count", torch.cat([torch.zeros(Hp * Wp, device=grey.device), count.log()]))
        self.register_buffer("block_rows", rows)
        self.register_buffer("block_cols", cols)
        self.register_buffer("offset", torch.tensor([x0 / G, y0 / G] * 2, device=grey.device))
        self.register_buffer("zoom", torch.tensor([G / Wp, G / Hp] * 2, device=grey.device))
        self.config = detr_encoder.config
        self.encoder_layers = detr_encoder.layers
        clear_frame(detr_encoder, detr_decoder)
        detr_decoder.frame_hooks = [l.self_attn.register_forward_pre_hook(self._weigh_self, with_kwargs=True) for l in detr_encoder.layers]
        detr_decoder.frame_hooks += [l.register_forward_pre_hook(self._weigh_cross, with_kwargs=True) for l in detr_decoder.layers]
        detr_decoder._get_rpb_matrix = lambda boxes, shape: self._rpb(detr_decoder, boxes)

    def _weigh_self(self, module, args, kwargs):
        return args, {**kwargs, "attention_mask": self.log_count[None, None, None]}

    def _weigh_cross(self, module, args, kwargs):
        return args, {**kwargs, "vision_cross_attn_mask": kwargs["vision_cross_attn_mask"] + self.log_count}

    def _rpb(self, decoder, reference_boxes):
        boxes = box_cxcywh_to_xyxy(reference_boxes)
        cells = (torch.arange(_TRAIN_GRID, device=boxes.device, dtype=torch.float32) / _TRAIN_GRID).to(boxes.dtype).view(1, 1, -1, 1)
        enc = lambda d: torch.sign(d * 8) * torch.log2(torch.abs(d * 8) + 1.0) / math.log2(8)
        y = decoder.box_rpb_embed_y(enc(cells - boxes[:, :, None, 1::2]))
        x = decoder.box_rpb_embed_x(enc(cells - boxes[:, :, None, 0::2]))
        image = (y[:, :, self.rows[0]:self.rows[1]].unsqueeze(3) + x[:, :, self.cols[0]:self.cols[1]].unsqueeze(2)).flatten(2, 3)
        around = self.block_rows.to(y.dtype) @ y + self.block_cols.to(x.dtype) @ x
        return torch.cat([image, around], 2).permute(0, 3, 1, 2).contiguous()

    def encode(self, features, text_features, text_mask):
        x = features.flatten(2).transpose(1, 2)
        x = torch.cat([x, self.grey.expand(x.shape[0], -1, -1)], 1)
        pos = self.pos.expand(x.shape[0], -1, -1)
        mask = create_bidirectional_mask(config=self.config, inputs_embeds=x, attention_mask=text_mask, encoder_hidden_states=text_features)
        for layer in self.encoder_layers:
            x = layer(x, prompt_feats=text_features, vision_pos_encoding=pos, prompt_cross_attn_mask=mask)
        return Sam3DETREncoderOutput(last_hidden_state=x, pos_embeds_flattened=pos, text_features=text_features,
                                     spatial_shapes=torch.tensor([[_TRAIN_GRID, _TRAIN_GRID]], device=x.device))

    def to_image(self, boxes):
        return (boxes - self.offset) * self.zoom


def _rect_window_forward(self, hidden_states, **kwargs):
    x = self.layer_norm1(hidden_states)
    B, H, W, C = x.shape
    h, w = self.window_hw
    nh, nw = -(-H // h), -(-W // w)
    x = F.pad(x, (0, 0, 0, nw * w - W, 0, nh * h - H))
    x = x.view(B, nh, h, nw, w, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, h, w, C)
    x, _ = self.attention(x, self.rotary_emb(x, self.position_ids), **kwargs)
    x = x.view(B, nh, nw, h, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, nh * h, nw * w, C)[:, :H, :W]
    x = hidden_states + x
    return x + self.dropout(self.mlp(self.layer_norm2(x)))


def apply_vit(backbone, Hp, Wp, device):
    """Window size and RoPE positions of every ViT layer for a grid of Hp x Wp patches, by VIT_WINDOW and GLOBAL_ROPE. With VIT_WINDOW = 24 the
    windowed layers are left as they are. A window of h x w patches gets the positions 0..h-1 and 0..w-1 (one per patch, as trained)."""
    win_h, win_w = resolve_window(VIT_WINDOW, Hp), resolve_window(VIT_WINDOW, Wp)
    glob = set(getattr(backbone.config, "global_attn_indexes", ()))
    for i, layer in enumerate(backbone.layers):
        if VIT_WINDOW == str(_TRAIN_WINDOW) or i in glob:
            continue
        layer.window_size = win_h
        layer.position_ids = _grid_positions(win_h, 1, win_w).to(device)
        layer.__dict__.pop("forward", None)
        if win_h != win_w:
            layer.window_hw = (win_h, win_w)
            layer.forward = _rect_window_forward.__get__(layer)

    for layer in backbone.layers:
        if layer.window_size:
            continue
        cfg = getattr(layer, "config", backbone.config)
        scale = {"interp": cfg.window_size / min(Hp, Wp), "third": 1 / 3, "one": 1, "quarter": 1 / 4, "off": 0}[GLOBAL_ROPE]
        pos = _grid_positions(Hp, scale, Wp)
        if GLOBAL_ROPE == "interp" and ROPE_ASPECT == "axis" and Hp != Wp:
            pos = _grid_positions(Hp, 1, Wp) * torch.tensor([cfg.window_size / Wp, cfg.window_size / Hp])
        layer.position_ids = pos.to(device)

    if WIN_ROPE_SCALE is not None:
        for i, layer in enumerate(backbone.layers):
            if layer.window_size:
                scale = WIN_ROPE_SCALE if WIN_ROPE_LAYERS is None or i in WIN_ROPE_LAYERS else 1
                h, w = layer.window_hw if "forward" in layer.__dict__ else (layer.window_size,) * 2
                layer.position_ids = (_grid_positions(h, 1, w) * scale).float().to(device)
