"""The imgsz != 1008 fixes of SAM3, all in one place (research/NOTES.md sections 1 and 2). apply_vit sets the ViT window and RoPE positions for a grid.
DetrFrame runs the DETR in its trained 72 x 72 frame (a grid up to 72; a larger one gets the stock DETR). set_fix(True) (the default) = all of them, set_fix(False) = stock SAM3.

    FRAME_BLOCK   side of the blocks of grey cells averaged into one token around the image (8: 60 tokens at 672); None = no frame

    VIT_WINDOW    auto (the trained 24-window stretched over the grid), 24 (stock, padded), global or N: see resolve_window
    GLOBAL_ROPE   RoPE step of the global layers: interp (stock: the grid squeezed into the trained 0..24 span, the default), one (one position per patch); research: third, quarter, off (all 0)
    WIN_ROPE_SCALE research only, default None: the windowed layers get positions 0..w-1 times this (research/rope)
    WIN_ROPE_LAYERS research only, default None: the layer indexes WIN_ROPE_SCALE applies to (None: all windowed layers)
"""
import math

import torch
import torch.nn.functional as F

from transformers.masking_utils import create_bidirectional_mask
from transformers.models.sam3.modeling_sam3 import Sam3DETREncoderOutput, box_cxcywh_to_xyxy


_TRAIN_GRID = 72
FRAME_BLOCK = 8
VIT_WINDOW = "auto"
GLOBAL_ROPE = "interp"
WIN_ROPE_SCALE = None
WIN_ROPE_LAYERS = None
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


def set_fix(on):
    global VIT_WINDOW, GLOBAL_ROPE, FRAME_BLOCK
    VIT_WINDOW, GLOBAL_ROPE, FRAME_BLOCK = ("auto", "interp", 8) if on else ("24", "interp", None)


def frame_needed(H):
    return bool(FRAME_BLOCK) and H < _TRAIN_GRID


def clear_frame(detr_encoder, detr_decoder):
    for hook in detr_decoder.__dict__.pop("frame_hooks", ()):
        hook.remove()
    detr_decoder.__dict__.pop("_get_rpb_matrix", None)


class DetrFrame(torch.nn.Module):
    """The DETR encoder and decoder in their trained frame of 72 x 72 cells for a smaller grid: the image tokens sit in the middle with the positions of
    those cells, the cells around them hold the features of a grey image (grey, pos: [1,C,72,72], from the ViT at 1008), averaged over blocks of
    FRAME_BLOCK x FRAME_BLOCK. A block of m equal tokens weighs in a softmax what one token with + log m on its score does."""

    def __init__(self, detr_encoder, detr_decoder, grey, pos, H):
        super().__init__()
        G, B = _TRAIN_GRID, FRAME_BLOCK
        a, b = (G - H) // 2, (G - H) // 2 + H
        cuts = lambda i, j: [(k, min(k + B, j)) for k in range(i, j, B)]
        blocks = [(r, c) for r in cuts(0, a) + cuts(b, G) for c in cuts(0, G)] + [(r, c) for r in cuts(a, b) for c in cuts(0, a) + cuts(b, G)]
        mean = lambda t: torch.stack([t[0, :, r[0]:r[1], c[0]:c[1]].float().mean((1, 2)) for r, c in blocks])[None].to(t.dtype)
        count = torch.tensor([(r[1] - r[0]) * (c[1] - c[0]) for r, c in blocks], dtype=torch.float32, device=grey.device)
        rows, cols = (torch.zeros(len(blocks), G, device=grey.device) for _ in range(2))
        for i, (r, c) in enumerate(blocks):
            rows[i, r[0]:r[1]] = 1 / (r[1] - r[0])
            cols[i, c[0]:c[1]] = 1 / (c[1] - c[0])
        self.image = slice(a, b)
        self.register_buffer("grey", mean(grey))
        self.register_buffer("pos", torch.cat([pos[:, :, a:b, a:b].flatten(2).transpose(1, 2), mean(pos)], 1))
        self.register_buffer("log_count", torch.cat([torch.zeros(H * H, device=grey.device), count.log()]))
        self.register_buffer("block_rows", rows)
        self.register_buffer("block_cols", cols)
        self.register_buffer("offset", torch.tensor([a / G] * 4, device=grey.device))
        self.register_buffer("zoom", torch.tensor([G / H] * 4, device=grey.device))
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
        image = (y[:, :, self.image].unsqueeze(3) + x[:, :, self.image].unsqueeze(2)).flatten(2, 3)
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


def apply_vit(backbone, H, device):
    """Window size and RoPE positions of every ViT layer for a grid of H x H patches, by VIT_WINDOW and GLOBAL_ROPE. With VIT_WINDOW = 24 the
    windowed layers are left as they are. A window of w x w patches gets the positions 0..w-1 (one per patch, as trained)."""
    window = resolve_window(VIT_WINDOW, H)
    glob = set(getattr(backbone.config, "global_attn_indexes", ()))
    for i, layer in enumerate(backbone.layers):
        if VIT_WINDOW == str(_TRAIN_WINDOW) or i in glob:
            continue
        layer.window_size = window
        layer.position_ids = _grid_positions(window, 1).to(device)

    for layer in backbone.layers:
        if layer.window_size:
            continue
        cfg = getattr(layer, "config", backbone.config)
        scale = {"interp": cfg.window_size / H, "third": 1 / 3, "one": 1, "quarter": 1 / 4, "off": 0}[GLOBAL_ROPE]
        layer.position_ids = _grid_positions(H, scale).to(device)

    if WIN_ROPE_SCALE is not None:
        for i, layer in enumerate(backbone.layers):
            if layer.window_size:
                scale = WIN_ROPE_SCALE if WIN_ROPE_LAYERS is None or i in WIN_ROPE_LAYERS else 1
                layer.position_ids = (_grid_positions(layer.window_size, 1) * scale).float().to(device)
