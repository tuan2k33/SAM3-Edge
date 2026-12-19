"""Window attention variants for the windowed ViT layers of SAM3 (eager): set_windows(layers, w, rope, attn). rope interp = the layer's own
precompute_positions (arange(w) x 24/w), raw = arange(w). attn pad = transformers (zero-padded windows, pad tokens are keys), mask = pad tokens
masked out as keys, slide = no pad, per axis ceil(H/w) overlapping windows of real tokens, each token from the window whose centre is nearest.
set_global(layers, H, step) sets the RoPE step of the global layers (7/15/23/31) after export._VisionEncoder built them: interp = 24/H (export,
unchanged), third = 1/3 per token (as trained on the 72 grid), one = 1 per token (as the raw windowed layers)."""
import torch
import torch.nn.functional as F
from transformers.models.sam3.modeling_sam3 import apply_rotary_pos_emb_2d, window_partition, window_unpartition


ATTN = {"mode": "pad"}


def win_attn(layer, x, mask=None):
    n, w = x.shape[0], x.shape[1]; at = layer.attention
    shape = (n, w * w, at.num_attention_heads, at.head_dim)
    q, k, v = (f(x).view(*shape).transpose(1, 2) for f in (at.q_proj, at.k_proj, at.v_proj))
    cos, sin = layer.rotary_emb(x, layer.position_ids)
    q, k = apply_rotary_pos_emb_2d(q, k, cos=cos, sin=sin)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=at.scaling)
    return at.o_proj(o.transpose(1, 2).reshape(n, w, w, -1))


def padded(layer, x, masked):
    B, Hh, Ww, _ = x.shape; wn = layer.window_size
    win, pad_hw = window_partition(x, wn)
    mask = None
    if masked:
        valid = torch.zeros(1, *pad_hw, 1, device=x.device); valid[:, :Hh, :Ww] = 1
        vw, _ = window_partition(valid, wn)
        mask = (vw.reshape(1, -1, wn * wn) > 0).expand(B, -1, -1).reshape(-1, 1, 1, wn * wn)
    return window_unpartition(win_attn(layer, win, mask), wn, pad_hw, (Hh, Ww))


def starts(n, wn):
    m = -(-n // wn)
    return [0] if m == 1 else [round(i * (n - wn) / (m - 1)) for i in range(m)]


def owners(n, st, wn):
    c = [s + (wn - 1) / 2 for s in st]
    own = [min(range(len(st)), key=lambda j: (abs(i - c[j]), j)) for i in range(n)]
    return [(j, own.index(j), n - own[::-1].index(j)) for j in range(len(st)) if j in own]


def sliding(layer, x):
    B, Hh, Ww, _ = x.shape; wn = layer.window_size
    if Hh < wn or Ww < wn: return padded(layer, x, True)
    sy, sx = starts(Hh, wn), starts(Ww, wn)
    wins = torch.cat([x[:, y:y + wn, z:z + wn] for y in sy for z in sx])
    o = win_attn(layer, wins).view(len(sy), len(sx), B, wn, wn, -1)
    out = x.new_empty(B, Hh, Ww, o.shape[-1])
    for jy, y0, y1 in owners(Hh, sy, wn):
        for jx, x0, x1 in owners(Ww, sx, wn):
            out[:, y0:y1, x0:x1] = o[jy, jx, :, y0 - sy[jy]:y1 - sy[jy], x0 - sx[jx]:x1 - sx[jx]]
    return out


def win_forward(self, hidden_states, **kwargs):
    x = self.layer_norm1(hidden_states)
    m = ATTN["mode"]
    o = sliding(self, x) if m == "slide" else padded(self, x, m == "mask")
    h = hidden_states + o
    return h + self.dropout(self.mlp(self.layer_norm2(h)))


def set_windows(layers, wn, rope, attn):
    ATTN["mode"] = attn
    for l in layers:
        l.window_size = wn
        if rope == "raw":
            hh, ww = torch.meshgrid(torch.arange(wn, dtype=torch.float), torch.arange(wn, dtype=torch.float), indexing="ij")
            l.position_ids = torch.stack([ww.flatten(), hh.flatten()], dim=-1).to("cuda")
        else:
            l.position_ids = l.precompute_positions(l.config, wn).to("cuda")
        if attn == "pad": l.__dict__.pop("forward", None)
        else: l.forward = win_forward.__get__(l)


def set_global(layers, hp, step):
    s = {"interp": 24 / hp, "third": 1 / 3, "one": 1.0}[step]
    for l in layers:
        hh, ww = torch.meshgrid(torch.arange(hp, dtype=torch.float), torch.arange(hp, dtype=torch.float), indexing="ij")
        l.position_ids = (torch.stack([ww.flatten(), hh.flatten()], dim=-1) * s).to(l.position_ids.device, l.position_ids.dtype)
