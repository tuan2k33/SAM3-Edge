#!/usr/bin/env python3
"""
SAM3 (facebook/sam3) -> ONNX -> TensorRT engine; every engine outputs detections AND masks. Everything comes from an export config
(configs/<mode>.txt, section [export]; --set key=value overrides a key). The imgsz != 1008 fixes (fix = true, the default: the DETR kept in its
72 x 72 frame up to 1008, the stretched ViT window and one RoPE position per patch; all in fix.py) hold for every mode; fix = false
exports stock SAM3 for comparison (_stock folder). A non-empty prune list (attention:N, mlp:N; written by prune.py) leaves those ViT sub-blocks out
(_pruned folder). The modes are the class modes of the engine contract (README: ovd/1 baked, ovd/2 text); every engine folder gets manifest.json, read by deepstream-ovd.

  mode = baked   classes baked into the graph (classes = a, b, c): pixel_values -> detections + masks
                   -> weight/sam3_{imgsz}_baked_{classes}/sam3.{onnx,engine}
  mode = text    K class slots (slots = K) filled at runtime through the OvdExternalText plugin (plugin/, ovd_set_text): the classes change without
                   a re-export, a rebuild or a reload (contract ovd/2); the class column is slot + K * generation. A run costs the slots in use, rounded
                   up to a power of two (or K), not K
                   -> weight/sam3_{imgsz}_text{K}/sam3.{onnx,engine} + libovd_text.so
                   text encoder, shared by every text engine and built once: weight/sam3_text_encoder/text_encoder.{onnx,engine}

pixel_values fp32. Outputs (fp16, pixels of the S x S input): detections [B,N*200,6] = x1 y1 x2 y2 score cls_id (cls_id = class index), masks [B,N*200,36,36]
probabilities. The row of query q of class k is k*200 + q.

Usage:
    python3 export.py configs/baked.txt --set classes=truck,car
    python3 export.py configs/text.txt [--set imgsz=588] [--skip-trt] [--output-dir DIR]
"""
import argparse
import ctypes
import gc
import math
import os
import shlex
import subprocess
import sys
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import fix
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.sam3 import Sam3Model, Sam3Processor


ROOT = os.path.dirname(os.path.abspath(__file__))
Q = 200
CTX_LEN = 32
MASK_SIZE = 36


PRUNE_VIT = ()
PLUGIN_LIB = os.path.join(ROOT, "output", "plugin_build", "libovd_text.so")


class Zero(nn.Module):
    """Stands in for a sub-block: output 0, so only the residual passes and the block is not traced into the ONNX."""

    def __init__(self, pair):
        super().__init__()
        self.pair = pair

    def forward(self, *args, query=None, **kwargs):
        z = torch.zeros_like(query if query is not None else args[0])
        return (z, None) if self.pair else z


def _sine_pos_enc(B, H, W, device, dtype, num_pos_feats=128, temp=10000):
    scale = 2 * math.pi
    y = torch.arange(1, H+1, dtype=dtype, device=device).view(1,H,1).expand(B,H,W)
    x = torch.arange(1, W+1, dtype=dtype, device=device).view(1,1,W).expand(B,H,W)
    y = y / (H + 1e-6) * scale
    x = x / (W + 1e-6) * scale
    dim_t = torch.arange(num_pos_feats, dtype=dtype, device=device)
    dim_t = temp ** (2 * (dim_t // 2) / num_pos_feats)
    pos_x = x[..., None] / dim_t
    pos_y = y[..., None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=4).flatten(3)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=4).flatten(3)
    return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


class _VisionEncoder(nn.Module):
    """ViT backbone + FPN neck.

    forward → (fpn_feat_2, fpn_pos_2)          bbox-only path
    Subclass _VisionEncoderFull additionally returns fpn0/fpn1 for the mask decoder.
    """

    def __init__(self, sam3: Sam3Model, device: str, imgsz: int):
        super().__init__()
        bb = sam3.vision_encoder.backbone
        self.patch_embed = bb.embeddings.patch_embeddings
        self.dropout     = bb.embeddings.dropout
        self.layer_norm  = bb.layer_norm
        self.layers      = bb.layers
        self.neck        = sam3.vision_encoder.neck

        ps = bb.config.patch_size
        H = self.H = imgsz // ps
        D = bb.config.hidden_size

        fix.apply_vit(bb, H, device)

        orig = bb.embeddings.position_embeddings.data
        n0   = int(orig.shape[1] ** 0.5)
        pe   = orig.reshape(1, n0, n0, D).permute(0, 3, 1, 2)
        reps = H // n0 + 1
        pe   = pe.tile([1, 1, reps, reps])[:, :, :H, :H]
        pe   = pe.permute(0, 2, 3, 1).reshape(1, H * H, D)
        self.register_buffer("vit_pos_embed", pe.to(device))

        npf  = sam3.vision_encoder.neck.config.fpn_hidden_size // 2
        pos2 = _sine_pos_enc(1, H, H, torch.device(device), torch.float32, npf)
        self.register_buffer("fpn_pos_2", pos2)

    def _encode(self, images: torch.Tensor):
        B   = images.shape[0]
        emb = self.patch_embed(images) + self.vit_pos_embed
        emb = self.dropout(emb)
        hs  = self.layer_norm(emb.view(B, self.H, self.H, -1))
        for layer in self.layers:
            hs = layer(hs)
        spatial = (hs.view(B, self.H * self.H, -1)
                     .view(B, self.H, self.H, -1)
                     .permute(0, 3, 1, 2))
        fpn, _ = self.neck(spatial)
        return fpn, B

    def forward(self, images: torch.Tensor):
        fpn, B = self._encode(images)
        return fpn[2], self.fpn_pos_2.expand(B, -1, -1, -1)


class _VisionEncoderFull(_VisionEncoder):
    """Also returns fpn0 (finest 288×288) and fpn1 (mid 144×144) for the mask decoder."""

    def forward(self, images: torch.Tensor):
        fpn, B = self._encode(images)
        return fpn[2], self.fpn_pos_2.expand(B, -1, -1, -1), fpn[0], fpn[1]


class _Decoder(nn.Module):
    """DETR encoder + decoder + scoring.

    forward → (boxes, logits)                   bbox-only path
    Subclass _DecoderFull additionally returns dec_queries/enc_hidden for the mask head.
    """

    def __init__(self, sam3: Sam3Model):
        super().__init__()
        self.detr_encoder        = sam3.detr_encoder
        self.detr_decoder        = sam3.detr_decoder
        self.dot_product_scoring = sam3.dot_product_scoring
        self.box_head            = sam3.detr_decoder.box_head
        self.frame               = None

    @staticmethod
    def _inv_sigmoid(x, eps=1e-3):
        x = x.clamp(min=0, max=1)
        return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))

    @staticmethod
    def _cxcywh_to_xyxy(x):
        cx, cy, w, h = x.unbind(-1)
        return torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], dim=-1)

    def _decode(self, fpn_feat_2, fpn_pos_2, text_features, text_mask):
        enc = self.frame.encode(fpn_feat_2, text_features, text_mask) if self.frame else self.detr_encoder(
            vision_features   = [fpn_feat_2],
            text_features     = text_features,
            vision_pos_embeds = [fpn_pos_2],
            text_mask         = text_mask,
        )
        dec = self.detr_decoder(
            vision_features     = enc.last_hidden_state,
            text_features       = enc.text_features,
            vision_pos_encoding = enc.pos_embeds_flattened,
            text_mask           = text_mask,
            spatial_shapes      = enc.spatial_shapes,
        )
        last_hidden = dec.intermediate_hidden_states[-1:]
        offsets     = self.box_head(last_hidden)
        ref_inv     = self._inv_sigmoid(dec.reference_boxes[-1:])
        last_boxes  = self._cxcywh_to_xyxy((ref_inv + offsets).sigmoid())
        if self.frame:
            last_boxes = self.frame.to_image(last_boxes)
        last_logits = self.dot_product_scoring(
            decoder_hidden_states = last_hidden,
            text_features         = enc.text_features,
            text_mask             = text_mask,
        ).squeeze(-1)
        return (
            last_boxes[-1],
            last_logits[-1],
            last_hidden[-1],
            enc.last_hidden_state,
            dec.presence_logits[-1],
        )

    def forward(self, fpn_feat_2, fpn_pos_2, text_features, text_mask):
        boxes, logits, _, _, presence = self._decode(fpn_feat_2, fpn_pos_2, text_features, text_mask)
        return boxes, logits, presence


class _DecoderFull(_Decoder):
    """Also returns dec_queries and enc_hidden for the mask head."""

    def forward(self, fpn_feat_2, fpn_pos_2, text_features, text_mask):
        return self._decode(fpn_feat_2, fpn_pos_2, text_features, text_mask)


class _Head(nn.Module):
    """DETR encoder + decoder + box/score heads + mask head over rows. Row r is one (image, class) pair: fpn0/fpn1/fpn2 [R,...] already repeated per row,
    text_features [R,32,256], text_mask [R,32] -> boxes_px [R,Q,4], scores [R,Q], masks [R,Q,36,36]. A row with an all-false mask scores 0."""

    def __init__(self, sam3, device, imgsz):
        super().__init__()
        self.decoder = _DecoderFull(sam3)
        self.mask_embedder = sam3.mask_decoder.mask_embedder
        self.prompt_cross_attn = sam3.mask_decoder.prompt_cross_attn
        self.prompt_cross_attn_norm = sam3.mask_decoder.prompt_cross_attn_norm
        self.pixel_decoder = sam3.mask_decoder.pixel_decoder
        self.instance_proj = sam3.mask_decoder.instance_projection
        self.H = imgsz // sam3.vision_encoder.backbone.config.patch_size
        self.register_buffer("scale", torch.tensor([imgsz] * 4, dtype=torch.float32))
        self.register_buffer("first_token", torch.arange(CTX_LEN) == 0)
        fix.clear_frame(sam3.detr_encoder, sam3.detr_decoder)
        if fix.frame_needed(self.H):
            with torch.no_grad():
                full = _VisionEncoder(sam3, device, 1008).to(sam3.dtype)
                grey, pos = full(torch.zeros(1, 3, 1008, 1008, device=device, dtype=sam3.dtype))
            self.decoder.frame = fix.DetrFrame(sam3.detr_encoder, sam3.detr_decoder, grey, pos, self.H)
            fix.apply_vit(sam3.vision_encoder.backbone, self.H, device)
            del full, grey, pos
            torch.cuda.empty_cache()

    def _prompt_cross_attn(self, enc_hidden, text_features, text_mask):
        normed = self.prompt_cross_attn_norm(enc_hidden)
        mask = create_bidirectional_mask(config=self.prompt_cross_attn.config, inputs_embeds=normed, encoder_hidden_states=text_features,
                                         attention_mask=text_mask)
        att, _ = self.prompt_cross_attn(query=normed, key=text_features, value=text_features, attention_mask=mask)
        return enc_hidden + att

    def _prototypes(self, fpn0, fpn1, enc_hidden):
        B = fpn0.shape[0]
        enc_vis = enc_hidden[:, :self.H * self.H, :].transpose(1, 2).reshape(B, -1, self.H, self.H)
        return self.instance_proj(self.pixel_decoder([fpn0, fpn1, enc_vis]))

    def rows(self, fpn2, fpn_pos, fpn0, fpn1, text_flat, text_mask):
        valid = text_mask.any(dim=-1)
        mask_flat = text_mask | (self.first_token & ~valid.unsqueeze(-1))
        boxes, logits, dec_queries, enc_hidden, presence = self.decoder(fpn2, fpn_pos, text_flat, mask_flat)
        enc_hidden = self._prompt_cross_attn(enc_hidden, text_flat, mask_flat)
        protos = self._prototypes(fpn0, fpn1, enc_hidden)
        masks = torch.einsum("bqk,bkhw->bqhw", self.mask_embedder(dec_queries), protos).sigmoid()
        masks = F.interpolate(masks, (MASK_SIZE, MASK_SIZE), mode="bilinear", align_corners=False)
        boxes_px = boxes.clamp(0.0, 1.0) * self.scale
        scores = logits.sigmoid() * presence.sigmoid() * valid.unsqueeze(-1).float()
        return boxes_px, scores, masks


class DynamicVisionDecoderWrapper(_Head):
    """pixel_values [B,3,S,S] + text_features [B,K,32,256] + text_mask [B,K,32]
    -> detections [B,K*200,6] (x1 y1 x2 y2 score cls_id = slot k, pixels) + masks [B,K*200,36,36].
    K = the number of class slots, a constant of the exported graph (a K read from the input shape becomes a dynamic Range node that TensorRT 11 cannot
    import); None reads it from the input, for eager use. The ViT runs once per image; its outputs are repeated K times so the K class slots go through the DETR
    decoder as K batch rows (row b*K+k)."""

    def __init__(self, sam3, device, imgsz, K=None):
        super().__init__(sam3, device, imgsz)
        self.K = K
        self.vision_enc = _VisionEncoderFull(sam3, device, imgsz)

    def forward(self, pixel_values, text_features, text_mask):
        K = self.K or text_features.shape[1]
        rep = lambda t: t.unsqueeze(1).expand(-1, K, *t.shape[1:]).flatten(0, 1)
        fpn2, fpn_pos, fpn0, fpn1 = self.vision_enc(pixel_values)
        boxes_px, scores, masks = self.rows(rep(fpn2), rep(fpn_pos), rep(fpn0), rep(fpn1), text_features.flatten(0, 1), text_mask.flatten(0, 1))
        masks = masks.unflatten(0, (-1, K)).flatten(1, 2)
        boxes_px, scores = boxes_px.unflatten(0, (-1, K)), scores.unflatten(0, (-1, K))
        cls_id = torch.arange(K, device=scores.device, dtype=scores.dtype).view(1, K, 1).expand_as(scores)
        det = torch.cat([boxes_px, scores.unsqueeze(-1), cls_id.unsqueeze(-1)], dim=-1)
        return det.flatten(1, 2), masks


class Sam3Wrapper(nn.Module):
    """baked: the text features of the N classes are ONNX constants, so the engine takes only the image: pixel_values -> detections, masks."""

    def __init__(self, sam3, text_embeds_all, attn_masks_all, imgsz):
        super().__init__()
        self.core = DynamicVisionDecoderWrapper(sam3, str(next(sam3.parameters()).device), imgsz, K=text_embeds_all.shape[0])
        self.register_buffer("text_feat_all", text_embeds_all)
        self.register_buffer("text_mask_all", attn_masks_all > 0)

    def forward(self, pixel_values):
        B = pixel_values.shape[0]
        return self.core(pixel_values, self.text_feat_all.unsqueeze(0).expand(B, -1, -1, -1), self.text_mask_all.unsqueeze(0).expand(B, -1, -1))


class TemplateSam3Wrapper(nn.Module):
    """baked template: Sam3Wrapper with the class features as graph inputs, exported once per template_key and turned into constants by bake_text."""

    def __init__(self, sam3, n, imgsz):
        super().__init__()
        self.core = DynamicVisionDecoderWrapper(sam3, str(next(sam3.parameters()).device), imgsz, K=n)

    def forward(self, pixel_values, text_features, text_mask):
        B = pixel_values.shape[0]
        return self.core(pixel_values, text_features.unsqueeze(0).expand(B, -1, -1, -1), text_mask.unsqueeze(0).expand(B, -1, -1))


class SlotBranch(nn.Module):
    """text: everything after the ViT for the first k of K class slots, padded to K slots (detections without the class column [B,K*200,5] + a zero column,
    masks [B,K*200,36,36]); k = 0 gives only zeros. One If branch of merge_text."""

    def __init__(self, core, k):
        super().__init__()
        self.core, self.k, self.K = core, k, core.K

    def forward(self, fpn2, fpn_pos, fpn0, fpn1, text_features, text_mask):
        k, K = self.k, self.K
        zero = fpn2[:, :1, :1, :1] * 0
        if k == 0:
            return zero[..., 0] + torch.zeros(1, K * Q, 6), zero + torch.zeros(1, K * Q, MASK_SIZE, MASK_SIZE)
        rep = lambda t: torch.stack([t] * k, 1).reshape(-1, *t.shape[1:])
        text = (text_features[:k][None] + zero).reshape(-1, CTX_LEN, 256)
        mask = ((text_mask[:k].to(zero.dtype)[None] + zero[..., 0]) > 0.5).reshape(-1, CTX_LEN)
        boxes_px, scores, masks = self.core.rows(rep(fpn2), rep(fpn_pos), rep(fpn0), rep(fpn1), text, mask)
        det = torch.cat([boxes_px, scores.unsqueeze(-1)], dim=-1).reshape(-1, k * Q, 5)
        masks = masks.reshape(-1, k * Q, MASK_SIZE, MASK_SIZE)
        return F.pad(det, (0, 1, 0, (K - k) * Q)), F.pad(masks, (0, 0, 0, 0, 0, (K - k) * Q))


def slot_sizes(K):
    """The branch sizes of a K-slot text engine: the powers of two below K, and K."""
    return [2 ** i for i in range(K.bit_length()) if 2 ** i < K] + [K]


FPN = ["fpn2", "fpn_pos", "fpn0", "fpn1"]


def merge_text(vit_path, head_paths, out, K):
    """One graph from the FP16 pieces: the ViT once, the OvdExternalText node (plugin/external_text.cpp: text_features [K,32,256], text_mask [K,32] and the
    generation, copied on every run from the buffer ovd_set_text fills), then one If per slot size, of which only the smallest that holds the slots in
    use (read from text_mask) runs its head; the others give zeros and the results are added. The Ifs sit side by side: TensorRT 11.5 cannot build
    nested ones with a dynamic batch. The head weights are stored once in the outer graph. The class column is slot + K * generation."""
    import copy, hashlib
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper, numpy_helper
    model = onnx.load(vit_path)
    g, sizes, shared = model.graph, slot_sizes(K), {}

    def node(op, inputs, outputs, **attrs):
        g.node.append(helper.make_node(op, inputs, outputs, name="text/" + outputs[0], **attrs))

    def const(name, value):
        g.initializer.append(numpy_helper.from_array(value, name))
        return name

    def head(k, tag):
        sub, prefix = onnx.load(head_paths[k]).graph, f"{tag}/"
        name = {**{n: n for n in FPN}, "text_features": "text_features", "text_mask": "text_mask", "": ""}
        for w in sub.initializer:
            key = (w.data_type, tuple(w.dims), hashlib.sha256(numpy_helper.to_array(w).tobytes()).digest())
            if key not in shared:
                shared[key] = f"head/{len(shared)}"
                c = copy.deepcopy(w)
                c.name = shared[key]
                g.initializer.append(c)
            name[w.name] = shared[key]
        nodes = []
        for nd in sub.node:
            for o in nd.output:
                name.setdefault(o, prefix + o)
            nd.input[:], nd.output[:], nd.name = [name[x] for x in nd.input], [name[x] for x in nd.output], prefix + nd.name
            nodes.append(nd)
        outs = [helper.make_tensor_value_info(name[o.name], T.FLOAT16, [None, K * Q, *d]) for o, d in zip(sub.output, ([6], [MASK_SIZE, MASK_SIZE]))]
        return helper.make_graph(nodes, tag, [], outs)

    node("OvdExternalText", [const("text_anchor", np.zeros(1, np.float16))], ["text_features", "text_mask", "text_gen"], domain="ovd", k=K, dynamic=0,
         plugin_version="2", plugin_namespace="")
    node("Cast", ["text_mask"], ["mask_int"], to=T.INT32)
    end, axis = const("slot_end", np.array([K])), const("slot_axis", np.array([0]))
    for k in sizes[:-1]:
        node("Slice", ["mask_int", const(f"slot_{k}", np.array([k])), end, axis], [f"rest_{k}"])
        node("ReduceMax", [f"rest_{k}"], [f"rest_max_{k}"], keepdims=0)
        node("Cast", [f"rest_max_{k}"], [f"over_{k}"], to=T.BOOL)
        node("Not", [f"over_{k}"], [f"upto_{k}"])
    if len(sizes) == 1:
        only = head(K, f"slots{K}")
        g.node.extend(only.node)
        det, masks = (o.name for o in only.output)
    else:
        for i, k in enumerate(sizes):
            cond = f"upto_{k}" if i == 0 else f"over_{sizes[i - 1]}"
            if 0 < i < len(sizes) - 1:
                node("And", [cond, f"upto_{k}"], [f"use_{k}"])
                cond = f"use_{k}"
            node("If", [cond], [f"det_{k}", f"masks_{k}"], then_branch=head(k, f"slots{k}"), else_branch=head(0, f"skip{k}"))
        det, masks = f"det_{sizes[0]}", f"masks_{sizes[0]}"
        for k in sizes[1:]:
            node("Add", [det, f"det_{k}"], [f"det_upto_{k}"])
            node("Add", [masks, f"masks_{k}"], [f"masks_upto_{k}"])
            det, masks = f"det_upto_{k}", f"masks_upto_{k}"
    column = np.zeros((1, 1, 6), np.float16)
    column[..., 5] = K
    slots = np.zeros((1, K * Q, 6), np.float16)
    slots[0, :, 5] = np.arange(K).repeat(Q)
    node("Mul", ["text_gen", const("gen_column", column)], ["gen_offset"])
    node("Add", [const("slot_column", slots), "gen_offset"], ["class_column"])
    node("Add", [det, "class_column"], ["detections"])
    node("Identity", [masks], ["masks"])
    del g.output[:], g.value_info[:]
    g.output.extend(helper.make_tensor_value_info(n, T.FLOAT16, ["batch", K * Q, *d]) for n, d in (("detections", [6]), ("masks", [MASK_SIZE, MASK_SIZE])))
    model.opset_import.append(helper.make_opsetid("ovd", 1))
    onnx.save(model, out)
    print(f"[Merge] {out}: branches for {sizes} slots  ({os.path.getsize(out) / 1e6:.0f} MB)")


class TextEncoderWrapper(nn.Module):
    """Only holds text_encoder + text_projection (what get_text_features() actually calls) -- NOT a reference to the full sam3 model, otherwise
    ONNX export serializes the whole vision backbone as unused initializers (bloated the first attempt's text_encoder.onnx to 1.4GB)."""

    def __init__(self, sam3):
        super().__init__()
        self.text_encoder = sam3.text_encoder
        self.text_projection = sam3.text_projection

    def forward(self, input_ids, attention_mask):
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return self.text_projection(text_outputs.last_hidden_state), attention_mask > 0


def encode_concepts(model, processor, classes):
    print(f"[Encode] {len(classes)} class(es): {classes}")
    embeds, masks = [], []
    dev = next(model.parameters()).device
    for cls in classes:
        if "@" in cls:
            label, path = (x.strip() for x in cls.split("@", 1))
            saved = torch.load(os.path.join(ROOT, path))
            embeds.append(saved["text_features"][:1].to(dev, next(model.parameters()).dtype))
            masks.append(saved["text_mask"][:1].to(dev, torch.long))
            print(f"  [+] '{label}'  learned prompt {path}, {int(masks[-1].sum())} tokens")
            continue
        inp = processor(text=cls, return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items()}
        with torch.no_grad():
            out = model.get_text_features(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
            )
        embeds.append(out.pooler_output)
        masks.append(inp["attention_mask"])
        print(f"  [+] '{cls}'  {tuple(out.pooler_output.shape)}")
    return torch.cat(embeds, dim=0), torch.cat(masks, dim=0)


def onnx_to_fp16(fp32_path, fp16_path):
    """TensorRT 11 is strongly typed: the engine precision is the ONNX dtype, so convert the graph, outputs and text inputs included
    (fp32 pixel_values in, fp16 detections out). The converter runs without shape inference (it needs ~7 GB here)
    and then leaves Cast(to=fp32) nodes inside the graph, patched below."""
    import onnx
    from onnx import TensorProto
    from onnxconverter_common import float16
    t0 = time.perf_counter()
    m = onnx.load(fp32_path)
    m = float16.convert_float_to_float16(m, keep_io_types=False, disable_shape_infer=True)
    for nd in m.graph.node:
        if nd.op_type == "Cast":
            for a in nd.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT:
                    a.i = TensorProto.FLOAT16
    for i in m.graph.input:
        if i.name == "pixel_values":
            i.type.tensor_type.elem_type = TensorProto.FLOAT
            for nd in m.graph.node:
                nd.input[:] = ["pixel_values_fp16" if x == "pixel_values" else x for x in nd.input]
            m.graph.node.insert(0, onnx.helper.make_node("Cast", ["pixel_values"], ["pixel_values_fp16"], to=TensorProto.FLOAT16))
    onnx.save(m, fp16_path)
    print(f"[FP16] {fp16_path}  ({os.path.getsize(fp16_path)/1e6:.0f} MB, {time.perf_counter()-t0:.0f}s)")


def run_trtexec(onnx_path, engine_path, shapes, extra_args=()):
    """shapes: {input_name: (min, opt, max)}, each an 'AxBxC' string. Strongly typed: the precision is the ONNX dtype (see onnx_to_fp16)."""
    cmd = ["trtexec", f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--stronglyTyped", "--skipInference"]
    for flag, idx in (("--minShapes", 0), ("--optShapes", 1), ("--maxShapes", 2)):
        if shapes:
            cmd.append(f"{flag}=" + ",".join(f"{n}:{v[idx]}" for n, v in shapes.items()))
    cmd += extra_args
    if not any(a.startswith("--timingCacheFile") for a in extra_args):
        cmd.append(f"--timingCacheFile={os.path.join(ROOT, 'weight', 'timing.cache')}")
    print(f"\n[TRT] {' '.join(cmd)}\n", flush=True)
    t0 = time.perf_counter()
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError("trtexec failed")
    print(f"[TRT] {os.path.basename(engine_path)} built in {time.perf_counter() - t0:.0f}s", flush=True)


def export_onnx(module, dummy, path, input_names, output_names, dynamic_axes, opset):
    print(f"[Export] {path} ...", flush=True)
    with torch.no_grad():
        torch.onnx.export(module, dummy, path, input_names=input_names, output_names=output_names, dynamic_axes=dynamic_axes,
                          opset_version=opset, dynamo=False)
    print(f"[Export] Saved: {path}  ({os.path.getsize(path) / 1e6:.0f} MB)")


def free_memory():
    """Give the freed model back to the OS before trtexec: the 7 GB dev machine otherwise kills this process while it builds."""
    gc.collect()
    torch.cuda.empty_cache()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def load(args):
    token = os.environ.get("HF_TOKEN")
    t0 = time.perf_counter()
    print(f"[Load] {args.checkpoint} ...")
    model = Sam3Model.from_pretrained(args.checkpoint, token=token).to(args.device).eval()
    processor = Sam3Processor.from_pretrained(args.checkpoint, token=token)
    if PRUNE_VIT:
        for attr, k in PRUNE_VIT:
            setattr(model.vision_encoder.backbone.layers[k], attr, Zero(pair=attr == "attention"))
        print(f"[Prune] WARNING: {len(PRUNE_VIT)} ViT sub-blocks are left out: " + ", ".join(f"{a}:{k}" for a, k in PRUNE_VIT))
    print(f"[Load] {time.perf_counter() - t0:.1f}s")
    return model, processor


PROMPT_FREE = "object@prompts/object.pt"
BAKED_CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "sam3-edge", "baked")


def template_key(args, n):
    import hashlib, json, transformers
    h = hashlib.sha256()
    for f in ("export.py", "fix.py"):
        with open(os.path.join(ROOT, f), "rb") as fh:
            h.update(fh.read())
    h.update(json.dumps([args.checkpoint, args.imgsz, n, args.opset, args.cfg["fix"], args.cfg["prune"], fix.VIT_WINDOW, fix.GLOBAL_ROPE,
                         transformers.__version__, torch.__version__], default=str).encode())
    return h.hexdigest()[:16]


def bake_text(template, out, text_features, text_mask):
    import shutil
    import onnx
    from onnx import numpy_helper
    t0 = time.perf_counter()
    tail = onnx.ModelProto(graph=onnx.GraphProto(initializer=[numpy_helper.from_array(text_features.astype("float16"), "text_features"),
                                                               numpy_helper.from_array(text_mask.astype(bool), "text_mask")]))
    shutil.copyfile(template, out)
    with open(out, "ab") as f:
        f.write(tail.SerializeToString())
    print(f"[Bake] {out} from {template}  ({time.perf_counter() - t0:.0f}s)")


def shell_key(args):
    import hashlib, json, tensorrt
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = ""
    return hashlib.sha256(json.dumps([tensorrt.__version__, gpu, args.min_batch, args.opt_batch, args.max_batch, args.trt_args]).encode()).hexdigest()[:12]


def start_refit(shell, engine_path, tdir, text_features, text_mask):
    import numpy as np
    npz = os.path.join(tdir, "text.npz")
    np.savez(npz, text_features=text_features, text_mask=text_mask)
    print(f"[Shell] reuse {shell}")
    return subprocess.Popen([sys.executable, os.path.join(ROOT, "refit.py"), "refit", shell, engine_path, npz]), npz


def finish_refit(job):
    proc, npz = job
    if proc.wait():
        raise RuntimeError("refit failed")
    os.remove(npz)


def build_baked(args, onnx_path, engine_path, tdir, text_features, text_mask):
    """A refit of the cached shell engine of this template (refit.py): the shell is built once per template, batch profile, trt_args, TensorRT and GPU,
    with the class text refittable; each class set then takes seconds instead of a build. Falls back to trtexec when trt_args has a flag refit.py does not
    translate. With the shell already there, export_baked starts the refit before writing the ONNX instead (start_refit)."""
    S, mn, op, mx = args.imgsz, args.min_batch, args.opt_batch, args.max_batch
    shell = os.path.join(tdir, f"shell_{shell_key(args)}.engine")
    tool = [sys.executable, os.path.join(ROOT, "refit.py")]
    if not os.path.exists(shell):
        rc = subprocess.run(tool + ["build", onnx_path, shell, "--batch", str(mn), str(op), str(mx), "--size", str(S), "--trt-args", args.trt_args]).returncode
        if rc == 2:
            return run_trtexec(onnx_path, engine_path, {"pixel_values": (f"{mn}x3x{S}x{S}", f"{op}x3x{S}x{S}", f"{mx}x3x{S}x{S}")}, shlex.split(args.trt_args))
        if rc:
            raise RuntimeError("shell build failed")
    finish_refit(start_refit(shell, engine_path, tdir, text_features, text_mask))


def export_baked(args):
    if not args.classes:
        args.classes = args.cfg["classes"] = [PROMPT_FREE]
    out_dir = args.output_dir or config.engine_dir(args.cfg)
    os.makedirs(out_dir, exist_ok=True)
    onnx_path, engine_path = os.path.join(out_dir, "sam3.onnx"), os.path.join(out_dir, "sam3.engine")
    model, processor = load(args)
    text_embeds, attn_masks = encode_concepts(model, processor, args.classes)
    n = len(args.classes)
    tdir = os.path.join(BAKED_CACHE, template_key(args, n))
    template = os.path.join(tdir, "sam3.onnx")
    if os.path.exists(template):
        print(f"[Template] reuse {template}")
        del model
    else:
        os.makedirs(tdir, exist_ok=True)
        wrapper = TemplateSam3Wrapper(model, n, args.imgsz).to(args.device).eval()
        dummy = (torch.randn(1, 3, args.imgsz, args.imgsz, device=args.device), text_embeds, attn_masks > 0)
        with torch.no_grad():
            detections, masks = wrapper(*dummy)
        print(f"[Check] detections {tuple(detections.shape)} expect [1,{n * Q},6]; masks {tuple(masks.shape)}; "
              f"scores [{detections[0, :, 4].min():.3f}, {detections[0, :, 4].max():.3f}]; masks [{masks.min():.3f}, {masks.max():.3f}]")
        tmp = os.path.join(tdir, "sam3.tmp.onnx")
        export_onnx(wrapper, dummy, tmp, ["pixel_values", "text_features", "text_mask"], ["detections", "masks"],
                    {"pixel_values": {0: "batch"}, "detections": {0: "batch"}, "masks": {0: "batch"}}, args.opset)
        del wrapper, model, detections, masks
        free_memory()
        onnx_to_fp16(tmp, tmp)
        os.replace(tmp, template)
    free_memory()
    text_features, text_mask = text_embeds.float().cpu().numpy(), (attn_masks > 0).cpu().numpy()
    shell = os.path.join(tdir, f"shell_{shell_key(args)}.engine")
    job = start_refit(shell, engine_path, tdir, text_features, text_mask) if not args.skip_trt and os.path.exists(shell) else None
    bake_text(template, onnx_path, text_features, text_mask)
    free_memory()

    config.write_manifest(args.cfg, out_dir)
    if not args.skip_trt and job:
        finish_refit(job)
    elif not args.skip_trt:
        build_baked(args, onnx_path, engine_path, tdir, text_features, text_mask)


def export_text_encoder(model, processor, args, out_dir):
    text_wrapper = TextEncoderWrapper(model).to(args.device).eval()
    dummy_prompt = processor(text="dog", return_tensors="pt")
    ids, amask = dummy_prompt["input_ids"].to(args.device), dummy_prompt["attention_mask"].to(args.device)
    with torch.no_grad():
        text_features, text_mask = text_wrapper(ids, amask)
    print(f"[Check] text_features {tuple(text_features.shape)} text_mask {tuple(text_mask.shape)} (CTX_LEN={CTX_LEN})")
    text_onnx = os.path.join(out_dir, "text_encoder.onnx")
    export_onnx(text_wrapper, (ids, amask), text_onnx, ["input_ids", "attention_mask"], ["text_features", "text_mask"],
                {n: {0: "batch"} for n in ("input_ids", "attention_mask", "text_features", "text_mask")}, args.opset)
    return text_wrapper, text_onnx, text_features, text_mask


def export_encoder(args, model, processor):
    out_dir = config.encoder_dir()
    engine = os.path.join(out_dir, "text_encoder.engine")
    if os.path.exists(engine):
        print(f"[Encoder] reuse {engine}")
        return
    os.makedirs(out_dir, exist_ok=True)
    _, text_onnx, _, _ = export_text_encoder(model, processor, args, out_dir)
    free_memory()
    onnx_to_fp16(text_onnx, text_onnx)
    if not args.skip_trt:
        B = config.ENCODER_BATCH
        run_trtexec(text_onnx, engine, {"input_ids": ("1x32", f"{B}x32", f"{B}x32"), "attention_mask": ("1x32", f"{B}x32", f"{B}x32")},
                    shlex.split(args.trt_args))


def export_text(args):
    out_dir = args.output_dir or config.engine_dir(args.cfg)
    os.makedirs(out_dir, exist_ok=True)
    onnx_path, engine_path = os.path.join(out_dir, "sam3.onnx"), os.path.join(out_dir, "sam3.engine")
    model, processor = load(args)
    export_encoder(args, model, processor)
    K, S = args.slots, args.imgsz
    core = DynamicVisionDecoderWrapper(model, args.device, S, K=K).to(args.device).eval()
    image = torch.randn(1, 3, S, S, device=args.device)
    text = (torch.randn(K, CTX_LEN, 256, device=args.device), torch.ones(K, CTX_LEN, dtype=torch.bool, device=args.device))
    with torch.no_grad():
        feats = core.vision_enc(image)
    batch = {n: {0: "batch"} for n in ["pixel_values", *FPN, "detections", "masks"]}
    part = lambda name: os.path.join(out_dir, f"part_{name}.onnx")
    sizes = slot_sizes(K)
    parts = {k: part(f"slots{k}") for k in ([0] if len(sizes) > 1 else []) + sizes}
    for k, path in parts.items():
        export_onnx(SlotBranch(core, k).eval(), (*feats, *text), path, [*FPN, "text_features", "text_mask"], ["detections", "masks"], batch, args.opset)
    export_onnx(core.vision_enc, image, part("vit"), ["pixel_values"], FPN, batch, args.opset)
    del core, model, feats
    free_memory()
    for path in (part("vit"), *parts.values()):
        onnx_to_fp16(path, path)
        free_memory()
    merge_text(part("vit"), parts, onnx_path, K)
    for path in (part("vit"), *parts.values()):
        os.remove(path)
    free_memory()
    config.write_manifest(args.cfg, out_dir)
    if not args.skip_trt:
        mn, op, mx = args.min_batch, args.opt_batch, args.max_batch
        run_trtexec(onnx_path, engine_path, {"pixel_values": (f"{mn}x3x{S}x{S}", f"{op}x3x{S}x{S}", f"{mx}x3x{S}x{S}")},
                    shlex.split(args.trt_args) + [f"--staticPlugins={PLUGIN_LIB}"])
    import shutil
    shutil.copyfile(PLUGIN_LIB, os.path.join(out_dir, "libovd_text.so"))
    print(f"[Plugin] {os.path.join(out_dir, 'libovd_text.so')}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="export config, e.g. configs/baked.txt")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a key of [export], e.g. --set classes=truck,car --set fix=false")
    p.add_argument("--skip-trt", action="store_true", help="only write the ONNX files")
    p.add_argument("--output-dir", help="default: weight/sam3_{imgsz}_baked_{classes} or sam3_{imgsz}_text{slots}, [_pruned][_stock]/")
    a = p.parse_args()
    cfg = config.read(a.config, a.set)
    return types.SimpleNamespace(cfg=cfg, skip_trt=a.skip_trt, output_dir=a.output_dir, **{k: v for k, v in cfg.items() if k != "path"})


def main():
    global PRUNE_VIT
    args = parse_args()
    fix.set_fix(args.fix)
    PRUNE_VIT = args.prune
    if not args.fix:
        print("[Config] fix = false: stock SAM3 (no DETR frame, 24-patch windows padded, global RoPE squeezed into the trained span)")
    {"baked": export_baked, "text": export_text}[args.mode](args)


if __name__ == "__main__":
    main()

