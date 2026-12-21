#!/usr/bin/env python3
"""
SAM3 (facebook/sam3) -> ONNX -> TensorRT engine; every engine outputs detections AND masks. Everything comes from an export config
(configs/<mode>.txt, section [export]; --set key=value overrides a key). The imgsz != 1008 fixes (fix = true, the default: the two
decoder box patches, the stretched ViT window and one RoPE position per patch; all in fix.py) hold for every mode; fix = false
exports stock SAM3 for comparison (_stock folder). A non-empty prune list (attention:N, mlp:N; written by prune.py) leaves those ViT sub-blocks out
(_pruned folder). The modes are the class modes of the engine contract (README: ovd/1 baked, ovd/2 text); every engine folder gets manifest.json, read by deepstream-ovd.

  mode = baked   classes baked into the graph (classes = a, b, c): pixel_values -> detections + masks
                   -> weight/sam3_{imgsz}_baked_{classes}/sam3.{onnx,engine}
  mode = text    the classes are a runtime input, no re-export to change them; the model is split in three engines (contract ovd/2)
                   -> weight/sam3_{imgsz}_text/{vit,head,text_encoder}.{onnx,engine}
                   vit.engine: pixel_values -> fpn0, fpn1, fpn2 (once per image); head.engine: fpn0-2 + text_features + text_mask per row ->
                   detections [R,200,6] + masks [R,200,36,36] (a row = one image x one class, R <= max_rows, class column 0: the host sets it);
                   text_encoder.engine: input_ids + attention_mask -> text_features + text_mask (run when the classes change)

baked: pixel_values fp32. Outputs (fp16, pixels of the S x S input): detections [B,N*200,6] = x1 y1 x2 y2 score cls_id (cls_id = class index), masks [B,N*200,36,36]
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


def hw(imgsz):
    return (imgsz, imgsz) if isinstance(imgsz, int) else (imgsz[1], imgsz[0])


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
        Hp, Wp = (n // ps for n in hw(imgsz))
        self.Hp, self.Wp = Hp, Wp
        D = bb.config.hidden_size

        fix.apply_vit(bb, Hp, Wp, device)

        orig = bb.embeddings.position_embeddings.data
        n0   = int(orig.shape[1] ** 0.5)
        pe   = orig.reshape(1, n0, n0, D).permute(0, 3, 1, 2)
        rh   = Hp // n0 + 1
        rw   = Wp // n0 + 1
        pe   = pe.tile([1, 1, rh, rw])[:, :, :Hp, :Wp]
        pe   = pe.permute(0, 2, 3, 1).reshape(1, Hp * Wp, D)
        self.register_buffer("vit_pos_embed", pe.to(device))

        npf  = sam3.vision_encoder.neck.config.fpn_hidden_size // 2
        pos2 = _sine_pos_enc(1, Hp, Wp, torch.device(device), torch.float32, npf)
        self.register_buffer("fpn_pos_2", pos2)

    def _encode(self, images: torch.Tensor):
        B   = images.shape[0]
        emb = self.patch_embed(images) + self.vit_pos_embed
        emb = self.dropout(emb)
        hs  = self.layer_norm(emb.view(B, self.Hp, self.Wp, -1))
        for layer in self.layers:
            hs = layer(hs)
        spatial = (hs.view(B, self.Hp * self.Wp, -1)
                     .view(B, self.Hp, self.Wp, -1)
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

    @staticmethod
    def _inv_sigmoid(x, eps=1e-3):
        x = x.clamp(min=0, max=1)
        return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))

    @staticmethod
    def _cxcywh_to_xyxy(x):
        cx, cy, w, h = x.unbind(-1)
        return torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], dim=-1)

    def _decode(self, fpn_feat_2, fpn_pos_2, text_features, text_mask):
        enc = self.detr_encoder(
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
        H, W = hw(imgsz)
        self.Hp, self.Wp = H // sam3.vision_encoder.backbone.config.patch_size, W // sam3.vision_encoder.backbone.config.patch_size
        self.register_buffer("scale", torch.tensor([W, H, W, H], dtype=torch.float32))
        self.register_buffer("first_token", torch.arange(CTX_LEN) == 0)

    def _prompt_cross_attn(self, enc_hidden, text_features, text_mask):
        normed = self.prompt_cross_attn_norm(enc_hidden)
        mask = create_bidirectional_mask(config=self.prompt_cross_attn.config, inputs_embeds=normed, encoder_hidden_states=text_features,
                                         attention_mask=text_mask)
        att, _ = self.prompt_cross_attn(query=normed, key=text_features, value=text_features, attention_mask=mask)
        return enc_hidden + att

    def _prototypes(self, fpn0, fpn1, enc_hidden):
        B = fpn0.shape[0]
        enc_vis = enc_hidden[:, :self.Hp * self.Wp, :].transpose(1, 2).reshape(B, -1, self.Hp, self.Wp)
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


class BackboneWrapper(_VisionEncoderFull):
    """split, engine vit.engine: pixel_values [B,3,S,S] -> fpn0 [B,256,4Hp,4Hp], fpn1 [B,256,2Hp,2Hp], fpn2 [B,256,Hp,Hp]."""

    def forward(self, pixel_values):
        fpn2, _, fpn0, fpn1 = super().forward(pixel_values)
        return fpn0, fpn1, fpn2


class HeadWrapper(_Head):
    """split, engine head.engine: fpn0/fpn1/fpn2 [R,...] + text_features [R,32,256] + text_mask [R,32] -> detections [R,200,6] (class column 0, the host
    sets it from the row) + masks [R,200,36,36]. fpn_pos is a constant."""

    def __init__(self, sam3, device, imgsz):
        super().__init__(sam3, device, imgsz)
        npf = sam3.vision_encoder.neck.config.fpn_hidden_size // 2
        self.register_buffer("fpn_pos_2", _sine_pos_enc(1, self.Hp, self.Wp, torch.device(device), torch.float32, npf))

    def forward(self, fpn0, fpn1, fpn2, text_features, text_mask):
        boxes_px, scores, masks = self.rows(fpn2, self.fpn_pos_2.expand(fpn2.shape[0], -1, -1, -1), fpn0, fpn1, text_features, text_mask)
        det = torch.cat([boxes_px, scores.unsqueeze(-1), torch.zeros_like(scores).unsqueeze(-1)], dim=-1)
        return det, masks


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


class _ExternalText(torch.autograd.Function):
    """ONNX node OvdExternalText (plugin/external_text.cpp): text_features [K,32,256] fp16 + text_mask [K,32] bool copied on every run from the buffer the
    host fills with ovd_set_text, and gen [1] fp16, the generation of those features (ovd_text_version() % 8); dynamic adds a size tensor before gen and gives
    k rows (k set at runtime, at most K). Eager: zeros."""

    @staticmethod
    def forward(ctx, anchor, K, dynamic):
        return anchor.new_zeros(K, CTX_LEN, 256), torch.zeros(K, CTX_LEN, dtype=torch.bool, device=anchor.device), anchor.new_zeros(1)

    @staticmethod
    def symbolic(g, anchor, K, dynamic):
        outs = g.op("ovd::OvdExternalText", anchor, k_i=K, dynamic_i=int(dynamic), plugin_version_s="2", plugin_namespace_s="", outputs=4 if dynamic else 3)
        feat, mask, gen = outs[0], outs[1], outs[-1]
        rows = None if dynamic else K
        feat.setType(anchor.type().with_sizes([rows, CTX_LEN, 256]))
        mask.setType(anchor.type().with_dtype(torch.bool).with_sizes([rows, CTX_LEN]))
        gen.setType(anchor.type().with_sizes([1]))
        return feat, mask, gen


class ExternalSam3Wrapper(nn.Module):
    """baked with external text (classes = external:K[:dynamic]): Sam3Wrapper with the constants replaced by the OvdExternalText plugin, so the classes change
    at runtime without a rebuild. The class column carries the generation tag: slot + K * gen (gen = ovd_text_version() % 8 of the features this run read),
    so the host names a detection from the classes it was computed with. dynamic: the DETR runs B*k rows for the k classes set, the outputs are padded back
    to K slots (zero scores)."""

    def __init__(self, sam3, imgsz, K, dynamic):
        super().__init__()
        self.core = DynamicVisionDecoderWrapper(sam3, str(next(sam3.parameters()).device), imgsz, K=None if dynamic else K)
        self.K, self.dynamic = K, dynamic
        self.register_buffer("anchor", torch.zeros(1))
        self.register_buffer("cls_ids", torch.arange(K, dtype=torch.float32))

    def forward(self, pixel_values):
        B = pixel_values.shape[0]
        feat, mask, gen = _ExternalText.apply(self.anchor, self.K, self.dynamic)
        tag = torch.cat([gen.new_zeros(5), gen * self.K])
        if not self.dynamic:
            det, masks = self.core(pixel_values, feat.unsqueeze(0).expand(B, -1, -1, -1), mask.unsqueeze(0).expand(B, -1, -1))
            return det + tag, masks
        k = feat.shape[0]
        c = self.core
        rep = lambda t: t.unsqueeze(1).expand(-1, k, *t.shape[1:]).flatten(0, 1)
        fpn2, fpn_pos, fpn0, fpn1 = c.vision_enc(pixel_values)
        tf = feat.unsqueeze(0).expand(B, -1, -1, -1).flatten(0, 1)
        tm = mask.unsqueeze(0).expand(B, -1, -1).flatten(0, 1)
        boxes_px, scores, masks = c.rows(rep(fpn2), rep(fpn_pos), rep(fpn0), rep(fpn1), tf, tm)
        boxes_px, scores = boxes_px.unflatten(0, (B, k)), scores.unflatten(0, (B, k))
        cls_id = self.cls_ids[:k].to(scores.dtype).view(1, -1, 1).expand_as(scores)
        det = torch.cat([boxes_px, scores.unsqueeze(-1), cls_id.unsqueeze(-1)], dim=-1)
        pad = self.K - k
        det = F.pad(det, (0, 0, 0, 0, 0, pad)) + tag
        masks = F.pad(masks.unflatten(0, (B, k)), (0, 0, 0, 0, 0, 0, 0, pad))
        return det.flatten(1, 2), masks.flatten(1, 2)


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
    (H, W), mn, op, mx = hw(args.imgsz), args.min_batch, args.opt_batch, args.max_batch
    shell = os.path.join(tdir, f"shell_{shell_key(args)}.engine")
    tool = [sys.executable, os.path.join(ROOT, "refit.py")]
    if not os.path.exists(shell):
        rc = subprocess.run(tool + ["build", onnx_path, shell, "--batch", str(mn), str(op), str(mx), "--hw", str(H), str(W), "--trt-args", args.trt_args]).returncode
        if rc == 2:
            return run_trtexec(onnx_path, engine_path, {"pixel_values": (f"{mn}x3x{H}x{W}", f"{op}x3x{H}x{W}", f"{mx}x3x{H}x{W}")}, shlex.split(args.trt_args))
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
    ext = config.external(args.classes)
    if ext:
        wrapper = ExternalSam3Wrapper(model, args.imgsz, *ext).to(args.device).eval()
        dummy = torch.randn(1, 3, *hw(args.imgsz), device=args.device)
        with torch.no_grad():
            detections, masks = wrapper(dummy)
        print(f"[Check] detections {tuple(detections.shape)} expect [1,{ext[0] * Q},6]; masks {tuple(masks.shape)}")
        export_onnx(wrapper, dummy, onnx_path, ["pixel_values"], ["detections", "masks"],
                    {"pixel_values": {0: "batch"}, "detections": {0: "batch"}, "masks": {0: "batch"}}, args.opset)
        del wrapper, model, detections, masks
        free_memory()
        onnx_to_fp16(onnx_path, onnx_path)
    else:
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
            dummy = (torch.randn(1, 3, *hw(args.imgsz), device=args.device), text_embeds, attn_masks > 0)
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
    if not args.skip_trt and not ext and job:
        finish_refit(job)
    elif not args.skip_trt and not ext:
        build_baked(args, onnx_path, engine_path, tdir, text_features, text_mask)
    elif not args.skip_trt:
        (H, W), mn, op, mx = hw(args.imgsz), args.min_batch, args.opt_batch, args.max_batch
        extra = shlex.split(args.trt_args) + ([f"--staticPlugins={PLUGIN_LIB}"] if ext else [])
        run_trtexec(onnx_path, engine_path, {"pixel_values": (f"{mn}x3x{H}x{W}", f"{op}x3x{H}x{W}", f"{mx}x3x{H}x{W}")}, extra)
    if ext:
        import shutil
        shutil.copyfile(PLUGIN_LIB, os.path.join(out_dir, "libovd_text.so"))
        print(f"[Plugin] {os.path.join(out_dir, 'libovd_text.so')}")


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


def build_text_encoder(args, text_onnx, extra):
    B = args.max_batch
    run_trtexec(text_onnx, text_onnx.replace(".onnx", ".engine"),
                {"input_ids": ("1x32", f"{B}x32", f"{B}x32"), "attention_mask": ("1x32", f"{B}x32", f"{B}x32")}, extra)


def export_text(args):
    out_dir = args.output_dir or config.engine_dir(args.cfg)
    os.makedirs(out_dir, exist_ok=True)
    model, processor = load(args)
    S, R = args.imgsz, args.max_rows

    text_wrapper, text_onnx, text_features, text_mask = export_text_encoder(model, processor, args, out_dir)

    backbone = BackboneWrapper(model, args.device, S).to(args.device).eval()
    head = HeadWrapper(model, args.device, S).to(args.device).eval()
    dummy_pixels = torch.randn(1, 3, *hw(S), device=args.device)
    with torch.no_grad():
        fpn0, fpn1, fpn2 = backbone(dummy_pixels)
        rep = lambda t: t.expand(2, *t.shape[1:]).contiguous()
        tf, tm = text_features.expand(2, -1, -1).contiguous(), text_mask.expand(2, -1).contiguous()
        tm[1] = False
        detections, masks = head(rep(fpn0), rep(fpn1), rep(fpn2), tf, tm)
    assert torch.isfinite(detections).all() and torch.isfinite(masks).all(), "non-finite output (unused-row handling broken)"
    print(f"[Check] fpn {tuple(fpn0.shape)} {tuple(fpn1.shape)} {tuple(fpn2.shape)} detections {tuple(detections.shape)} masks {tuple(masks.shape)}")
    vit_onnx, head_onnx = os.path.join(out_dir, "vit.onnx"), os.path.join(out_dir, "head.onnx")
    export_onnx(backbone, dummy_pixels, vit_onnx, ["pixel_values"], ["fpn0", "fpn1", "fpn2"],
                {n: {0: "batch"} for n in ("pixel_values", "fpn0", "fpn1", "fpn2")}, args.opset)
    export_onnx(head, (rep(fpn0), rep(fpn1), rep(fpn2), tf, tm), head_onnx, ["fpn0", "fpn1", "fpn2", "text_features", "text_mask"],
                ["detections", "masks"], {n: {0: "rows"} for n in ("fpn0", "fpn1", "fpn2", "text_features", "text_mask", "detections", "masks")}, args.opset)
    del backbone, head, text_wrapper, model
    free_memory()
    for p in (text_onnx, vit_onnx, head_onnx):
        onnx_to_fp16(p, p)
        free_memory()
    config.write_manifest(args.cfg, out_dir)

    if not args.skip_trt:
        extra = shlex.split(args.trt_args)
        build_text_encoder(args, text_onnx, extra)
        (H, W), B = hw(S), args.max_batch
        gh, gw = H // 14, W // 14
        run_trtexec(vit_onnx, vit_onnx.replace(".onnx", ".engine"),
                    {"pixel_values": (f"{args.min_batch}x3x{H}x{W}", f"{args.opt_batch}x3x{H}x{W}", f"{B}x3x{H}x{W}")}, extra)
        o = min(args.opt_rows, R)
        feat = lambda n: {"fpn0": f"{n}x256x{4 * gh}x{4 * gw}", "fpn1": f"{n}x256x{2 * gh}x{2 * gw}", "fpn2": f"{n}x256x{gh}x{gw}",
                          "text_features": f"{n}x32x256", "text_mask": f"{n}x32"}
        run_trtexec(head_onnx, head_onnx.replace(".onnx", ".engine"),
                    {k: (feat(1)[k], feat(o)[k], feat(R)[k]) for k in feat(1)}, extra)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="export config, e.g. configs/baked.txt")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a key of [export], e.g. --set classes=truck,car --set fix=false")
    p.add_argument("--skip-trt", action="store_true", help="only write the ONNX files")
    p.add_argument("--output-dir", help="default: weight/sam3_{imgsz}_{mode}[_{classes}][_pruned][_stock]/")
    a = p.parse_args()
    cfg = config.read(a.config, a.set)
    return types.SimpleNamespace(cfg=cfg, skip_trt=a.skip_trt, output_dir=a.output_dir, **{k: v for k, v in cfg.items() if k != "path"})


def main():
    global PRUNE_VIT
    args = parse_args()
    fix.set_fix(args.fix)
    PRUNE_VIT = args.prune
    if not args.fix:
        print("[Config] fix = false: stock SAM3 (no box patches, 24-patch windows padded, global RoPE squeezed into the trained span)")
    {"baked": export_baked, "text": export_text}[args.mode](args)


if __name__ == "__main__":
    main()

