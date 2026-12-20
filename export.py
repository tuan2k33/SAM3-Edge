#!/usr/bin/env python3
"""
SAM3 (facebook/sam3) -> ONNX -> TensorRT engine; every engine outputs detections AND masks. Everything comes from an export config
(configs/<mode>.txt, section [export]; --set key=value overrides a key). The imgsz != 1008 fixes (fix = true, the default: the two
decoder box patches, the stretched ViT window and one RoPE position per patch; all in fix.py) hold for every mode; fix = false
exports stock SAM3 for comparison (_stock folder). A non-empty prune list (attention:N, mlp:N; written by prune.py) leaves those ViT sub-blocks out
(_pruned folder). The modes are the class modes of the engine contract ovd/1 (README); every engine folder gets manifest.json, read by deepstream-ovd.

  mode = baked   classes baked into the graph (classes = a, b, c): pixel_values -> detections + masks
                   -> weight/sam3_{imgsz}_baked_{classes}/sam3.{onnx,engine}
  mode = text    the classes are a runtime input: text_encoder + vision_decoder engines, built once, no re-export to change classes
                   (k_max class slots per image; unused slots have an all-False text_mask and score 0)
                   -> weight/sam3_{imgsz}_text/{text_encoder,vision_decoder}.{onnx,engine}

Input pixel_values fp32. Outputs (fp16, pixels of the S x S input): detections [B,K*200,6] = x1 y1 x2 y2 score cls_id (cls_id = class slot), masks [B,K*200,36,36] probabilities.
The row of query q of class slot k is k*200 + q.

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
        Hp = Wp = imgsz // ps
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


class DynamicVisionDecoderWrapper(nn.Module):
    """pixel_values [B,3,S,S] + text_features [B,K,32,256] + text_mask [B,K,32]
    -> detections [B,K*200,6] (x1 y1 x2 y2 score cls_id = slot k, pixels) + masks [B,K*200,36,36].
    K = the number of class slots, a constant of the exported graph (a K read from the input shape becomes a dynamic Range node that TensorRT 11 cannot
    import); None reads it from the input, for eager use. The ViT runs once per image; its outputs are repeated K times so the K class slots go through the DETR
    decoder as K batch rows (row b*K+k)."""

    def __init__(self, sam3, device, imgsz, K=None, compact=False):
        super().__init__()
        self.K = K
        self.compact = compact
        self.vision_enc = _VisionEncoderFull(sam3, device, imgsz)
        self.decoder = _DecoderFull(sam3)
        self.mask_embedder = sam3.mask_decoder.mask_embedder
        self.prompt_cross_attn = sam3.mask_decoder.prompt_cross_attn
        self.prompt_cross_attn_norm = sam3.mask_decoder.prompt_cross_attn_norm
        self.pixel_decoder = sam3.mask_decoder.pixel_decoder
        self.instance_proj = sam3.mask_decoder.instance_projection
        self.Hp = self.Wp = imgsz // sam3.vision_encoder.backbone.config.patch_size
        self.register_buffer("scale", torch.tensor([imgsz, imgsz, imgsz, imgsz], dtype=torch.float32))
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

    def forward(self, pixel_values, text_features, text_mask):
        K = self.K or text_features.shape[1]
        fpn2, fpn_pos, fpn0, fpn1 = self.vision_enc(pixel_values)
        valid = text_mask.any(dim=-1)
        if self.compact:
            return self._forward_compact(K, fpn2, fpn_pos, fpn0, fpn1, text_features, text_mask, valid)
        rep = lambda t: t.unsqueeze(1).expand(-1, K, *t.shape[1:]).flatten(0, 1)
        safe_mask = text_mask | (self.first_token & ~valid.unsqueeze(-1))

        text_flat, mask_flat = text_features.flatten(0, 1), safe_mask.flatten(0, 1)
        boxes, logits, dec_queries, enc_hidden, presence = self.decoder(rep(fpn2), rep(fpn_pos), text_flat, mask_flat)
        enc_hidden = self._prompt_cross_attn(enc_hidden, text_flat, mask_flat)
        protos = self._prototypes(rep(fpn0), rep(fpn1), enc_hidden)
        masks = torch.einsum("bqk,bkhw->bqhw", self.mask_embedder(dec_queries), protos).sigmoid()
        masks = F.interpolate(masks, (MASK_SIZE, MASK_SIZE), mode="bilinear", align_corners=False)
        masks = masks.unflatten(0, (-1, K)).flatten(1, 2)

        boxes_px = (boxes.clamp(0.0, 1.0) * self.scale).unflatten(0, (-1, K))
        scores = (logits.sigmoid() * presence.sigmoid()).unflatten(0, (-1, K)) * valid.unsqueeze(-1).float()
        return self._detections(K, boxes_px, scores), masks

    def _detections(self, K, boxes_px, scores):
        cls_id = torch.arange(K, device=scores.device, dtype=scores.dtype).view(1, K, 1).expand_as(scores)
        det = torch.cat([boxes_px, scores.unsqueeze(-1), cls_id.unsqueeze(-1)], dim=-1)
        return det.flatten(1, 2)

    def _forward_compact(self, K, fpn2, fpn_pos, fpn0, fpn1, text_features, text_mask, valid):
        """Only the used class slots (rows with any visible token) go through the DETR encoder, decoder and mask head; the results are scattered back
        into the fixed [B, K*200] layout, empty slots stay zero (score 0); when every slot is empty slot 0 still runs (a zero-row batch fails in TensorRT) and is zeroed."""
        B = fpn2.shape[0]
        vflat = valid.flatten()
        run = vflat | ((torch.arange(B * K, device=vflat.device) == 0) & ~vflat.any())
        idx = run.nonzero().squeeze(1)
        img = idx // K
        text_flat = text_features.flatten(0, 1).index_select(0, idx)
        mask_flat = text_mask.flatten(0, 1).index_select(0, idx)
        mask_flat = mask_flat | (self.first_token & ~vflat.index_select(0, idx).unsqueeze(-1))
        boxes, logits, dec_queries, enc_hidden, presence = self.decoder(
            fpn2.index_select(0, img), fpn_pos.expand(B, -1, -1, -1).index_select(0, img), text_flat, mask_flat)
        enc_hidden = self._prompt_cross_attn(enc_hidden, text_flat, mask_flat)
        protos = self._prototypes(fpn0.index_select(0, img), fpn1.index_select(0, img), enc_hidden)
        masks = torch.einsum("bqk,bkhw->bqhw", self.mask_embedder(dec_queries), protos).sigmoid()
        masks = F.interpolate(masks, (MASK_SIZE, MASK_SIZE), mode="bilinear", align_corners=False)
        boxes_px = boxes.clamp(0.0, 1.0) * self.scale
        scores = logits.sigmoid() * presence.sigmoid()
        Q = scores.shape[1]
        zero = lambda *shape: torch.zeros(B * K, *shape, dtype=masks.dtype, device=masks.device)
        keep = vflat.to(masks.dtype).view(B * K, 1)
        masks = (zero(Q, MASK_SIZE, MASK_SIZE).index_copy(0, idx, masks) * keep.view(B * K, 1, 1, 1)).unflatten(0, (B, K)).flatten(1, 2)
        boxes_px = (zero(Q, 4).index_copy(0, idx, boxes_px.to(masks.dtype)) * keep.view(B * K, 1, 1)).unflatten(0, (B, K))
        scores = (zero(Q).index_copy(0, idx, scores.to(masks.dtype)) * keep).unflatten(0, (B, K))
        return self._detections(K, boxes_px, scores), masks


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
    cmd = ["trtexec", f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--stronglyTyped"]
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


def export_baked(args):
    assert args.classes, "baked needs classes (in the config or --set classes=a,b)"
    out_dir = args.output_dir or config.engine_dir(args.cfg)
    os.makedirs(out_dir, exist_ok=True)
    onnx_path, engine_path = os.path.join(out_dir, "sam3.onnx"), os.path.join(out_dir, "sam3.engine")
    model, processor = load(args)
    text_embeds, attn_masks = encode_concepts(model, processor, args.classes)

    wrapper = Sam3Wrapper(model, text_embeds, attn_masks, args.imgsz).to(args.device).eval()
    dummy = torch.randn(1, 3, args.imgsz, args.imgsz, device=args.device)
    with torch.no_grad():
        detections, masks = wrapper(dummy)
    nc = len(args.classes)
    print(f"[Check] detections {tuple(detections.shape)} expect [1,{nc * Q},6]; masks {tuple(masks.shape)}; "
          f"scores [{detections[0, :, 4].min():.3f}, {detections[0, :, 4].max():.3f}]; masks [{masks.min():.3f}, {masks.max():.3f}]")
    export_onnx(wrapper, dummy, onnx_path, ["pixel_values"], ["detections", "masks"],
                {"pixel_values": {0: "batch"}, "detections": {0: "batch"}, "masks": {0: "batch"}}, args.opset)
    del wrapper, model, detections, masks
    free_memory()
    onnx_to_fp16(onnx_path, onnx_path)
    free_memory()

    config.write_manifest(args.cfg, out_dir)
    if not args.skip_trt:
        S, mn, op, mx = args.imgsz, args.min_batch, args.opt_batch, args.max_batch
        run_trtexec(onnx_path, engine_path, {"pixel_values": (f"{mn}x3x{S}x{S}", f"{op}x3x{S}x{S}", f"{mx}x3x{S}x{S}")}, shlex.split(args.trt_args))


def export_text(args):
    out_dir = args.output_dir or config.engine_dir(args.cfg)
    os.makedirs(out_dir, exist_ok=True)
    model, processor = load(args)
    S, K, B = args.imgsz, args.k_max, args.max_batch

    text_wrapper = TextEncoderWrapper(model).to(args.device).eval()
    dummy_prompt = processor(text="dog", return_tensors="pt")
    ids, amask = dummy_prompt["input_ids"].to(args.device), dummy_prompt["attention_mask"].to(args.device)
    with torch.no_grad():
        text_features, text_mask = text_wrapper(ids, amask)
    print(f"[Check] text_features {tuple(text_features.shape)} text_mask {tuple(text_mask.shape)} (CTX_LEN={CTX_LEN})")
    text_onnx = os.path.join(out_dir, "text_encoder.onnx")
    export_onnx(text_wrapper, (ids, amask), text_onnx, ["input_ids", "attention_mask"], ["text_features", "text_mask"],
                {n: {0: "batch"} for n in ("input_ids", "attention_mask", "text_features", "text_mask")}, args.opset)

    vision_wrapper = DynamicVisionDecoderWrapper(model, args.device, S, K=K, compact=args.compact_slots).to(args.device).eval()
    dummy_pixels = torch.randn(1, 3, S, S, device=args.device)
    text_features = text_features.unsqueeze(1).expand(-1, K, -1, -1).contiguous()
    text_mask = text_mask.unsqueeze(1).expand(-1, K, -1).contiguous()
    text_mask[:, K // 2:] = False
    with torch.no_grad():
        detections, masks = vision_wrapper(dummy_pixels, text_features, text_mask)
    assert torch.isfinite(detections).all() and torch.isfinite(masks).all(), "non-finite output (unused-slot handling broken)"
    print(f"[Check] detections {tuple(detections.shape)} masks {tuple(masks.shape)}")
    vision_onnx = os.path.join(out_dir, "vision_decoder.onnx")
    export_onnx(vision_wrapper, (dummy_pixels, text_features, text_mask), vision_onnx, ["pixel_values", "text_features", "text_mask"],
                ["detections", "masks"],
                {"pixel_values": {0: "batch"}, "text_features": {0: "batch", 1: "slots"}, "text_mask": {0: "batch", 1: "slots"},
                 "detections": {0: "batch", 1: "queries"}, "masks": {0: "batch", 1: "queries"}}, args.opset)
    del vision_wrapper, text_wrapper, model
    free_memory()
    for p in (text_onnx, vision_onnx):
        onnx_to_fp16(p, p)
        free_memory()
    config.write_manifest(args.cfg, out_dir)

    if not args.skip_trt:
        extra = shlex.split(args.trt_args)
        run_trtexec(text_onnx, text_onnx.replace(".onnx", ".engine"),
                    {"input_ids": ("1x32", f"{B}x32", f"{B}x32"), "attention_mask": ("1x32", f"{B}x32", f"{B}x32")}, extra)
        run_trtexec(vision_onnx, vision_onnx.replace(".onnx", ".engine"),
                    {"pixel_values": (f"1x3x{S}x{S}", f"{B}x3x{S}x{S}", f"{B}x3x{S}x{S}"),
                     "text_features": (f"1x{K}x32x256", f"{B}x{K}x32x256", f"{B}x{K}x32x256"),
                     "text_mask": (f"1x{K}x32", f"{B}x{K}x32", f"{B}x{K}x32")}, extra)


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

