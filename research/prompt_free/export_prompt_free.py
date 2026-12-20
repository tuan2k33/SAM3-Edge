#!/usr/bin/env python3
"""Prompt-free SAM3 (parked research, research/NOTES.md section 4): the SAM3 tracker segments everything from a grid of points, no text, no class.
pixel_values [1,3,S,S] fp32 -> detections [1,3P,6] (x1 y1 x2 y2 score cls_id = 0; box = the mask's extent, score = the tracker's predicted IoU)
+ masks [1,3P,S/14*4,S/14*4] probabilities, 3 masks per point at the decoder's resolution, batch 1. The raw output needs the host post-process
of infer_prompt_free.py; it is not an engine of the contract ovd/1 (no manifest.json) and no pipeline runs it.
Shares the ViT, the fixes (fix.py), the FP16 conversion and trtexec with export.py.

    HF_HUB_OFFLINE=1 python research/prompt_free/export_prompt_free.py [--imgsz 420] [--grid-stride 2] [--stock] [--skip-trt] [--output-dir DIR]
      -> weight/sam3_{imgsz}_prompt-free[_stock]/sam3.{onnx,engine}
"""
import argparse
import os
import shlex
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import export as E
import fix

PATCH = 14


class PromptFreeWrapper(nn.Module):
    """pixel_values [1,3,S,S] -> detections [1,N,6] (x1 y1 x2 y2 score cls_id = 0, pixels; box = the mask's extent, score = the tracker's predicted IoU)
    + masks [1,N,mask_size,mask_size] probabilities. The SAM3 tracker segments everything: one point per `stride` patches goes through its prompt encoder and
    mask decoder (P = (S/14/stride)^2 points, their prompt embeddings are constants). all_masks keeps the 3 masks of every point (N = 3P), otherwise the best
    one (N = P). No NMS: overlapping masks are for the consumer to suppress.
    Batch 1: the mask decoder repeats the sparse prompts per image. The ViT is the detector's (shared in the checkpoint), the neck is the tracker's own."""

    def __init__(self, tracker, device, imgsz, stride, all_masks=False, mask_size=E.MASK_SIZE):
        super().__init__()
        self.S, self.all_masks, self.mask_size = imgsz, all_masks, mask_size
        self.enc = E._VisionEncoder(types.SimpleNamespace(vision_encoder=tracker.vision_encoder), device, imgsz)
        md, pe = tracker.mask_decoder, tracker.prompt_encoder
        self.conv_s0, self.conv_s1, self.mask_decoder = md.conv_s0, md.conv_s1, md
        self.register_buffer("no_memory", tracker.no_memory_embedding.detach().view(1, -1, 1, 1))
        G = imgsz // 14
        pe.image_embedding_size, pe.input_image_size = (G, G), imgsz
        self.register_buffer("pos", tracker.get_image_wide_positional_embeddings().detach())
        c = torch.arange(stride // 2, G, stride)
        ys, xs = torch.meshgrid(c, c, indexing="ij")
        pts = (torch.stack([xs, ys], -1).reshape(1, -1, 1, 2).float() * 14 + 6.5).to(device)
        with torch.no_grad():
            sparse, dense = pe(input_points=pts, input_labels=torch.ones(1, pts.shape[1], 1, dtype=torch.int, device=device), input_boxes=None, input_masks=None)
        self.register_buffer("sparse", sparse.detach()); self.register_buffer("dense", dense.detach())
        self.register_buffer("scale", torch.tensor(float(imgsz)))

    def forward(self, pixel_values):
        fpn, _ = self.enc._encode(pixel_values)
        masks, iou, _, _ = self.mask_decoder(
            image_embeddings=fpn[2] + self.no_memory, image_positional_embeddings=self.pos, sparse_prompt_embeddings=self.sparse,
            dense_prompt_embeddings=self.dense, multimask_output=True, high_resolution_features=[self.conv_s0(fpn[0]), self.conv_s1(fpn[1])])
        h, w = masks.shape[-2:]
        if self.all_masks:
            m, score = masks.flatten(1, 2), iou.flatten(1, 2)
        else:
            best = iou.argmax(-1, keepdim=True)
            m = masks.gather(2, best[..., None, None].expand(-1, -1, 1, h, w))[:, :, 0]
            score = iou.gather(2, best)[..., 0]
        inside = m > 0
        cols, rows = inside.any(2), inside.any(3)
        ix, iy = torch.arange(w, device=m.device).float(), torch.arange(h, device=m.device).float()
        big = float(max(h, w))
        x1, x2 = torch.where(cols, ix, big).amin(-1), torch.where(cols, ix + 1, -1.0).amax(-1)
        y1, y2 = torch.where(rows, iy, big).amin(-1), torch.where(rows, iy + 1, -1.0).amax(-1)
        valid = cols.any(-1)
        box = torch.stack([x1 / w, y1 / h, x2 / w, y2 / h], -1).clamp(0, 1) * self.scale
        det = torch.cat([box, (score * valid)[..., None], torch.zeros_like(score)[..., None]], -1)
        ms = self.mask_size
        return det, F.interpolate(m.flatten(0, 1)[:, None], size=(ms, ms), mode="bilinear").sigmoid().view(1, -1, ms, ms)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imgsz", type=int, default=420)
    p.add_argument("--grid-stride", type=int, default=2, help="one point per this many patches per side")
    p.add_argument("--checkpoint", default="facebook/sam3")
    p.add_argument("--device", default="cpu")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--stock", action="store_true", help="fix = false: stock SAM3 windows and RoPE")
    p.add_argument("--trt-args", default="")
    p.add_argument("--skip-trt", action="store_true", help="only write the ONNX")
    p.add_argument("--output-dir")
    a = p.parse_args()
    S = a.imgsz - a.imgsz % PATCH
    fix.set_fix(not a.stock)
    out_dir = a.output_dir or os.path.join(ROOT, "weight", f"sam3_{S}_prompt-free" + ("_stock" if a.stock else ""))
    os.makedirs(out_dir, exist_ok=True)
    onnx_path, engine_path = os.path.join(out_dir, "sam3.onnx"), os.path.join(out_dir, "sam3.engine")
    from transformers.models.sam3_tracker import Sam3TrackerModel
    print(f"[Load] {a.checkpoint} (tracker) ...")
    tracker = Sam3TrackerModel.from_pretrained(a.checkpoint, token=os.environ.get("HF_TOKEN")).float().to(a.device).eval()
    wrapper = PromptFreeWrapper(tracker, a.device, S, a.grid_stride, all_masks=True, mask_size=S // PATCH * 4).to(a.device).eval()
    dummy = torch.randn(1, 3, S, S, device=a.device)
    with torch.no_grad():
        detections, masks = wrapper(dummy)
    print(f"[Check] detections {tuple(detections.shape)} masks {tuple(masks.shape)}; scores [{detections[0, :, 4].min():.3f}, {detections[0, :, 4].max():.3f}]")
    E.export_onnx(wrapper, dummy, onnx_path, ["pixel_values"], ["detections", "masks"], None, a.opset)
    del wrapper, tracker, detections, masks
    E.free_memory()
    E.onnx_to_fp16(onnx_path, onnx_path)
    E.free_memory()
    if not a.skip_trt:
        E.run_trtexec(onnx_path, engine_path, {}, shlex.split(a.trt_args))


if __name__ == "__main__":
    main()
