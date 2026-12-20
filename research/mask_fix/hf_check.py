"""Is export.py's wrapper at 1008 with fix off the stock model? Compares the mask logits of transformers' Sam3Model (prompt "person", same pixel_values)
with the wrapper's, with the prompt cross-attention (export.py since 2026-12-20) and without it (export.py before), and checks that the wrapper's
36 x 36 masks are the ones with it. Eager FP16, first 5 images of run.py.

    python research/mask_fix/hf_check.py"""
import json, os, sys, zipfile
from collections import defaultdict

import cv2, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import export as E, fix
from transformers.models.sam3 import Sam3Model, Sam3Processor

fix.set_fix(False)
S = 1008
tok = os.environ.get("HF_TOKEN")
model = Sam3Model.from_pretrained("facebook/sam3", token=tok).half().to("cuda").eval()
proc = Sam3Processor.from_pretrained("facebook/sam3", token=tok)
te, am = E.encode_concepts(model, proc, ["person"])
w = E.Sam3Wrapper(model, te, am, S).cuda().eval().half()
core = w.core
t = proc(text="person", return_tensors="pt")
coco = os.path.join(ROOT, "test", "data", "coco")
ann = json.load(open(f"{coco}/instances_val2017.json"))
has = defaultdict(int)
for x in ann["annotations"]:
    if x["category_id"] == 1: has[x["image_id"]] += 1
ims = [im for im in sorted(ann["images"], key=lambda i: i["id"]) if has[im["id"]]][:5]
z = zipfile.ZipFile(f"{coco}/val2017.zip")
tf, tm = w.text_feat_all, w.text_mask_all
with torch.no_grad():
    for im in ims:
        bgr = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        x = torch.from_numpy((cv2.cvtColor(cv2.resize(bgr, (S, S)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5).permute(2, 0, 1)[None].cuda().half()
        ref = model(pixel_values=x, input_ids=t["input_ids"].cuda(), attention_mask=t["attention_mask"].cuda())
        keep = (ref.pred_logits.sigmoid() * ref.presence_logits.sigmoid())[0] >= 0.3
        fpn2, fpn_pos, fpn0, fpn1 = core.vision_enc(x)
        boxes, logits, dq, enc_hidden, presence = core.decoder(fpn2, fpn_pos, tf, tm)
        eh_x = core._prompt_cross_attn(enc_hidden, tf, tm)
        _, m36 = w(x)
        full = torch.einsum("bqk,bkhw->bqhw", core.mask_embedder(dq), core._prototypes(fpn0, fpn1, eh_x)).sigmoid()
        assert torch.equal(m36[0], torch.nn.functional.interpolate(full, (E.MASK_SIZE, E.MASK_SIZE), mode="bilinear", align_corners=False)[0])
        out = []
        for eh in (enc_hidden, eh_x):
            m = torch.einsum("bqk,bkhw->bqhw", core.mask_embedder(dq), core._prototypes(fpn0, fpn1, eh))
            a, b = (m[0][keep] > 0), (ref.pred_masks[0][keep] > 0)
            out.append(((a & b).sum((1, 2)).float() / (a | b).sum((1, 2)).clamp(min=1)).mean().item())
        print(f"{im['file_name']}: {int(keep.sum())} dets, box max diff {(boxes[0][keep] - ref.pred_boxes[0][keep]).abs().max().item():.4f}, "
              f"score max diff {(logits.sigmoid() * presence.sigmoid() - ref.pred_logits.sigmoid() * ref.presence_logits.sigmoid())[0][keep].abs().max().item():.4f}, "
              f"mask IoU vs Sam3Model: without prompt cross-attn {out[0]:.3f}, export.py {out[1]:.3f}")
