"""Check of the split text export on COCO val2017 images and prompts: the unsplit PyTorch FP16 forward (DynamicVisionDecoderWrapper, one slot per prompt) against
the backbone then head over (image, class) rows, and with --folder also against the ovd/2 engines of that folder (vit, head and text encoder engines). Prints the
max abs difference of boxes (px), scores and masks, over all rows and over rows with score > 0.3.

    HF_HUB_OFFLINE=1 .venv/bin/python tools/check_split.py [--n 4] [--prompts person car dog] [--folder weight/sam3_420_text]"""
import argparse, json, os, sys, zipfile

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import export as E
sys.path.insert(0, os.path.join(ROOT, "tools"))
import trt_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--prompts", nargs="+", default=["person", "car", "dog"])
    ap.add_argument("--imgsz", type=int, default=420)
    ap.add_argument("--folder")
    a = ap.parse_args()
    S, P = a.imgsz, len(a.prompts)
    K = P
    model = E.Sam3Model.from_pretrained("facebook/sam3").cuda().eval().half()
    processor = E.Sam3Processor.from_pretrained("facebook/sam3")
    whole = E.DynamicVisionDecoderWrapper(model, "cuda", S, K=K).cuda().eval().half()
    backbone = E.BackboneWrapper(model, "cuda", S).cuda().eval().half()
    head = E.HeadWrapper(model, "cuda", S).cuda().eval().half()
    for w in (whole, head):
        w.scale = w.scale.float()
    enc = E.TextEncoderWrapper(model).cuda().eval()
    feats, masks = [], []
    for p in a.prompts:
        t = processor.tokenizer(p, padding="max_length", max_length=E.CTX_LEN, truncation=True, return_tensors="pt")
        with torch.no_grad():
            f, m = enc(t["input_ids"].cuda(), t["attention_mask"].cuda())
        feats.append(f[0]); masks.append(m[0])
    feats, masks = torch.stack(feats), torch.stack(masks)
    tf = torch.zeros(K, E.CTX_LEN, 256, dtype=torch.float16, device="cuda"); tm = torch.zeros(K, E.CTX_LEN, dtype=torch.bool, device="cuda")
    tf[:P], tm[:P] = feats, masks
    eng = None
    if a.folder:
        m = json.load(open(os.path.join(a.folder, "manifest.json")))
        te, h = m["classes"]["text_encoder"], m["head"]
        eng = (trt_run.Engine(os.path.join(a.folder, m["backbone"]["engine"])), trt_run.Engine(os.path.join(a.folder, h["engine"])), h)
        t = processor.tokenizer(a.prompts, padding="max_length", max_length=E.CTX_LEN, truncation=True, return_tensors="pt")
        e = trt_run.Engine(os.path.join(a.folder, te["engine"]))(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        print(f"text encoder engine vs PyTorch: features max abs {(e['text_features'].float() - feats.float()).abs().max().item():.4f}, mask equal {bool((e['text_mask'] == masks).all())}")
        worst_e = dict(box=0.0, score=0.0, mask=0.0, box_hi=0.0, score_hi=0.0, mask_hi=0.0)
    z = zipfile.ZipFile(os.path.join(ROOT, "test", "data", "coco", "val2017.zip"))
    names = sorted(n for n in z.namelist() if n.endswith(".jpg"))[:a.n]
    worst = dict(box=0.0, score=0.0, mask=0.0, box_hi=0.0, score_hi=0.0, mask_hi=0.0)
    for n in names:
        img = cv2.cvtColor(cv2.resize(cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR), (S, S)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy((img.astype(np.float32) - 127.5) / 127.5).permute(2, 0, 1)[None].cuda().half()
        with torch.no_grad():
            det0, m0 = whole(x, tf[None], tm[None])
            f0, f1, f2 = backbone(x)
            r = lambda t: t.expand(P, *t.shape[1:]).contiguous()
            det1, m1 = head(r(f0), r(f1), r(f2), feats, masks)
        det0, m0 = det0[0, :P * E.Q].view(P, E.Q, 6), m0[0, :P * E.Q].view(P, E.Q, E.MASK_SIZE, E.MASK_SIZE)
        hi = det0[..., 4] > 0.3
        for tag, sel in (("", torch.ones_like(hi)), ("_hi", hi)):
            if not sel.any():
                continue
            worst["box" + tag] = max(worst["box" + tag], (det0[..., :4] - det1[..., :4]).abs()[sel].max().item())
            worst["score" + tag] = max(worst["score" + tag], (det0[..., 4] - det1[..., 4]).abs()[sel].max().item())
            worst["mask" + tag] = max(worst["mask" + tag], (m0.float() - m1.float()).abs()[sel].max().item())
        if eng:
            f = eng[0](pixel_values=x.float())
            o = eng[1](**{k: f[v].expand(P, *f[v].shape[1:]) for k, v in eng[2]["inputs"].items()}, text_features=feats, text_mask=masks)
            d2, m2 = o["detections"], o["masks"]
            for tag, sel in (("", torch.ones_like(hi)), ("_hi", hi)):
                if not sel.any():
                    continue
                worst_e["box" + tag] = max(worst_e["box" + tag], (det0[..., :4].float() - d2[..., :4].to(det0.device).float()).abs()[sel].max().item())
                worst_e["score" + tag] = max(worst_e["score" + tag], (det0[..., 4].float() - d2[..., 4].to(det0.device).float()).abs()[sel].max().item())
                worst_e["mask" + tag] = max(worst_e["mask" + tag], (m0.float() - m2.to(m0.device).float()).abs()[sel].max().item())
        print(f"{n}: rows > 0.3: {int(hi.sum())}")
    print("PyTorch whole vs split:", {k: round(v, 6) for k, v in worst.items()})
    if eng:
        print("PyTorch whole vs engines:", {k: round(v, 6) for k, v in worst_e.items()})


if __name__ == "__main__":
    main()
