"""What the SAM3 ViT already knows about one frame, before any prompt.

Rows: one per --imgsz. Panels: frame, PCA of ViT tokens as RGB, k-means of FPN level 2 tokens, cosine similarity of every ViT token to the
token at the centre of the best `person` box and of the best `car` box (boxes from the full model, only to pick the reference cells).

    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock ~/.dev/gpu.lock timeout 900 .venv/bin/python research/objectness/vit_heatmap.py output/vit_heatmap_src.jpg
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "prompt_free"))


def encode(venc, px):
    B = px.shape[0]
    emb = venc.patch_embed(px) + venc.vit_pos_embed
    hs = venc.layer_norm(emb.view(B, venc.Hp, venc.Wp, -1))
    for layer in venc.layers:
        hs = layer(hs)
    spatial = hs.view(B, venc.Hp, venc.Wp, -1).permute(0, 3, 1, 2)
    fpn, _ = venc.neck(spatial)
    return spatial[0].float(), fpn[2][0].float()


def pca_rgb(f):
    C, H, W = f.shape
    x = f.reshape(C, -1).T
    x = x - x.mean(0)
    _, _, V = torch.pca_lowrank(x, q=3)
    y = x @ V[:, :3]
    lo, hi = y.quantile(0.02, 0), y.quantile(0.98, 0)
    y = ((y - lo) / (hi - lo)).clamp(0, 1)
    return (y.reshape(H, W, 3).cpu().numpy() * 255).astype(np.uint8)


def kmeans(f, k, iters=30):
    C, H, W = f.shape
    x = torch.nn.functional.normalize(f.reshape(C, -1).T, dim=1)
    g = torch.Generator(device=x.device).manual_seed(0)
    c = x[torch.randperm(x.shape[0], generator=g, device=x.device)[:k]]
    for _ in range(iters):
        lab = (x @ c.T).argmax(1)
        for j in range(k):
            sel = x[lab == j]
            if len(sel):
                c[j] = torch.nn.functional.normalize(sel.mean(0), dim=0)
    pal = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230]], np.uint8)
    return pal[lab.reshape(H, W).cpu().numpy() % len(pal)][..., ::-1]


def sim_map(f, cell):
    C, H, W = f.shape
    x = torch.nn.functional.normalize(f.reshape(C, -1), dim=0)
    s = (x[:, cell[1] * W + cell[0]] @ x).reshape(H, W)
    s = ((s - s.min()) / (s.max() - s.min())).cpu().numpy()
    return cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_JET)


def best_box(det, cls):
    d = det[det[:, 5] == cls]
    i = d[:, 4].argmax()
    return d[i, :4].tolist(), float(d[i, 4])


def panel(img, frame, title, w, h, alpha=0.55, mark=None):
    up = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    out = cv2.addWeighted(frame, 1 - alpha, up, alpha, 0) if alpha < 1 else up
    if mark is not None:
        x0, y0, x1, y1 = (int(v) for v in mark)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255), 2)
        cv2.circle(out, ((x0 + x1) // 2, (y0 + y1) // 2), 6, (255, 255, 255), -1)
    cv2.rectangle(out, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[420, 840])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "vit_heatmap"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from learn_prompt import load_model, pixels
    frame = cv2.imread(a.image)
    fh, fw = frame.shape[:2]
    w, h = 640, 640 * fh // fw
    small = cv2.resize(frame, (w, h))
    E, model, proc, wr = load_model(a.imgsz[0])
    tf, tm = E.encode_concepts(model, proc, ["person", "car"])
    rows = []
    for S in a.imgsz:
        if S != a.imgsz[0]:
            wr = E.DynamicVisionDecoderWrapper(model, "cuda", S).half().cuda().eval()
        px = pixels(frame, S).half()
        with torch.no_grad():
            vit, f2 = encode(wr.vision_enc, px)
            det, _ = wr(px, tf.unsqueeze(0).half(), tm.unsqueeze(0))
        det = det[0].float()
        sx, sy = w / S, h / S
        tiles = [panel(small, small, f"frame  imgsz {S}  grid {vit.shape[1]}", w, h, 1.0),
                 panel(pca_rgb(vit), small, "ViT PCA (no prompt)", w, h, 0.7),
                 panel(kmeans(f2, a.k), small, f"FPN k-means k={a.k} (no prompt)", w, h, 0.5)]
        for cls, name in ((0, "person"), (1, "car")):
            box, score = best_box(det, cls)
            cell = (min(int((box[0] + box[2]) / 2 / S * vit.shape[2]), vit.shape[2] - 1),
                    min(int((box[1] + box[3]) / 2 / S * vit.shape[1]), vit.shape[1] - 1))
            mark = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
            tiles.append(panel(sim_map(vit, cell), small, f"ViT similarity to one {name} cell ({score:.2f})", w, h, 0.6, mark))
        rows.append(np.hstack(tiles))
        print(f"imgsz {S}: grid {tuple(vit.shape[1:])}, ViT dim {vit.shape[0]}, FPN2 dim {f2.shape[0]}", flush=True)
    path = os.path.join(a.out, os.path.splitext(os.path.basename(a.image))[0] + ".jpg")
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(path)


if __name__ == "__main__":
    main()
