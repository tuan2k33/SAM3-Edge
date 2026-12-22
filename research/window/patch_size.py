"""Patch size and patch count both following imgsz: does a smaller patch on the same source pixels beat a plain resize? Eager FP16, Sam3Wrapper with
class `person`, COCO val2017 (first --n images, crowd regions ignored), the metrics of tools/compare.py: recall and precision at --thr, AP@0.5; plus, on the
boxes matched to a label at IoU >= 0.5, width/height error (pred / label - 1) and mean IoU, overall and by label width (in pixels of a 420 image).

A variant is <source>:<patch>, e.g. 420:14 (baseline), 420:10, 420>588:14 (resized to 420, then upscaled to 588), 588:14 (native). The grid is
H = net size / patch; the ViT position embeddings are rebuilt for H by export._VisionEncoder. A patch other than 14 resizes the patch-embedding kernel:
  pi        FlexiViT PI-resize, w' = pinv(B^T) w with B the (antialiased) bilinear resize 14 -> p
  up        w' = U^T w with U the bilinear upsample p -> 14: each p x p patch upscaled to 14 x 14 on its own, then the trained kernel
  bilinear  the kernel itself resized bilinearly to p x p
  area      bilinear, times (14/p)^2 so a flat patch gives the same response
Box patches (--boxfix): none (transformers grid arange/H, no size patch), grid (the grid of fix.py only: patch centres, 71/72 before 2026-12-22), size (arange/H + w,h x H/72), shipped (grid + size, as fix.py).
--windows sets the window size of every windowed ViT layer (trained: 24, 3 x 3 windows at H = 72; H/3 keeps 3 x 3 at another H) and recomputes its RoPE
positions: --rope interp uses the layer's own precompute_positions, i.e. arange(w) x 24/w (the trained span 0..24, squeezed or stretched), --rope raw
uses arange(w) (the trained spacing of one per token); the global layers 7/15/23/31 are left to export._VisionEncoder. --attn: pad (transformers:
zero-padded windows, pad tokens are keys), mask (the same windows, pad tokens masked out as keys), slide (no pad: per axis ceil(H/w) windows of w real
tokens, evenly spaced from 0 to H-w, each token takes the output of the window whose centre is nearest). --sanity compares the stock window forward with
the one used by mask/slide (no mask) on one image and exits.

    HF_TOKEN=offline HF_HUB_OFFLINE=1 python research/window/patch_size.py --variants 420:14 420:10 420>588:14 588:14 [--kernels pi up] [--boxfix none size] [--windows 24 10] [--n 300]
Results go to output/patch_size/<variant>_<kernel>_<boxfix>[_w<window>, if not 24].json (existing files are skipped) and a table to stdout."""
import argparse, json, os, subprocess, sys, time, zipfile
from collections import defaultdict

import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.dirname(os.path.abspath(__file__))]
from transformers.models.sam3.modeling_sam3 import Sam3DetrDecoder
ORIG_COORDS = Sam3DetrDecoder._get_coords
import export as E, fix, trt_run
fix.VIT_WINDOW = "24"
import window_attn as WA
from transformers.models.sam3 import Sam3Model, Sam3Processor

SHIPPED_COORDS = Sam3DetrDecoder._get_coords
ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["420:14", "420:10", "420>588:14", "588:14"])
ap.add_argument("--kernels", nargs="+", default=["pi", "up", "bilinear"])
ap.add_argument("--boxfix", nargs="+", default=["none", "size"])
ap.add_argument("--windows", nargs="+", type=int, default=[24])
ap.add_argument("--rope", nargs="+", default=["interp"], choices=["interp", "raw"])
ap.add_argument("--attn", nargs="+", default=["pad"], choices=["pad", "mask", "slide"])
ap.add_argument("--gstep", nargs="+", default=["interp"], choices=["interp", "third", "one"])
ap.add_argument("--sanity", action="store_true")
ap.add_argument("--cls", default="person"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
ap.add_argument("--out", default=os.path.join(ROOT, "output", "patch_size"))
ap.add_argument("--timing", type=int, default=30); ap.add_argument("--max-temp", type=int, default=70)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T, REF = a.thr, 420
BUCKETS = [(0, 14), (14, 28), (28, 56), (56, 112), (112, 1e9)]

ann = json.load(open(f"{a.coco}/instances_val2017.json"))
CAT = next(c["id"] for c in ann["categories"] if c["name"] == a.cls)
by_img = defaultdict(list)
for x in ann["annotations"]:
    if x["category_id"] == CAT: by_img[x["image_id"]].append(x)
imgs = sorted(ann["images"], key=lambda i: i["id"])[:a.n]
z = zipfile.ZipFile(f"{a.coco}/val2017.zip")
GT, CROWD = {}, {}
for im in imgs:
    box = lambda x: np.array([x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]) * np.array([REF / im["width"], REF / im["height"]] * 2)
    GT[im["file_name"]] = [box(x) for x in by_img[im["id"]] if not x["iscrowd"]]
    CROWD[im["file_name"]] = [box(x) for x in by_img[im["id"]] if x["iscrowd"]]


def nms(d, low=0.05):
    d = d[d[:, 4] >= low]; d = d[np.argsort(-d[:, 4])]; keep = []
    for r in d:
        if all(trt_run.iou(r, k) <= 0.6 for k in keep): keep.append(r)
    return keep


def in_crowd(r, crowds):
    for c in crowds:
        w, h = min(r[2], c[2]) - max(r[0], c[0]), min(r[3], c[3]) - max(r[1], c[1])
        if max(w, 0) * max(h, 0) >= 0.5 * (r[2] - r[0]) * (r[3] - r[1]): return True
    return False


def evaluate(dets):
    rows, ngt, pairs, per_img = [], 0, [], {}
    for name, keep in dets.items():
        used = set(); ngt += len(GT[name]); start = len(rows)
        for r in keep:
            c = [(trt_run.iou(r, g), j) for j, g in enumerate(GT[name]) if j not in used]
            i, j = max(c, default=(0.0, -1))
            if i >= 0.5:
                used.add(j); rows.append((r[4], 1))
                if r[4] >= T: pairs.append((GT[name][j], r[:4], i))
            elif not in_crowd(r, CROWD[name]): rows.append((r[4], 0))
        per_img[name] = [[[round(float(sc), 4), t] for sc, t in rows[start:]], len(GT[name])]
    rows.sort(key=lambda t: -t[0]); tp = np.cumsum([t for _, t in rows]); n = np.arange(1, len(rows) + 1)
    prec, rec = tp / n, tp / max(ngt, 1)
    mono = np.maximum.accumulate(prec[::-1])[::-1]
    apv = float(np.sum(np.diff(np.concatenate([[0], rec])) * mono))
    at = sum(1 for s, _ in rows if s >= T)
    res = dict(ngt=ngt, tp=int(tp[at - 1]) if at else 0, at=at, recall=(tp[at - 1] / ngt if at else 0.0), precision=(tp[at - 1] / at if at else 0.0), ap50=apv, per_img=per_img)
    g = np.array([p[0] for p in pairs]); q = np.array([p[1] for p in pairs]); iou = np.array([p[2] for p in pairs])
    gw, gh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]
    ew, eh = (q[:, 2] - q[:, 0]) / gw - 1, (q[:, 3] - q[:, 1]) / gh - 1
    big = gw * gh >= 0.02 * REF * REF
    res.update(pairs=len(pairs), werr=float(ew.mean()), herr=float(eh.mean()), miou=float(iou.mean()),
               werr_big=float(ew[big].mean()), herr_big=float(eh[big].mean()), miou_big=float(iou[big].mean()))
    allw = np.array([g[2] - g[0] for v in GT.values() for g in v])
    res["buckets"] = []
    for lo, hi in BUCKETS:
        m = (gw >= lo) & (gw < hi)
        res["buckets"].append(dict(lo=lo, hi=hi, ngt=int(((allw >= lo) & (allw < hi)).sum()), found=int(m.sum()),
                                   werr=float(ew[m].mean()) if m.any() else None, herr=float(eh[m].mean()) if m.any() else None,
                                   miou=float(iou[m].mean()) if m.any() else None))
    return res


def resize_matrix(src, dst, antialias):
    eye = torch.eye(src * src, dtype=torch.float64).reshape(-1, 1, src, src)
    return F.interpolate(eye, size=(dst, dst), mode="bilinear", align_corners=False, antialias=antialias).reshape(src * src, dst * dst).T


def kernel(w, p, how):
    P0 = w.shape[-1]
    if p == P0: return w
    W = w.double().reshape(-1, P0 * P0)
    if how == "pi":
        B = resize_matrix(P0, p, antialias=p < P0)
        return (torch.linalg.pinv(B.T) @ W.T).T.reshape(*w.shape[:2], p, p).to(w.dtype)
    if how == "up":
        U = resize_matrix(p, P0, antialias=p > P0)
        return (W @ U).reshape(*w.shape[:2], p, p).to(w.dtype)
    r = F.interpolate(w.double(), size=(p, p), mode="bilinear", align_corners=False, antialias=p < P0)
    return (r * ((P0 / p) ** 2 if how == "area" else 1.0)).to(w.dtype)


def parse(v):
    src, p = v.split(":"); p = int(p)
    steps = [int(s) for s in src.split(">")]
    return steps, p, steps[-1] // p


def save_rows(path, per_img):
    names = sorted(per_img)
    rows = [(i, sc, t) for i, n in enumerate(names) for sc, t in per_img[n][0]]
    np.savez_compressed(path, image_id=np.array([int(n.split(".")[0]) for n in names], np.uint32), ngt=np.array([per_img[n][1] for n in names], np.uint16),
                        img=np.array([r[0] for r in rows], np.uint16), score=np.array([r[1] for r in rows], np.float32), tp=np.array([r[2] for r in rows], np.uint8))


def tensor(x):
    return torch.from_numpy((x.astype(np.float32) - 127.5) / 127.5).permute(2, 0, 1)[None]


def images(steps):
    out = []
    for im in imgs:
        x = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        for s in steps: x = cv2.resize(x, (s, s))
        out.append((im["file_name"], cv2.cvtColor(x, cv2.COLOR_BGR2RGB)))
    return out


def gpu_temp():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0].split(".")[0])


def cool():
    t = gpu_temp()
    while t >= a.max_temp:
        time.sleep(10); t = gpu_temp()
    return t


model = Sam3Model.from_pretrained("facebook/sam3", token=os.environ.get("HF_TOKEN")).half().to("cuda").eval()
te, am = E.encode_concepts(model, Sam3Processor.from_pretrained("facebook/sam3", token=os.environ.get("HF_TOKEN")), [a.cls])
proj = model.vision_encoder.backbone.embeddings.patch_embeddings.projection
W0 = proj.weight.data.clone()
WIN = [l for l in model.vision_encoder.backbone.layers if l.window_size > 0]
GLOB = [l for l in model.vision_encoder.backbone.layers if l.window_size == 0]
if a.sanity:
    Sam3DetrDecoder._get_coords = SHIPPED_COORDS; fix.BOX_SIZE_FIX = True
    x = tensor(images([588])[0][1]).cuda().half()
    outs = {}
    for m in ("pad", "custom"):
        WA.set_windows(WIN, 24, "interp", "pad")
        if m == "custom":
            WA.ATTN["mode"] = "custom"
            for l in WIN: l.forward = WA.win_forward.__get__(l)
        w = E.Sam3Wrapper(model, te, am, 588).cuda().eval().half(); w.core.scale = w.core.scale.float()
        with torch.no_grad(): outs[m] = w(x)[0][0].float()
    w = E.Sam3Wrapper(model, te, am, 588).cuda().eval().half(); w.core.scale = w.core.scale.float()
    before = [l.position_ids.clone() for l in GLOB]
    hh, ww = torch.meshgrid(torch.arange(42, dtype=torch.float), torch.arange(42, dtype=torch.float), indexing="ij")
    for l in GLOB: l.position_ids = (torch.stack([ww.flatten(), hh.flatten()], dim=-1) * (24 / 42)).to(l.position_ids.device, l.position_ids.dtype)
    WA.set_global(GLOB, 42, "interp")
    with torch.no_grad(): g = w(x)[0][0].float()
    print(f"global interp recomputed: positions equal {all(torch.equal(p_, l.position_ids) for p_, l in zip(before, GLOB))}, "
          f"outputs bit-identical {torch.equal(g, outs['custom'])}")
    d = outs["pad"] - outs["custom"]
    print(f"stock vs custom window forward @588: max |diff| boxes {d[:, :4].abs().max():.4f} px, scores {d[:, 4].abs().max():.5f}; top scores "
          f"{outs['pad'][:, 4].topk(3).values.tolist()} vs {outs['custom'][:, 4].topk(3).values.tolist()}")
    for st_n in (30, 42):
        st = WA.starts(st_n, 24); print(f"slide H={st_n}: starts {st}, owners {WA.owners(st_n, st, 24)}")
    sys.exit()

jobs = []
for v in a.variants:
    steps, p, H = parse(v)
    for k in (a.kernels if p != 14 else ["-"]):
        for b in a.boxfix:
            for wn in a.windows:
                for ro in (a.rope if wn != 24 else ["interp"]):
                    for at in a.attn:
                        for gs in a.gstep: jobs.append((v, k, b, (wn, ro, at, gs)))

done = {}
for v, k, b, (wn, ro, at, gs) in jobs:
    tag = f"w{wn}" + ("r" if ro == "raw" else "") + ("" if at == "pad" else at[0]) + ("" if gs == "interp" else f"g{gs[0]}")
    path = os.path.join(a.out, f"{v.replace(':', '_p').replace('>', 'to')}_{k}_{b}" + (f"_w{wn}" if wn != 24 else "")
                        + ("_raw" if ro == "raw" else "") + ("" if at == "pad" else f"_{at}") + ("" if gs == "interp" else f"_g{gs}") + (f"_n{a.n}" if a.n != 300 else "") + (f"_{a.cls}" if a.cls != "person" else "") + ".json")
    if os.path.exists(path):
        done[(v, k, b, tag)] = json.load(open(path)); continue
    steps, p, H = parse(v)
    fix.BOX_SIZE_FIX = b in ("size", "shipped")
    Sam3DetrDecoder._get_coords = SHIPPED_COORDS if b in ("shipped", "grid") else ORIG_COORDS
    conv = nn.Conv2d(3, W0.shape[0], p, stride=p, bias=False).to("cuda").half()
    conv.weight.data = kernel(W0.float().cpu(), p, k if k != "-" else "pi").half().cuda() if p != 14 else W0.clone()
    model.vision_encoder.backbone.embeddings.patch_embeddings.projection = conv
    WA.set_windows(WIN, wn, ro, at)
    w = E.Sam3Wrapper(model, te, am, H * 14).cuda().eval().half(); w.core.scale = w.core.scale.float()
    WA.set_global(GLOB, H, gs)
    data = images(steps)
    dets = {}
    with torch.no_grad():
        for name, x in data:
            d = w(tensor(x).cuda().half())[0][0].float().cpu().numpy()
            d[:, :4] *= REF / (H * 14)
            dets[name] = nms(d)
    res = evaluate(dets)
    x = tensor(data[0][1]).cuda().half()
    with torch.no_grad():
        for _ in range(5): w(x)
        torch.cuda.synchronize(); t0 = cool()
        start = time.perf_counter()
        for _ in range(a.timing): w(x)
        torch.cuda.synchronize()
    res.update(variant=v, kernel=k, boxfix=b, window=wn, rope=ro, attn=at, gstep=gs, H=H, patch=p, ms=(time.perf_counter() - start) / a.timing * 1000, temp_before=t0, temp_after=gpu_temp())
    save_rows(path.replace(".json", ".rows.npz"), res.pop("per_img"))
    json.dump(res, open(path, "w"), indent=1); done[(v, k, b, tag)] = res
    print(f"{v:>12} {k:>8} {b:>7} {tag:>8} AP50 {res['ap50']:.3f}  recall {res['recall']:.3f}  ms {res['ms']:.1f}", flush=True)
    del w, data; torch.cuda.empty_cache()
model.vision_encoder.backbone.embeddings.patch_embeddings.projection = proj
WA.set_windows(WIN, 24, "interp", "pad")

print(f"\n{len(imgs)} images, {sum(map(len, GT.values()))} labelled {a.cls}, score threshold {T}; width/height error and IoU on matched boxes (all | >= 2% of the image)\n")
print(f"{'variant':>12} {'kernel':>8} {'boxfix':>7} {'win':>8} {'H':>3} {'recall':>6} {'prec':>6} {'AP50':>6} {'w err':>7} {'h err':>7} {'IoU':>6} {'w>2%':>7} {'h>2%':>7} {'IoU>2%':>6} {'ms':>6} {'C':>7}")
for (v, k, b, tag), r in done.items():
    print(f"{v:>12} {k:>8} {b:>7} {tag:>8} {r['H']:>3} {r['recall']:6.3f} {r['precision']:6.3f} {r['ap50']:6.3f} {r['werr']:+7.1%} {r['herr']:+7.1%} {r['miou']:6.3f} "
          f"{r['werr_big']:+7.1%} {r['herr_big']:+7.1%} {r['miou_big']:6.3f} {r['ms']:6.1f} {r['temp_before']:>3}-{r['temp_after']:<3}")
print("\nby label width (px of a 420 image): found at score >= thr and IoU >= 0.5 / labels, width error, IoU")
for (v, k, b, tag), r in done.items():
    cells = "  ".join(f"{q['lo']}-{q['hi'] if q['hi'] < 1e8 else ''}: {q['found']}/{q['ngt']} " + (f"{q['werr']:+.0%} {q['miou']:.2f}" if q['werr'] is not None else "-") for q in r["buckets"])
    print(f"{v:>12} {k:>8} {b:>7} {tag:>8}  {cells}")
