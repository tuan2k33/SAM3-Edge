"""Non-square inputs on 16:9 frames (research/NOTES.md section 1, non-square). COCO val2017 landscape images (w/h >= 1.3) cropped to their centre 16:9
band; a label more than half outside the band becomes an ignore region. The first --n such images with a label of person, car, dog or cup; prompts = the
4 classes. Eager FP16, NMS 0.6, boxes >= 0.05 kept, normalised to the crop. One run per process (output/aspect/dets/<run>.npz); score.py scores them.

Run spec  <W>x<H> or <S>[s][+axis][+pad][+gwin][+two]   s = stock SAM3 (fix off), axis = fix.ROPE_ASPECT axis, pad = the 16:9 crop letterboxed into
          W x H (grey right band) instead of stretched, gwin = the 4 global ViT layers attend within squares of the short side (the ViT then runs as
          side-by-side square passes, the DETR on the whole grid), two = two square crops of the 16:9 frame (left and right edge, side = its height,
          overlapping) run at S x S each, boxes merged with NMS.

    HF_TOKEN=offline HF_HUB_OFFLINE=1 .venv/bin/python research/aspect/run.py 1008s [--n 300]"""
import argparse, collections, json, os, sys, time, zipfile
import cv2, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
import export as E, fix
from transformers.models.sam3 import Sam3Model, Sam3Processor

CLASSES = ["person", "car", "dog", "cup"]
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
ap.add_argument("--out", default=os.path.join(ROOT, "output", "aspect"))
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "dets"), exist_ok=True)

ann = json.load(open(f"{a.coco}/instances_val2017.json"))
cat = {c["name"]: c["id"] for c in ann["categories"]}
cid2k = {cat[n]: k for k, n in enumerate(CLASSES)}
by_img = collections.defaultdict(list)
for x in ann["annotations"]:
    if x["category_id"] in cid2k:
        by_img[x["image_id"]].append(x)
items, gt_imgs, gt_anns = [], [], []
for im in sorted(ann["images"], key=lambda i: i["id"]):
    W, H = im["width"], im["height"]
    if W / H < 1.3:
        continue
    ch = round(W * 9 / 16); y0 = (H - ch) // 2
    anns = []
    for x in by_img[im["id"]]:
        bx, by, bw, bh = x["bbox"]
        cy1, cy2 = max(by, y0), min(by + bh, y0 + ch)
        vis = max(0, cy2 - cy1) * bw / max(bw * bh, 1e-6)
        if vis <= 0:
            continue
        crowd = x["iscrowd"] or vis < 0.5
        anns.append(dict(id=len(gt_anns) + len(anns) + 1, image_id=im["id"], category_id=cid2k[x["category_id"]] + 1,
                         bbox=[bx, cy1 - y0, bw, cy2 - cy1], area=bw * (cy2 - cy1), iscrowd=int(crowd)))
    if not any(not t["iscrowd"] for t in anns):
        continue
    items.append(dict(id=im["id"], file=im["file_name"], W=W, ch=ch, y0=y0))
    gt_imgs.append(dict(id=im["id"], width=W, height=ch, file_name=im["file_name"]))
    gt_anns += anns
    if len(items) == a.n:
        break
gtp = os.path.join(a.out, f"gt_n{a.n}.json")
if not os.path.exists(gtp):
    json.dump(dict(images=gt_imgs, annotations=gt_anns, categories=[dict(id=k + 1, name=n) for k, n in enumerate(CLASSES)]), open(gtp, "w"))
print("images", len(items), "labels", sum(not t["iscrowd"] for t in gt_anns), flush=True)

spec = a.run.split("+")
size, stock = spec[0], spec[0].endswith("s")
size = size.rstrip("s")
W, H = (int(v) for v in size.split("x")) if "x" in size else (int(size), int(size))
fix.set_fix(not stock)
fix.ROPE_ASPECT = "axis" if "axis" in spec else "iso"
pad = "pad" in spec
gwin, two = "gwin" in spec, "two" in spec
z = zipfile.ZipFile(f"{a.coco}/val2017.zip")


def load(it):
    img = cv2.imdecode(np.frombuffer(z.read("val2017/" + it["file"]), np.uint8), cv2.IMREAD_COLOR)[it["y0"]:it["y0"] + it["ch"]]
    if pad:
        s = min(W / img.shape[1], H / img.shape[0]); w, h = round(img.shape[1] * s), round(img.shape[0] * s)
        x = np.full((H, W, 3), 127.5, np.float32); x[:h, :w] = cv2.resize(img, (w, h)).astype(np.float32); sx, sy = w / W, h / H
    else:
        x, sx, sy = cv2.resize(img, (W, H)).astype(np.float32), 1.0, 1.0
    x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB) - 127.5) / 127.5
    return torch.from_numpy(x).permute(2, 0, 1)[None].half().cuda(), sx, sy


def iou(b, c):
    ix1, iy1 = np.maximum(b[0], c[:, 0]), np.maximum(b[1], c[:, 1]); ix2, iy2 = np.minimum(b[2], c[:, 2]), np.minimum(b[3], c[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / np.maximum((b[2] - b[0]) * (b[3] - b[1]) + (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1]) - inter, 1e-12)


def nms(d, thr=0.6):
    d = d[np.argsort(-d[:, 4])]; out = []
    for r in d:
        if not out or iou(r, np.array(out)).max() <= thr:
            out.append(r)
    return np.array(out) if out else np.zeros((0, 5))


tok = os.environ.get("HF_TOKEN")
model = Sam3Model.from_pretrained("facebook/sam3", token=tok).half().to("cuda").eval()
proc = Sam3Processor.from_pretrained("facebook/sam3", token=tok)
TE, AM = E.encode_concepts(model, proc, CLASSES)
TE, AM = TE.cuda().half(), (AM > 0).cuda()
size_arg = W if W == H else (W, H)
wrap = E.DynamicVisionDecoderWrapper(model, "cuda", size_arg, K=len(CLASSES)).half().cuda().eval()
if gwin:
    bb = model.vision_encoder.backbone
    Hp, Wp = H // 14, W // 14
    m = min(Hp, Wp)
    for j in bb.config.global_attn_indexes:
        layer = bb.layers[j]
        layer.window_size = m
        layer.position_ids = (fix._grid_positions(m, 1) * (bb.config.window_size / m)).float().cuda()


def tiles(it):
    img = cv2.imdecode(np.frombuffer(z.read("val2017/" + it["file"]), np.uint8), cv2.IMREAD_COLOR)[it["y0"]:it["y0"] + it["ch"]]
    h, w = img.shape[:2]
    for x0 in (0, w - h):
        t = (cv2.cvtColor(cv2.resize(img[:, x0:x0 + h], (W, H)).astype(np.float32), cv2.COLOR_BGR2RGB) - 127.5) / 127.5
        yield torch.from_numpy(t).permute(2, 0, 1)[None].half().cuda(), x0 / w, h / w


rows, t0 = [], time.perf_counter()
with torch.no_grad():
    for i, it in enumerate(items):
        parts = []
        if two:
            for x, ox, fw in tiles(it):
                d = wrap(x, TE[None], AM[None])[0][0].float().cpu().numpy()
                d[:, [0, 2]] = ox + d[:, [0, 2]] / W * fw
                d[:, [1, 3]] = d[:, [1, 3]] / H
                parts.append(d)
        else:
            x, sx, sy = load(it)
            d = wrap(x, TE[None], AM[None])[0][0].float().cpu().numpy()
            d[:, :4] = d[:, :4] / np.array([W * sx, H * sy, W * sx, H * sy])
            parts.append(d)
        d = np.concatenate(parts)
        for k in range(len(CLASSES)):
            dk = d[d[:, 5] == k]
            dk = dk[dk[:, 4] >= 0.05]
            for r in nms(np.concatenate([dk[:, :4].clip(0, 1), dk[:, 4:5]], 1)):
                rows.append([it["id"], k, *r])
        if i % 50 == 0:
            print(i, f"{time.perf_counter() - t0:.0f}s", flush=True)
name = a.run.replace("+", "_") + f"_n{a.n}"
np.savez_compressed(os.path.join(a.out, "dets", name + ".npz"), dets=np.array(rows, np.float64))
print("saved", name, len(rows), f"{time.perf_counter() - t0:.0f}s")
