"""Compound prompts (research/NOTES.md section 4): does "person riding a bicycle" pick the right people or every person? COCO val2017 images with a person and
a bicycle, dog or cell phone. Each labelled person (not crowd, box at least 32 px on its short side) is positive for a relation from the labels:
  riding a bicycle  a bicycle box overlaps the person box by at least 30% of the bicycle's area
  walking a dog     a dog box whose centre is within one person height of the person's centre, not overlapping it by more than 50% of the dog (not carried)
  using a phone     a cell phone box at least 50% inside the person box
A person's score for a prompt = the best detection of that prompt with IoU >= 0.5 to the person box (0 if none). Per prompt: ROC AUC of that score between
positive and negative people, mean score of each, and the share over 0.5. "person" is the baseline (AUC about 0.5 = no selection). Eager FP16 at --imgsz.

    HF_TOKEN=offline HF_HUB_OFFLINE=1 .venv/bin/python research/compound/run.py [--imgsz 672] [--n 400]"""
import argparse, collections, json, os, sys, zipfile
import cv2, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
import export as E
from transformers.models.sam3 import Sam3Model, Sam3Processor

PROMPTS = {"person": None, "person riding a bicycle": "bicycle", "person walking a dog": "dog", "person using a phone": "cell phone",
           "cyclist": "bicycle", "dog walker": "dog", "person on the phone": "cell phone"}
ap = argparse.ArgumentParser()
ap.add_argument("--imgsz", type=int, default=672)
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
ap.add_argument("--out", default=os.path.join(ROOT, "output", "compound"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

ann = json.load(open(f"{a.coco}/instances_val2017.json"))
cat = {c["name"]: c["id"] for c in ann["categories"]}
by_img = collections.defaultdict(lambda: collections.defaultdict(list))
for x in ann["annotations"]:
    by_img[x["image_id"]][x["category_id"]].append(x)
files = {im["id"]: im for im in ann["images"]}


def inter(b, c):
    return max(0, min(b[0] + b[2], c[0] + c[2]) - max(b[0], c[0])) * max(0, min(b[1] + b[3], c[1] + c[3]) - max(b[1], c[1]))


def relation(p, rel, objs):
    for o in objs:
        ob = o["bbox"]; area = max(ob[2] * ob[3], 1e-6)
        if rel == "bicycle" and inter(p, ob) / area >= 0.3:
            return True
        if rel == "cell phone" and inter(p, ob) / area >= 0.5:
            return True
        if rel == "dog":
            d = np.hypot(ob[0] + ob[2] / 2 - p[0] - p[2] / 2, ob[1] + ob[3] / 2 - p[1] - p[3] / 2)
            if d <= p[3] and inter(p, ob) / area <= 0.5:
                return True
    return False


people, imgs = [], []
for iid in sorted(by_img):
    g = by_img[iid]
    if not g[cat["person"]] or not any(g[cat[r]] for r in ("bicycle", "dog", "cell phone")):
        continue
    if any(x["iscrowd"] for x in g[cat["person"]]):
        continue
    imgs.append(iid)
    for x in g[cat["person"]]:
        b = x["bbox"]
        if min(b[2], b[3]) < 32:
            continue
        people.append(dict(img=iid, box=b, rel={r: relation(b, r, g[cat[r]]) for r in ("bicycle", "dog", "cell phone")}))
    if len(imgs) == a.n:
        break
print(f"images {len(imgs)}, people {len(people)}, positives " + ", ".join(f"{r} {sum(p['rel'][r] for p in people)}" for r in ("bicycle", "dog", "cell phone")), flush=True)

tok = os.environ.get("HF_TOKEN")
model = Sam3Model.from_pretrained("facebook/sam3", token=tok).half().to("cuda").eval()
proc = Sam3Processor.from_pretrained("facebook/sam3", token=tok)
names = list(PROMPTS)
TE, AM = E.encode_concepts(model, proc, names)
TE, AM = TE.cuda().half(), (AM > 0).cuda()
S = a.imgsz
wrap = E.DynamicVisionDecoderWrapper(model, "cuda", S, K=len(names)).half().cuda().eval()
z = zipfile.ZipFile(f"{a.coco}/val2017.zip")
dets = {}
with torch.no_grad():
    for i, iid in enumerate(imgs):
        im = files[iid]
        img = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        x = (cv2.cvtColor(cv2.resize(img, (S, S)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        det, _ = wrap(torch.from_numpy(x).permute(2, 0, 1)[None].half().cuda(), TE[None], AM[None])
        d = det[0].float().cpu().numpy()
        d[:, [0, 2]] *= im["width"] / S; d[:, [1, 3]] *= im["height"] / S
        dets[iid] = d
        if i % 100 == 0:
            print(i, flush=True)


def iou(b, d):
    x1, y1, x2, y2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix = np.clip(np.minimum(x2, d[:, 2]) - np.maximum(x1, d[:, 0]), 0, None); iy = np.clip(np.minimum(y2, d[:, 3]) - np.maximum(y1, d[:, 1]), 0, None)
    return ix * iy / ((x2 - x1) * (y2 - y1) + (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]) - ix * iy)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


score = np.zeros((len(people), len(names)))
for j, p in enumerate(people):
    d = dets[p["img"]]
    for k in range(len(names)):
        dk = d[d[:, 5] == k]
        m = iou(p["box"], dk) >= 0.5
        score[j, k] = dk[m, 4].max() if m.any() else 0.0
np.savez(os.path.join(a.out, f"scores_{S}.npz"), score=score, names=names, rel=np.array([[p["rel"][r] for r in ("bicycle", "dog", "cell phone")] for p in people]))
print(f"\n{'prompt':26s} {'relation':10s} {'AUC':>6s} {'pos mean':>8s} {'neg mean':>8s} {'pos>0.5':>8s} {'neg>0.5':>8s}")
for k, n in enumerate(names):
    rels = [PROMPTS[n]] if PROMPTS[n] else ["bicycle", "dog", "cell phone"]
    for r in rels:
        pos = score[[p["rel"][r] for p in people], k]; neg = score[[not p["rel"][r] for p in people], k]
        print(f"{n:26s} {r:10s} {auc(pos, neg):6.3f} {pos.mean():8.3f} {neg.mean():8.3f} {(pos > 0.5).mean():8.1%} {(neg > 0.5).mean():8.1%}")
