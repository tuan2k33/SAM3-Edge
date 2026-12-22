"""SA-Co/Gold (SA-1B subset) detections: eager FP16 SAM3, boxes only, one npz per run in output/saco/dets in the residual_vs1008.py format
(image key = pair index, class 0, normalised xyxy + score, NMS 0.6, score >= 0.05). Score with score.py, compare with
research/box_fix/residual_vs1008.py --dets output/saco/dets --ref 1008_n<N>.

Run spec: <imgsz> = fix true (1008 is the stock model), <imgsz>s = stock SAM3 at that size (stock runs first).

    HF_TOKEN=offline HF_HUB_OFFLINE=1 python research/saco/run.py 672s 1008 672 336 [--n 997]"""
import argparse, collections, json, os, sys, time
import cv2, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
import export as E, fix
from transformers.models.sam3 import Sam3Model, Sam3Processor

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--n", type=int, default=997)
ap.add_argument("--data", default=os.path.join(ROOT, "test", "data", "saco_gold"))
ap.add_argument("--dets", default=os.path.join(ROOT, "output", "saco", "dets"))
ap.add_argument("--rows", type=int, default=0)
args = ap.parse_args()

ann = json.load(open(os.path.join(args.data, "gold_sa1b_merged_a_release_test.json")))
files = sorted({p["file_name"] for p in ann["images"]})[:args.n]
keep = set(files)
pairs = sorted((p for p in ann["images"] if p["file_name"] in keep), key=lambda p: (p["file_name"], p["id"]))
by_file = collections.OrderedDict((f, []) for f in files)
for i, p in enumerate(pairs):
    by_file[p["file_name"]].append(i)
phrases = sorted({p["text_input"] for p in pairs})
print("images", len(files), "pairs", len(pairs), "phrases", len(phrases), flush=True)

tok = os.environ.get("HF_TOKEN")
model = Sam3Model.from_pretrained("facebook/sam3", token=tok).half().to("cuda").eval()
proc = Sam3Processor.from_pretrained("facebook/sam3", token=tok)

TE, AM = {}, {}
for ph in phrases:
    inp = {k: v.to("cuda") for k, v in proc(text=ph, return_tensors="pt").items()}
    with torch.no_grad():
        out = model.get_text_features(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
    TE[ph], AM[ph] = out.pooler_output.cpu(), (inp["attention_mask"] > 0).cpu()
print("text features", next(iter(TE.values())).shape, flush=True)


def iou(a, b):
    ix1, iy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix2, iy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter, 1e-12)


def nms(d, thr=0.6):
    d = d[np.argsort(-d[:, 4])]; out = []
    for r in d:
        if not out or iou(r, np.array(out)).max() <= thr:
            out.append(r)
    return np.array(out) if out else np.zeros((0, 5))


def load_image(f, S):
    img = cv2.imread(os.path.join(args.data, "sa1b", "sa1b", f), cv2.IMREAD_COLOR)
    x = cv2.resize(img, (S, S)).astype(np.float32)
    x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB) - 127.5) / 127.5
    return torch.from_numpy(x).permute(2, 0, 1)[None]


@torch.no_grad()
def head(w, fpn2, pos, tf, tm):
    B = len(tf)
    boxes, logits, _, _, presence = w.decoder(fpn2.expand(B, -1, -1, -1), pos.expand(B, -1, -1, -1), tf, tm)
    return boxes.float().cpu().numpy(), (logits.sigmoid() * presence.sigmoid()).float().cpu().numpy()


def wrapper(S, stock):
    fix.set_fix(not stock)
    return E.DynamicVisionDecoderWrapper(model, "cuda", S, K=1).cuda().eval().half()


os.makedirs(args.dets, exist_ok=True)
seen_fixed = False
for r in args.runs:
    stock = r.endswith("s")
    S = int(r[:-1] if stock else r)
    if stock and seen_fixed:
        raise SystemExit("stock runs must come first")
    seen_fixed = seen_fixed or not stock
    chunk = args.rows or (6 if S >= 1008 else 12 if S >= 672 else 24)
    w = wrapper(S, stock)
    rows, t0, tv, th = [], time.time(), 0.0, 0.0
    for n, (f, idx) in enumerate(by_file.items()):
        x = load_image(f, S).cuda().half()
        torch.cuda.synchronize(); a = time.time()
        with torch.no_grad():
            fpn2, pos = w.vision_enc(x)[:2]
        torch.cuda.synchronize(); tv += time.time() - a; a = time.time()
        for c in range(0, len(idx), chunk):
            ii = idx[c:c + chunk]
            tf = torch.cat([TE[pairs[i]["text_input"]] for i in ii]).cuda()
            tm = torch.cat([AM[pairs[i]["text_input"]] for i in ii]).cuda()
            boxes, scores = head(w, fpn2, pos, tf, tm)
            for j, i in enumerate(ii):
                d = np.c_[np.clip(boxes[j], 0, 1), scores[j]]
                d = nms(d[(d[:, 4] >= 0.05) & (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])])
                rows += [[i, 0, *q] for q in d]
        torch.cuda.synchronize(); th += time.time() - a
        del fpn2
        if n % 50 == 49:
            print(f"[{r}] {n + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    del w; torch.cuda.empty_cache()
    name = f"{r}_n{len(files)}"
    np.savez_compressed(os.path.join(args.dets, name + ".npz"), dets=np.array(rows, np.float32), size=S, image_ids=np.array([p["id"] for p in pairs]))
    print(f"{name}: saved, {len(rows)} dets, {time.time() - t0:.0f}s total, vit {tv:.0f}s ({1000 * tv / len(files):.0f} ms/img), head {th:.0f}s ({1000 * th / len(pairs):.0f} ms/pair)", flush=True)
