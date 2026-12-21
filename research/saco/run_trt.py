"""SA-Co/Gold (SA-1B subset) on a `text` engine folder (ovd/2): the images resized once and cached as uint8 on ext4 (~/.dev/cache/saco/<H>x<W>, read by a
thread pool), the phrases encoded once by the folder's text encoder, vit.engine batched over images, head.engine over (image, phrase) rows up to max_rows,
NMS 0.6 on the GPU. Writes output/saco/dets/<tag>_n<N>.npz in the format of run.py; score with score.py.

    .venv/bin/python research/saco/run_trt.py weight/sam3_672_text --tag trt672 [--n 997] [--batch 4]"""
import argparse, collections, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch, torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from trt_run import Engine

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--tag", required=True)
ap.add_argument("--n", type=int, default=997)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--data", default=os.path.join(ROOT, "test", "data", "saco_gold"))
ap.add_argument("--dets", default=os.path.join(ROOT, "output", "saco", "dets"))
ap.add_argument("--cache", default=os.path.expanduser("~/.dev/cache/saco"))
a = ap.parse_args()

man = json.load(open(os.path.join(a.folder, "manifest.json")))
inp = man["input"]
W, H = (inp["width"], inp["height"]) if "width" in inp else (inp["size"], inp["size"])
R = man["head"]["max_rows"]
B = min(a.batch, man["backbone"]["max_batch"])
ann = json.load(open(os.path.join(a.data, "gold_sa1b_merged_a_release_test.json")))
files = sorted({p["file_name"] for p in ann["images"]})[:a.n]
keep = set(files)
pairs = sorted((p for p in ann["images"] if p["file_name"] in keep), key=lambda p: (p["file_name"], p["id"]))
by_file = collections.OrderedDict((f, []) for f in files)
for i, p in enumerate(pairs):
    by_file[p["file_name"]].append(i)
phrases = sorted({p["text_input"] for p in pairs})
print(f"images {len(files)} pairs {len(pairs)} phrases {len(phrases)}; input {W}x{H}, vit batch {B}, head rows {R}", flush=True)

cdir = os.path.join(a.cache, f"{W}x{H}")
os.makedirs(cdir, exist_ok=True)


def cached(f):
    p = os.path.join(cdir, f + ".npy")
    if not os.path.exists(p):
        img = cv2.imread(os.path.join(a.data, "sa1b", "sa1b", f), cv2.IMREAD_COLOR)
        np.save(p, cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB))
    return np.load(p)


t0 = time.time()
from transformers import AutoTokenizer
te = man["classes"]["text_encoder"]
tok = AutoTokenizer.from_pretrained(te["tokenizer"])
enc = Engine(os.path.join(a.folder, te["engine"]))
TF = torch.zeros(len(phrases), 32, 256, dtype=torch.float16, device="cuda")
TM = torch.zeros(len(phrases), 32, dtype=torch.bool, device="cuda")
for i in range(0, len(phrases), B):
    t = tok(phrases[i:i + B], padding="max_length", max_length=32, truncation=True, return_tensors="pt")
    o = enc(**{te["inputs"]["ids"]: t["input_ids"], te["inputs"]["mask"]: t["attention_mask"]})
    TF[i:i + B], TM[i:i + B] = o[te["outputs"]["features"]], o[te["outputs"]["mask"]]
del enc
torch.cuda.empty_cache()
pidx = {p: i for i, p in enumerate(phrases)}
print(f"text {time.time() - t0:.0f}s", flush=True)

vit, head = Engine(os.path.join(a.folder, man["backbone"]["engine"])), Engine(os.path.join(a.folder, man["head"]["engine"]))
fin = man["head"]["inputs"]
rows_out, tv, th, t0 = [], 0.0, 0.0, time.time()
batches = [files[i:i + B] for i in range(0, len(files), B)]
with ThreadPoolExecutor(6) as pool:
    nxt = pool.map(lambda fs: np.stack([cached(f) for f in fs]), batches)
    for bi, (fs, imgs) in enumerate(zip(batches, nxt)):
        a0 = time.time()
        x = (torch.from_numpy(imgs).cuda().permute(0, 3, 1, 2).float() - 127.5) / 127.5
        fpn = vit(**{inp["name"]: x})
        a1 = time.time(); tv += a1 - a0
        todo = [(j, i) for j, f in enumerate(fs) for i in by_file[f]]
        for c in range(0, len(todo), R):
            ch = todo[c:c + R]
            img_ix = torch.tensor([j for j, _ in ch], device="cuda")
            ph = torch.tensor([pidx[pairs[i]["text_input"]] for _, i in ch], device="cuda")
            o = head(**{k: fpn[v].index_select(0, img_ix) for k, v in fin.items()}, **{man["head"]["classes"]["features"]: TF[ph], man["head"]["classes"]["mask"]: TM[ph]})
            det = o[man["head"]["outputs"]["detections"]].float()
            for r, (_, i) in enumerate(ch):
                d = det[r]
                b = d[:, :4] / torch.tensor([W, H, W, H], device="cuda")
                k = (d[:, 4] >= 0.05) & (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
                b, s = b[k].clamp(0, 1), d[k, 4]
                kk = torchvision.ops.nms(b, s, 0.6)
                q = torch.cat([b[kk], s[kk, None]], 1).cpu().numpy()
                rows_out += [[i, 0, *v] for v in q]
        th += time.time() - a1
        if bi % 25 == 24:
            print(f"{(bi + 1) * B}/{len(files)} {time.time() - t0:.0f}s", flush=True)
name = f"{a.tag}_n{len(files)}"
os.makedirs(a.dets, exist_ok=True)
np.savez_compressed(os.path.join(a.dets, name + ".npz"), dets=np.array(rows_out, np.float32), size=W, image_ids=np.array([p["id"] for p in pairs]))
print(f"{name}: {len(rows_out)} dets, {time.time() - t0:.0f}s (vit {tv:.0f}s, head {th:.0f}s for {len(pairs)} pairs)", flush=True)
