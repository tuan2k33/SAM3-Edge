"""Where the box error left after fix = true comes from (research/NOTES.md section 2, "What is left").

COCO val2017: the first --n images (by id) with a non-crowd label of person, car, dog or cup; prompts = those classes present (oracle). Eager FP16, NMS 0.6,
every box >= 0.05 kept. Writes the detections of each run (normalised to the image) to output/box_residual/dets/<run>.npz; residual_vs1008.py compares
them with the stock 1008 run (1008s:ship). Only the stock 1008 run is also scored against the COCO labels (one row in residual_gt.csv: recall at
score >= 0.5, AP@0.5 averaged over the 4 classes, width/height error of the label pairs at IoU >= 0.5). The ViT runs once per input; the variants only
change what happens after it.

Run spec  <imgsz>[s|lb|p]:<variant>  (s = stock SAM3: set_fix(False), ViT and decoder, the variant only picks layers; lb = letterbox: the image padded to
          a square instead of stretched; p = paste: the imgsz image in the top-left of a grey 1008 canvas, the ViT on the canvas (content resolution
          imgsz, grid 72), boxes normalised to the content). Stock grids go first in a run list.
  ship            fix = true as shipped
  nobox           the box patches off (stock RPB grid, no size patch), ViT fixes kept
  nosize          the patch-centre grid alone (71/72 before 2026-12-22) (no size patch)
  e<a>d<b>        the ViT features (fpn2) resampled to an a x a grid for the DETR encoder, its output resampled to b x b for the decoder (n = native
                  grid); box patches as shipped at whatever grid the decoder sees
  s<g>            the size mis-stated as the stock decoder sees it at grid g (fix.SIZE_GRID = 72 x grid / g): at 1008, s30 mimics the size error of 420
  rpbc            fix.RPB_CELLS: the RPB deltas in cells / 72 (x grid / 72)
  gstock          the stock RPB grid i/H instead of the patch-centre grid (size patch kept)
  qxy             fix.BOX_XY_CELLS: the query box centre also in cells / 72 (x, y x grid / 72)
  k72, k72e       key sine positions in the 72 frame ((i+1)/72, the grid in the top-left of a 72 x 72 frame): decoder only / also the DETR encoder
  crop            (p only) the ViT features cropped to the content cells before the DETR encoder, which and the decoder run at the content grid
  cropd           (p only) the DETR encoder on the whole canvas, its output cropped to the content cells for the decoder
  pad72, pad72z   the native features in the top-left of a 72 x 72 map of the ViT features of a grey 1008 image (pad72z: zeros), the DETR encoder
                  and decoder at 72 (the trained geometry, box patches the identity), boxes x 72 / grid
  c72             the content cells alone in the 72-cell frame of 1008 (no padding tokens): DETR encoder and decoder positions (i+1)/72, RPB grid i/72
                  (fix.GRID_FRAME), boxes in units of the 72 frame (no size patch), boxes x 72 / grid
  l<k>            the boxes after decoder layer k (0..5, 5 = the output) instead of the output
  keep            (s only) keep the variant's box patches on the stock ViT instead of forcing them off, e.g. 420s:nosize+keep
  ...+...         combinations, e.g. 1008:e30d30 or 420:e72d72+l2

    HF_TOKEN=offline HF_HUB_OFFLINE=1 python research/box_fix/residual.py 1008s:ship 420s:ship 420:ship 420:nobox 420:e72d72 [--n 300]"""
import argparse, collections, csv, json, os, sys, zipfile
import cv2, numpy as np, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
import export as E, fix
from transformers.models.sam3 import Sam3Model, Sam3Processor
from transformers.models.sam3.modeling_sam3 import Sam3DetrDecoder

CLASSES = ["person", "car", "dog", "cup"]
STOCK_COORDS, FIX_COORDS = fix._stock_get_coords, fix._get_coords_centre

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
ap.add_argument("--tag", default="")
ap.add_argument("--vit", nargs="*", default=None, help="ViT RoPE variants, each g<GLOBAL_ROPE>, w<WIN_ROPE_SCALE>, l<i.j...> (WIN_ROPE_LAYERS) joined by commas; one pass over the runs per variant, its name added to the tag")
ap.add_argument("--dets", default=os.path.join(ROOT, "output", "box_residual", "dets"))
args = ap.parse_args()

ann = json.load(open(f"{args.coco}/instances_val2017.json"))
cat = {c["name"]: c["id"] for c in ann["categories"]}
cid2k = {cat[n]: k for k, n in enumerate(CLASSES)}
by_img = collections.defaultdict(list)
for x in ann["annotations"]:
    if x["category_id"] in cid2k:
        by_img[x["image_id"]].append(x)
imgs = [im for im in sorted(ann["images"], key=lambda i: i["id"]) if any(not x["iscrowd"] for x in by_img[im["id"]])][:args.n]
z = zipfile.ZipFile(f"{args.coco}/val2017.zip")
items = []
for im in imgs:
    W, H = im["width"], im["height"]
    gt, crowd = collections.defaultdict(list), collections.defaultdict(list)
    for x in by_img[im["id"]]:
        b = x["bbox"]
        (crowd if x["iscrowd"] else gt)[cid2k[x["category_id"]]].append([b[0] / W, b[1] / H, (b[0] + b[2]) / W, (b[1] + b[3]) / H])
    ks = sorted(k for k in gt)
    items.append(dict(id=im["id"], file=im["file_name"], W=W, H=H, ks=ks, gt={k: np.array(gt[k]) for k in ks},
                      crowd={k: np.array(crowd[k]) for k in crowd}))
print("images", len(items), "labels", sum(len(v) for it in items for v in it["gt"].values()), flush=True)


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


def load_image(it, S, lb, canvas=None):
    img = cv2.imdecode(np.frombuffer(z.read("val2017/" + it["file"]), np.uint8), cv2.IMREAD_COLOR)
    if lb:
        s = S / max(it["W"], it["H"]); w, h = round(it["W"] * s), round(it["H"] * s)
        canvas = np.full((S, S, 3), 127.5, np.float32)
        canvas[:h, :w] = cv2.resize(img, (w, h)).astype(np.float32)
        x, sx, sy = canvas, w / S, h / S
    else:
        x, sx, sy = cv2.resize(img, (S, S)).astype(np.float32), 1.0, 1.0
    x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB) - 127.5) / 127.5
    if canvas:
        full = np.zeros((canvas, canvas, 3), np.float32); full[:S, :S] = x; x = full
    return torch.from_numpy(x).permute(2, 0, 1)[None], (sx, sy)


tok = os.environ.get("HF_TOKEN")
model = Sam3Model.from_pretrained("facebook/sam3", token=tok).half().to("cuda").eval()
proc = Sam3Processor.from_pretrained("facebook/sam3", token=tok)
TE, AM = E.encode_concepts(model, proc, CLASSES)
TE, AM = TE.cuda(), (AM > 0).cuda()
dec_mod = E._Decoder(model)
NPF = model.vision_encoder.neck.config.fpn_hidden_size // 2


def grid_resample(t, g):
    if t.shape[-1] == g:
        return t
    return F.interpolate(t.float(), size=(g, g), mode="bilinear", align_corners=False, antialias=g < t.shape[-1]).to(t.dtype)


def pos_for(g, B, frame=None):
    f = frame or g
    return E._sine_pos_enc(1, f, f, torch.device("cuda"), torch.float32, NPF)[:, :, :g, :g].to(torch.float16).expand(B, -1, -1, -1)


def parse(v):
    o = dict(box="ship", e=None, d=None, s=None, l=5, rpbc=False, k72=0, qxy=False, gstock=False, crop=False, cropd=False, pad=None, c72=False, keep=False)
    for p in v.split("+"):
        if p == "keep":
            o["keep"] = True
        elif p == "c72":
            o["c72"] = True
        elif p in ("pad72", "pad72z"):
            o["pad"] = p
        elif p in ("rpbc", "qxy", "gstock", "crop", "cropd"):
            o[p] = True
        elif p in ("k72", "k72e"):
            o["k72"] = 2 if p == "k72e" else 1
        elif p in ("ship", "nobox", "nosize"):
            o["box"] = p
        elif p.startswith("e") and "d" in p:
            a, b = p[1:].split("d"); o["e"], o["d"] = (None if a == "n" else int(a)), (None if b == "n" else int(b))
        elif p.startswith("s"):
            o["s"] = int(p[1:])
        elif p.startswith("l"):
            o["l"] = int(p[1:])
        else:
            raise ValueError(p)
    return o


@torch.no_grad()
def head(fpn2, ks, o, content=None):
    B = len(ks)
    if o["crop"]:
        fpn2 = fpn2[..., :content, :content]
    Hc = fpn2.shape[-1]
    if o["pad"]:
        canvas = (GREY.clone() if o["pad"] == "pad72" else torch.zeros_like(GREY))
        canvas[..., :Hc, :Hc] = fpn2
        fpn2 = canvas
    Hn = fpn2.shape[-1]
    ge = o["e"] or Hn
    feat = grid_resample(fpn2, ge).expand(B, -1, -1, -1)
    tf, tm = TE[ks], AM[ks]
    enc = model.detr_encoder(vision_features=[feat], text_features=tf, vision_pos_embeds=[pos_for(ge, B, 72 if o["k72"] == 2 or o["c72"] else None)], text_mask=tm)
    mem, mpos, shapes = enc.last_hidden_state, enc.pos_embeds_flattened, enc.spatial_shapes
    gd = o["d"] or ge
    if o["cropd"]:
        C = mem.shape[-1]
        mem = mem.transpose(1, 2).reshape(B, C, ge, ge)[..., :content, :content].flatten(2).transpose(1, 2).contiguous()
        ge = gd = content
        mpos = pos_for(gd, B).flatten(2).transpose(1, 2)
        shapes = torch.tensor([[gd, gd]], device=mem.device)
    if o["k72"]:
        mpos = pos_for(gd, B, 72).flatten(2).transpose(1, 2)
    if gd != ge:
        C = mem.shape[-1]
        mem = grid_resample(mem.transpose(1, 2).reshape(B, C, ge, ge), gd).flatten(2).transpose(1, 2).contiguous()
        mpos = pos_for(gd, B, 72 if o["k72"] else None).flatten(2).transpose(1, 2)
        shapes = torch.tensor([[gd, gd]], device=mem.device)
    fix.SIZE_GRID = 72 * gd / o["s"] if o["s"] else None
    fix.BOX_SIZE_FIX = o["box"] == "ship" and not o["c72"]
    fix.GRID_FRAME = 72 if o["c72"] else None
    fix.RPB_CELLS, fix.BOX_XY_CELLS = o["rpbc"], o["qxy"]
    Sam3DetrDecoder._get_coords = FIX_COORDS if o["box"] in ("ship", "nosize") and not o["gstock"] else STOCK_COORDS
    try:
        dec = model.detr_decoder(vision_features=mem, text_features=enc.text_features, vision_pos_encoding=mpos, text_mask=tm, spatial_shapes=shapes)
    finally:
        fix.SIZE_GRID, fix.BOX_SIZE_FIX, fix.RPB_CELLS, fix.BOX_XY_CELLS, fix.GRID_FRAME = None, True, False, False, None
        Sam3DetrDecoder._get_coords = FIX_COORDS
    k = o["l"]
    hid = dec.intermediate_hidden_states[k]
    boxes = (dec_mod._inv_sigmoid(dec.reference_boxes[k]) + model.detr_decoder.box_head(hid)).sigmoid()
    boxes = dec_mod._cxcywh_to_xyxy(boxes)
    if o["pad"] or o["c72"]:
        boxes = boxes * (72 / Hc)
    logits = model.dot_product_scoring(decoder_hidden_states=hid[None], text_features=enc.text_features, text_mask=tm).squeeze(-1)[0]
    scores = logits.sigmoid() * dec.presence_logits[-1].sigmoid()
    return boxes.float().cpu().numpy(), scores.float().cpu().numpy()


def evaluate(name, size, lb, preds):
    pairs, apr, ngt = [], collections.defaultdict(list), collections.Counter()
    nlab = nmatch = npred = 0
    for it, (boxes, scores, (sx, sy)) in zip(items, preds):
        for r, k in enumerate(it["ks"]):
            b = boxes[r].copy(); b[:, [0, 2]] /= sx; b[:, [1, 3]] /= sy
            d = np.c_[np.clip(b, 0, 1), scores[r]]
            d = nms(d[(d[:, 4] >= 0.05) & (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])])
            g = it["gt"][k]; ngt[k] += len(g); used = set()
            cr = it["crowd"].get(k, np.zeros((0, 4)))
            for row in d:
                c = iou(row, g) if len(g) else np.zeros(0)
                c = [(c[j], j) for j in range(len(g)) if j not in used]
                best = max(c, default=(0.0, -1))
                if best[0] >= 0.5:
                    used.add(best[1]); apr[k].append((row[4], 1))
                elif not crowd_hit(row, cr):
                    apr[k].append((row[4], 0))
            p = d[d[:, 4] >= 0.5]; npred += len(p); used = set(); nlab += len(g)
            for gb in g:
                if not len(p):
                    continue
                s = iou(gb, p[:, :4]); order = [j for j in np.argsort(-s) if j not in used]
                if order and s[order[0]] >= 0.3:
                    j = order[0]; used.add(j); nmatch += int(s[j] >= 0.5)
                    pairs.append([it["id"], k, it["W"], it["H"], *gb, *p[j, :4], s[j], p[j, 4]])
    aps = []
    for k in range(len(CLASSES)):
        rows = sorted(apr[k], key=lambda t: -t[0])
        if not ngt[k]:
            continue
        tp = np.cumsum([t for _, t in rows]); n = np.arange(1, len(rows) + 1)
        prec, rec = tp / n, tp / ngt[k]
        mono = np.maximum.accumulate(prec[::-1])[::-1]
        aps.append(float(np.sum(np.diff(np.concatenate([[0], rec])) * mono)))
    return pairs, dict(recall=nmatch / nlab, ap50=float(np.mean(aps)), labels=nlab, npred=npred)


def crowd_hit(r, crowds):
    for c in crowds:
        w, h = min(r[2], c[2]) - max(r[0], c[0]), min(r[3], c[3]) - max(r[1], c[1])
        if max(w, 0) * max(h, 0) >= 0.5 * (r[2] - r[0]) * (r[3] - r[1]):
            return True
    return False


def detections(preds):
    rows = []
    for i, (it, (boxes, scores, (sx, sy))) in enumerate(zip(items, preds)):
        for r, k in enumerate(it["ks"]):
            b = boxes[r].copy(); b[:, [0, 2]] /= sx; b[:, [1, 3]] /= sy
            d = np.c_[np.clip(b, 0, 1), scores[r]]
            d = nms(d[(d[:, 4] >= 0.05) & (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])])
            rows += [[i, k, *row] for row in d]
    return np.array(rows, np.float32)


def stock_vision(S):
    fix.set_fix(False)
    vit_override()
    try:
        return E._VisionEncoderFull(model, "cuda", S).cuda().eval().half()
    finally:
        fix.set_fix(True)
        vit_override()


os.makedirs(os.path.join(args.dets, ""), exist_ok=True)
GREY = None
if any("pad72" in r for r in args.runs):
    w = E._VisionEncoderFull(model, "cuda", 1008).cuda().eval().half()
    with torch.no_grad():
        GREY = w(torch.zeros(1, 3, 1008, 1008, device="cuda", dtype=torch.float16))[0]
    del w; torch.cuda.empty_cache()
VIT = {}


def vit_override():
    if "g" in VIT:
        fix.GLOBAL_ROPE = VIT["g"]
    if "w" in VIT:
        fix.WIN_ROPE_SCALE = VIT["w"]
    fix.WIN_ROPE_LAYERS = VIT.get("l")


def run_all(tag):
    groups = collections.OrderedDict()
    for r in args.runs:
        s, v = r.split(":", 1)
        groups.setdefault(s, []).append(v)
    stock_ok = True
    for s, variants in groups.items():
        lb, paste, stock = s.endswith("lb"), s.endswith("p"), s.endswith("s")
        S = int(s[:-2] if lb else s[:-1] if paste or stock else s)
        canvas = 1008 if paste else None
        if stock and not stock_ok:
            raise SystemExit(f"{s}: stock grids must come before the fixed ones (VIT_WINDOW 24 keeps a stale window)")
        stock_ok = stock_ok and stock
        w = stock_vision(S) if stock else E._VisionEncoderFull(model, "cuda", canvas or S).cuda().eval().half()
        feats, scales = [], []
        with torch.no_grad():
            for it in items:
                x, sc = load_image(it, S, lb, canvas)
                feats.append(w(x.cuda().half())[0].cpu()); scales.append(sc)
        del w; torch.cuda.empty_cache()
        print(f"[{s}] features {tuple(feats[0].shape)}", flush=True)
        for v in variants:
            o = parse(v)
            if stock and not o["keep"]:
                o["box"] = "nobox"
            preds = []
            for it, f, sc in zip(items, feats, scales):
                b, sco = head(f.cuda(), it["ks"], o, S // 14)
                if paste and not (o["crop"] or o["cropd"]):
                    b = b * (canvas / S)
                preds.append((b, sco, sc))
            name = f"{s}_{v}{tag}_n{len(items)}"
            np.savez_compressed(os.path.join(args.dets, name + ".npz"), dets=detections(preds), size=S, image_ids=np.array([it["id"] for it in items]))
            print(f"{name}: saved", flush=True)
            if s == "1008s" and not VIT:
                pairs, summ = evaluate(name, S, lb, preds)
                P = np.array([q[4:13] for q in pairs], np.float64); P = P[P[:, 8] >= 0.5]
                ew = (P[:, 6] - P[:, 4]) / (P[:, 2] - P[:, 0]) - 1; eh = (P[:, 7] - P[:, 5]) / (P[:, 3] - P[:, 1]) - 1
                row = dict(run=name, n_img=len(items), labels=summ["labels"], recall=round(summ["recall"], 4), ap50=round(summ["ap50"], 4),
                           w_pct=round(100 * ew.mean(), 3), h_pct=round(100 * eh.mean(), 3), miou=round(P[:, 8].mean(), 4))
                print("GT baseline", row, flush=True)
                path = os.path.join(HERE, "residual_gt.csv"); new = not os.path.exists(path)
                with open(path, "a", newline="") as fh:
                    cw = csv.DictWriter(fh, list(row)); new and cw.writeheader(); cw.writerow(row)
        del feats


for spec in (args.vit or [None]):
    VIT.clear()
    if spec:
        for p in spec.split(","):
            VIT[p[0]] = float(p[1:]) if p[0] == "w" else {int(x) for x in p[1:].split(".")} if p[0] == "l" else p[1:]
        VIT.setdefault("w", 1.0)
    fix.WIN_ROPE_SCALE = None
    vit_override()
    run_all(args.tag + (f"_{spec.replace(',', '')}" if spec else ""))
