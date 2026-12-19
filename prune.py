#!/usr/bin/env python3
"""Find the ViT sub-blocks that a given export config can do without, write them into a copy of the config and build that engine.

Every one of the 64 ViT sub-blocks (32 layers x attention, mlp) is switched off alone (output 0, the residual passes) on your images, at the
config's imgsz and fix setting, eager FP16, and compared with the unpruned model's own detections (no labels needed): same object = a reference
box over 0.5 and the best box of the same class at IoU >= 0.5. Blocks are then added in that order, least harmful first, as long as the mean
score drop of the same objects stays under --max-drop, no reference box is gone and no box over 0.5 appears where the reference had none.
The list goes into <config>_pruned.txt (the original is left alone; the diff is printed), then export.py builds it and both engines are timed.
The classes are those of the config (set-classes) or --classes (open-text). Not for prompt-free.

    python prune.py configs/set_classes.txt --images DIR [--n 40] [--max-drop 0.02] [--classes person car] [--no-build]
"""
import argparse, difflib, glob, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import config

T = 0.5


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def compare(ref, new, nc):
    per = [dict(n=0, change=[], under=0, gone=0, invented=0) for _ in range(nc)]
    for r, n in zip(ref, new):
        for c in range(nc):
            rc, ncand = r[(r[:, 5] == c) & (r[:, 4] >= 0.05)], n[(n[:, 5] == c) & (n[:, 4] >= 0.05)]
            for row in rc[rc[:, 4] >= T]:
                i, s = max(((iou(row, q), q[4]) for q in ncand), default=(0.0, 0.0))
                per[c]["n"] += 1
                if i >= 0.5: per[c]["change"].append(float(s - row[4])); per[c]["under"] += int(s < T)
                else: per[c]["gone"] += 1
            for row in ncand[ncand[:, 4] >= T]:
                if not any(iou(row, q) >= 0.5 for q in rc): per[c]["invented"] += 1
    ch = [x for p in per for x in p["change"]]
    return dict(drop=-float(sum(ch) / max(len(ch), 1)), gone=sum(p["gone"] for p in per), invented=sum(p["invented"] for p in per), per=per)


def search(a, cfg, classes, out):
    import cv2, numpy as np, torch
    import export as E, fix
    from transformers.models.sam3 import Sam3Model, Sam3Processor
    fix.set_fix(cfg["fix"])
    S, token = cfg["imgsz"], os.environ.get("HF_TOKEN")
    model = Sam3Model.from_pretrained(cfg["checkpoint"], token=token).half().to("cuda").eval()
    te, am = E.encode_concepts(model, Sam3Processor.from_pretrained(cfg["checkpoint"], token=token), classes)
    w = E.Sam3Wrapper(model, te, am, S).cuda().eval().half(); w.core.scale = w.core.scale.float()
    layers = model.vision_encoder.backbone.layers
    paths = sorted(p for p in glob.glob(os.path.join(a.images, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))[:a.n]
    assert paths, f"no .jpg/.png images in {a.images}"
    X = [torch.from_numpy((cv2.cvtColor(cv2.resize(cv2.imread(p), (S, S)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5).permute(2, 0, 1)[None].cuda().half() for p in paths]

    def run():
        with torch.no_grad():
            return [w(x)[0][0].float().cpu().numpy() for x in X]

    def cut(blocks):
        saved = [(layers[k], attr, getattr(layers[k], attr)) for attr, k in blocks]
        for attr, k in blocks: setattr(layers[k], attr, E.Zero(pair=attr == "attention"))
        return lambda: [setattr(l, attr, m) for l, attr, m in saved]

    ref = run()
    print(f"[prune] imgsz {S}, fix {cfg['fix']}, classes {classes}, {len(X)} images, {sum(int((r[:, 4] >= T).sum()) for r in ref)} reference boxes over {T}", flush=True)
    rank = []
    for k in range(len(layers)):
        for attr in ("attention", "mlp"):
            undo = cut([(attr, k)]); m = compare(ref, run(), len(classes)); undo()
            rank.append((m["gone"] + m["invented"] > 0, m["drop"], attr, k))
            print(f"  single {attr}:{k:<2d} drop {m['drop']:+.3f} gone {m['gone']} invented {m['invented']}", flush=True)
    rank.sort()
    chosen, best, misses = [], None, 0
    for bad, _, attr, k in rank:
        if bad or misses >= a.patience: break
        undo = cut(chosen + [(attr, k)]); m = compare(ref, run(), len(classes)); undo()
        ok = m["drop"] <= a.max_drop and m["gone"] == 0 and m["invented"] == 0
        print(f"  {'take' if ok else 'skip'} {attr}:{k:<2d} -> {len(chosen) + ok} blocks, drop {m['drop']:+.3f} gone {m['gone']} invented {m['invented']}", flush=True)
        if ok: chosen.append((attr, k)); best = m; misses = 0
        else: misses += 1
    json.dump(dict(chosen=chosen, result=best, classes=classes, images=len(X)), open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--images", required=True); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-drop", type=float, default=0.02, help="largest mean score drop of the same object")
    ap.add_argument("--patience", type=int, default=6, help="stop after this many rejected blocks in a row")
    ap.add_argument("--classes", nargs="+", help="open-text: the classes to rank on; set-classes: default the config's")
    ap.add_argument("--no-build", action="store_true"); ap.add_argument("--search-out", help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = config.read(a.config)
    assert cfg["mode"] != "prompt-free", "prune.py is for set-classes and open-text"
    assert not cfg["prune"], f"{a.config} already has a prune list: start from the unpruned config"
    classes = a.classes or cfg["classes"]
    assert classes, "open-text needs --classes to rank on"
    if a.search_out:
        return search(a, cfg, classes, a.search_out)

    stem = os.path.splitext(a.config)[0]
    out_json, new_cfg = stem + "_pruned.json", stem + "_pruned.txt"
    out_json = os.path.join(ROOT, "output", "prune", os.path.basename(out_json)); os.makedirs(os.path.dirname(out_json), exist_ok=True)
    subprocess.run([sys.executable, __file__, *sys.argv[1:], "--search-out", out_json], check=True)
    res = json.load(open(out_json))
    if not res["chosen"]:
        sys.exit(f"[prune] no sub-block passes --max-drop {a.max_drop} with nothing gone or invented: nothing to write")
    prune = ", ".join(f"{attr}:{k}" for attr, k in res["chosen"])
    old = open(a.config).read().splitlines(keepends=True)
    keys = {"prune": prune}
    if cfg["mode"] == "set-classes": keys["classes"] = ", ".join(classes)
    new = [f"{l.split('=')[0].strip()} = {keys.pop(l.split('=')[0].strip())}\n" if l.split("=")[0].strip() in keys else l for l in old]
    new += [f"{k} = {v}\n" for k, v in keys.items()]
    open(new_cfg, "w").writelines(new)
    sys.stdout.writelines(difflib.unified_diff(old, new, a.config, new_cfg))
    m = res["result"]
    print(f"\n[prune] {len(res['chosen'])} ViT sub-blocks, {res['images']} images: same object mean score drop {m['drop']:+.3f}, gone {m['gone']}, invented {m['invented']}")
    for c, p in zip(res["classes"], m["per"]):
        ch = p["change"]
        print(f"  {c:>12}: {p['n']} reference boxes, {p['n'] - p['under'] - p['gone']} still over {T}, mean score change {sum(ch) / max(len(ch), 1):+.3f}, "
              f"worst {min(ch, default=0):+.3f}, gone {p['gone']}, invented {p['invented']}")
    if a.no_build:
        return
    subprocess.run([sys.executable, os.path.join(ROOT, "export.py"), new_cfg], check=True)
    import bench
    engines = []
    for path in (a.config, new_cfg):
        d = config.engine_dir(config.read(path))
        e = os.path.join(d, "sam3.engine" if cfg["mode"] == "set-classes" else "vision_decoder.engine")
        if os.path.exists(e): engines.append(e)
        else: print(f"[prune] no engine at {e}: build it with export.py {path} to compare speed")
    bench.bench_cool(engines, [1] + ([4] if cfg["max_batch"] >= 4 else []), 1, 62)


if __name__ == "__main__":
    main()
