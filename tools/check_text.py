"""Check a text engine (mode = text, K plugin slots, plugin/) against baked engines: the plugin is fed the text features of a class list,
the engine runs on COCO val2017 images, and its detections are compared slot by slot with a baked engine of the same classes. Several --phase entries run
one after the other in the same execution context (a live class change). Features come from the PyTorch text encoder (as export.py bakes them, --text torch)
or from the shared text_encoder.engine the text folder's manifest names (--text weight/sam3_672_text4, the runtime path).

    python tools/check_text.py weight/sam3_672_text4/sam3.engine --imgsz 672 \
        --phase person,car=weight/sam3_672_baked_person_car/sam3.engine --phase car,truck=weight/sam3_672_baked_car_truck/sam3.engine"""
import argparse, ctypes, json, os, sys, time, zipfile

import numpy as np
import tensorrt as trt
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
PLUGIN = os.path.join(ROOT, "output", "plugin_build", "libovd_text.so")


def load_plugin(path=PLUGIN):
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    lib.ovd_set_text.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.ovd_text_version.restype = ctypes.c_ulonglong
    return lib


def encode_torch(classes):
    sys.path.insert(0, ROOT)
    import export
    from transformers.models.sam3 import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained("facebook/sam3").eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    out = {}
    for c in classes:
        f, m = export.encode_concepts(model, proc, [c])
        out[c] = (f[0].half().cuda(), (m[0] > 0).cuda())
    del model
    export.free_memory()
    return out


def encode_engine(folder, classes):
    from trt_run import Engine
    from transformers import AutoTokenizer
    man = json.load(open(os.path.join(folder, "manifest.json")))
    te = man["classes"]["text_encoder"]
    tok = AutoTokenizer.from_pretrained(te["tokenizer"])
    enc = Engine(os.path.join(folder, te["engine"]))
    out = {}
    for c in classes:
        t = tok([c], padding="max_length", max_length=32, truncation=True, return_tensors="pt")
        o = enc(**{te["inputs"]["ids"]: t["input_ids"], te["inputs"]["mask"]: t["attention_mask"]})
        out[c] = (o[te["outputs"]["features"]][0].clone(), o[te["outputs"]["mask"]][0].clone())
    del enc
    return out


def images(n, coco):
    import cv2
    ann = json.load(open(os.path.join(coco, "instances_val2017.json")))
    z = zipfile.ZipFile(os.path.join(coco, "val2017.zip"))
    names = [im["file_name"] for im in sorted(ann["images"], key=lambda i: i["id"])[:n]]
    out = []
    for n_ in names:
        img = cv2.imdecode(np.frombuffer(z.read("val2017/" + n_), np.uint8), cv2.IMREAD_COLOR)
        out.append(img)
    return out


def pixels(img, size):
    import cv2
    from trt_run import wh
    x = (cv2.cvtColor(cv2.resize(img, wh(size)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
    return torch.from_numpy(x).permute(2, 0, 1)[None].contiguous().cuda()


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def compare(det, ref, thr):
    """det, ref [Q,6] of one slot: kept = score >= thr; matched by IoU >= 0.5 to the best reference box."""
    a, b = det[det[:, 4] >= thr], ref[ref[:, 4] >= thr]
    if len(a) == 0 or len(b) == 0:
        return len(a), len(b), [], []
    m = iou(a, b)
    best = m.argmax(1)
    ious = m[np.arange(len(a)), best]
    ok = ious >= 0.5
    return len(a), len(b), list(ious[ok]), list(np.abs(a[ok, 4] - b[best[ok], 4]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine")
    p.add_argument("--phase", action="append", required=True, metavar="CLASSES=BAKED_ENGINE")
    p.add_argument("--text", default="torch", help="torch, or an ovd/2 text folder whose manifest names the text encoder")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--imgsz", default="672", help="S or WxH")
    p.add_argument("--thr", type=float, default=0.3)
    p.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
    a = p.parse_args()
    phases = [(ph.split("=")[0].split(","), ph.split("=")[1]) for ph in a.phase]
    allc = sorted({c for cl, _ in phases for c in cl})
    feats = encode_torch(allc) if a.text == "torch" else encode_engine(a.text, allc)
    lib = load_plugin()
    from trt_run import Engine
    ext = Engine(a.engine)
    imgs = [pixels(i, a.imgsz) for i in images(a.n, a.coco)]
    for classes, ref_path in phases:
        f = torch.stack([feats[c][0] for c in classes]).contiguous()
        m = torch.stack([feats[c][1] for c in classes]).contiguous()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rc = lib.ovd_set_text(f.data_ptr(), m.data_ptr(), len(classes))
        t_set = (time.perf_counter() - t0) * 1e3
        assert rc == 0, f"ovd_set_text returned {rc}"
        outs = [ext(pixel_values=x)["detections"][0].float().cpu().numpy() for x in imgs]
        ref_eng = Engine(ref_path)
        refs = [ref_eng(pixel_values=x)["detections"][0].float().cpu().numpy() for x in imgs]
        del ref_eng
        torch.cuda.empty_cache()
        K = outs[0].shape[0] // 200
        gen = lib.ovd_text_version() % 8
        tags = {int(round(v)) // K for o in outs for v in o[:, 5]}
        assert tags == {gen}, f"generation tag {tags} in the class column, expected {gen} (class = slot + K * gen)"
        for o in outs:
            o[:, 5] -= gen * K
        print(f"\n[{','.join(classes)}] set in {t_set:.2f} ms (version {lib.ovd_text_version()}, tag {gen} ok), engine slots {K}, reference {ref_path}")
        diff = max(float(np.abs(o[:len(classes) * 200] - r[:len(classes) * 200]).max()) for o, r in zip(outs, refs))
        print(f"  max |delta| over all raw rows: {diff:.4f}")
        for s, c in enumerate(classes):
            na = nb = 0; ious, dsc = [], []
            for o, r in zip(outs, refs):
                x = compare(o[s * 200:(s + 1) * 200], r[s * 200:(s + 1) * 200], a.thr)
                na += x[0]; nb += x[1]; ious += x[2]; dsc += x[3]
            print(f"  slot {s} {c:>10}: {na} vs {nb} boxes >= {a.thr}, matched {len(ious)}, IoU mean {np.mean(ious) if ious else 0:.4f} min "
                  f"{np.min(ious) if ious else 0:.4f}, |score delta| mean {np.mean(dsc) if dsc else 0:.4f} max {np.max(dsc) if dsc else 0:.4f}")
        rest = max((float(o[len(classes) * 200:, 4].max()) for o in outs), default=0.0) if K > len(classes) else None
        if rest is not None:
            print(f"  unused slots {len(classes)}..{K - 1}: max score {rest:.4f}")


if __name__ == "__main__":
    main()
