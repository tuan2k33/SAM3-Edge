"""Export configs (configs/*.txt, section [export]): read, override, name the engine folder, describe it in manifest.json (contract ovd/1). No torch import, so the DeepStream side can use it.

    cfg = config.read("configs/set_classes.txt", ["classes=person,car", "imgsz=588"])
    config.engine_dir(cfg)  ->  weight/sam3_588_set-classes_person_car/
"""
import configparser
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PATCH = 14
MODES = ("set-classes", "open-text", "prompt-free")
DEFAULTS = dict(mode="", imgsz="420", fix="true", checkpoint="facebook/sam3", opset="17", device="cpu",
                min_batch="1", opt_batch="4", max_batch="", classes="", k_max="5", grid_stride="2",
                min_area="0.003", max_area="1.0", trt_args="", prune="")
MAX_BATCH = {"set-classes": 16, "open-text": 4, "prompt-free": 1}
CONTRACT = "ovd/1"
CTX_LEN = 32
TEXT_DIM = 256


def normalize_class(c):
    return "-".join(c.strip().split())


def parse_prune(text):
    out = []
    for item in text.replace("\n", ",").split(","):
        if item.strip():
            attr, k = item.strip().split(":")
            assert attr.strip() in ("attention", "mlp"), f"prune: {item!r} is not attention:N or mlp:N"
            out.append((attr.strip(), int(k)))
    return tuple(out)


def read(path, sets=()):
    p = configparser.ConfigParser()
    assert p.read(path), f"no export config at {path}"
    raw = dict(DEFAULTS)
    for k, v in p["export"].items():
        assert k in DEFAULTS, f"{path}: unknown key {k!r} in [export] (known: {', '.join(DEFAULTS)})"
        raw[k] = v
    for s in sets:
        k, _, v = s.partition("=")
        assert k.strip() in DEFAULTS, f"--set {s!r}: unknown key (known: {', '.join(DEFAULTS)})"
        raw[k.strip()] = v.strip()
    assert raw["mode"] in MODES, f"{path}: mode must be one of {MODES}"
    imgsz = int(raw["imgsz"])
    if imgsz % PATCH:
        print(f"[Config] WARNING: imgsz {imgsz} is not a multiple of {PATCH}, using {imgsz // PATCH * PATCH}")
        imgsz -= imgsz % PATCH
    fix = raw["fix"].strip().lower()
    assert fix in ("true", "false"), f"fix must be true or false, not {raw['fix']!r}"
    return dict(
        path=os.path.abspath(path), mode=raw["mode"], imgsz=imgsz, fix=fix == "true", checkpoint=raw["checkpoint"], opset=int(raw["opset"]),
        device=raw["device"], min_batch=int(raw["min_batch"]), opt_batch=int(raw["opt_batch"]),
        max_batch=int(raw["max_batch"]) if raw["max_batch"].strip() else MAX_BATCH[raw["mode"]],
        classes=[c.strip() for c in raw["classes"].split(",") if c.strip()], k_max=int(raw["k_max"]), grid_stride=int(raw["grid_stride"]),
        min_area=float(raw["min_area"]), max_area=float(raw["max_area"]), trt_args=raw["trt_args"], prune=parse_prune(raw["prune"]))


def variant_tag(cfg):
    return ("_pruned" if cfg["prune"] else "") + ("" if cfg["fix"] else "_stock")


def engine_dir(cfg, classes=None):
    S, mode = cfg["imgsz"], cfg["mode"]
    if mode == "set-classes":
        name = f"sam3_{S}_set-classes_" + "_".join(normalize_class(c) for c in (classes if classes is not None else cfg["classes"]))
    else:
        name = f"sam3_{S}_{mode}"
    return os.path.join(ROOT, "weight", name + variant_tag(cfg))


def manifest(cfg, classes=None):
    S, mode = cfg["imgsz"], cfg["mode"]
    classes = cfg["classes"] if classes is None else classes
    m = dict(contract=CONTRACT, model="sam3", engine="vision_decoder.engine" if mode == "open-text" else "sam3.engine",
             input=dict(name="pixel_values", size=S, color="RGB", resize="stretch", mean=127.5, scale=1 / 127.5),
             outputs=dict(detections="detections", masks="masks"), max_batch=cfg["max_batch"])
    if mode == "set-classes":
        m["classes"] = dict(mode="baked", labels=list(classes))
    elif mode == "open-text":
        m["classes"] = dict(mode="text", k_max=cfg["k_max"], max_len=CTX_LEN, dim=TEXT_DIM,
                            inputs=dict(features="text_features", mask="text_mask"),
                            text_encoder=dict(engine="text_encoder.engine", tokenizer=cfg["checkpoint"],
                                              inputs=dict(ids="input_ids", mask="attention_mask"),
                                              outputs=dict(features="text_features", mask="text_mask")))
    else:
        m["classes"] = dict(mode="none")
        m["postprocess"] = "host"
    m["source"] = dict(exporter="SAM3-Edge export.py", mode=mode, checkpoint=cfg["checkpoint"], fix=cfg["fix"],
                       prune=[f"{a}:{k}" for a, k in cfg["prune"]])
    return m


def write_manifest(cfg, out_dir, classes=None):
    path = os.path.join(out_dir, "manifest.json")
    with open(path, "w") as f:
        json.dump(manifest(cfg, classes), f, indent=2)
        f.write("\n")
    print(f"[Manifest] {path}")
    return path


def resolve(path, base):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(base)), path))


def engine_imgsz(engine_path):
    import tensorrt as trt
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(engine_path, "rb").read())
    S = int(eng.get_tensor_shape("pixel_values")[-1])
    del eng
    return S


def check_engine(engine_path, cfg):
    S = engine_imgsz(engine_path)
    if S != cfg["imgsz"]:
        raise SystemExit(f"ERROR: {engine_path} takes {S} x {S} images but the export config {cfg['path']} says imgsz = {cfg['imgsz']}: "
                         f"re-export with that config or fix its imgsz")
