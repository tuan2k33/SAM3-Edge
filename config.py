"""Export configs (configs/*.txt, section [export]): read, override, name the engine folder, describe it in manifest.json (contract ovd/1 baked, ovd/2 text). No torch import.

    cfg = config.read("configs/baked.txt", ["classes=person,car", "imgsz=588"])
    config.engine_dir(cfg)  ->  weight/sam3_588_baked_person_car/
"""
import configparser
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PATCH = 14
MODES = ("baked", "text")
DEFAULTS = dict(mode="", imgsz="672", fix="true", checkpoint="facebook/sam3", opset="17", device="cpu",
                min_batch="1", opt_batch="4", max_batch="", classes="", trt_args="", prune="", slots="4")
MAX_BATCH = {"baked": 16, "text": 4}
CONTRACT = {"baked": "ovd/1", "text": "ovd/2"}
CTX_LEN = 32
TEXT_DIM = 256
ENCODER = "sam3_text_encoder"
ENCODER_BATCH = 4
GEN_MOD = 8


def class_label(c):
    return c.split("@", 1)[0].strip()


def normalize_class(c):
    return "-".join(class_label(c).split())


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
    sides = []
    for v in raw["imgsz"].lower().split("x"):
        v = int(v)
        if v % PATCH:
            print(f"[Config] WARNING: imgsz side {v} is not a multiple of {PATCH}, using {v // PATCH * PATCH}")
            v -= v % PATCH
        sides.append(v)
    assert len(sides) in (1, 2), f"imgsz {raw['imgsz']!r}: S or WxH"
    assert max(sides) <= 1008, f"imgsz {raw['imgsz']!r}: a side over 1008, the size SAM3 was trained at, is not supported"
    imgsz = sides[0] if len(sides) == 1 or sides[0] == sides[1] else tuple(sides)
    fix = raw["fix"].strip().lower()
    assert fix in ("true", "false"), f"fix must be true or false, not {raw['fix']!r}"
    max_batch = int(raw["max_batch"]) if raw["max_batch"].strip() else MAX_BATCH[raw["mode"]]
    slots = int(raw["slots"])
    assert slots >= 1, f"slots {slots} must be at least 1"
    return dict(
        path=os.path.abspath(path), mode=raw["mode"], imgsz=imgsz, fix=fix == "true", checkpoint=raw["checkpoint"], opset=int(raw["opset"]),
        device=raw["device"], min_batch=int(raw["min_batch"]), opt_batch=int(raw["opt_batch"]),
        max_batch=max_batch, slots=slots,
        classes=[c.strip() for c in raw["classes"].split(",") if c.strip()],
        trt_args=raw["trt_args"], prune=parse_prune(raw["prune"]))


def size_tag(imgsz):
    return str(imgsz) if isinstance(imgsz, int) else f"{imgsz[0]}x{imgsz[1]}"


def variant_tag(cfg):
    return ("_pruned" if cfg["prune"] else "") + ("" if cfg["fix"] else "_stock")


def engine_dir(cfg, classes=None):
    S, mode = size_tag(cfg["imgsz"]), cfg["mode"]
    if mode == "baked":
        cl = classes if classes is not None else cfg["classes"]
        name = f"sam3_{S}_baked_" + "_".join(normalize_class(c) for c in cl)
    else:
        name = f"sam3_{S}_text{cfg['slots']}"
    return os.path.join(ROOT, "weight", name + variant_tag(cfg))


def encoder_dir():
    return os.path.join(ROOT, "weight", ENCODER)


def manifest(cfg, classes=None):
    S, mode = cfg["imgsz"], cfg["mode"]
    W, H = (S, S) if isinstance(S, int) else S
    inp = dict(name="pixel_values", **(dict(size=S) if W == H else {}), width=W, height=H, color="RGB", resize="stretch", mean=127.5, scale=1 / 127.5)
    source = dict(exporter="SAM3-Edge export.py", mode=mode, checkpoint=cfg["checkpoint"], fix=cfg["fix"], prune=[f"{a}:{k}" for a, k in cfg["prune"]])
    if mode == "text":
        K = cfg["slots"]
        cls = dict(mode="text", slots=K, max_len=CTX_LEN, dim=TEXT_DIM, plugin="libovd_text.so", set="ovd_set_text", version="ovd_text_version",
                   generation=dict(mod=GEN_MOD, stride=K),
                   text_encoder=dict(engine=f"../{ENCODER}/text_encoder.engine", tokenizer=cfg["checkpoint"],
                                     inputs=dict(ids="input_ids", mask="attention_mask"), outputs=dict(features="text_features", mask="text_mask")))
    else:
        cls = dict(mode="baked", labels=[class_label(c) for c in (cfg["classes"] if classes is None else classes)])
    return dict(contract=CONTRACT[mode], model="sam3", engine="sam3.engine", input=inp, outputs=dict(detections="detections", masks="masks"),
                max_batch=cfg["max_batch"], classes=cls, source=source)


def write_manifest(cfg, out_dir, classes=None):
    path = os.path.join(out_dir, "manifest.json")
    with open(path, "w") as f:
        json.dump(manifest(cfg, classes), f, indent=2)
        f.write("\n")
    print(f"[Manifest] {path}")
    return path
