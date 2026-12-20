"""Export configs (configs/*.txt, section [export]): read, override, name the engine folder, describe it in manifest.json (contract ovd/1). No torch import.

    cfg = config.read("configs/baked.txt", ["classes=person,car", "imgsz=588"])
    config.engine_dir(cfg)  ->  weight/sam3_588_baked_person_car/
"""
import configparser
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PATCH = 14
MODES = ("baked", "text")
DEFAULTS = dict(mode="", imgsz="420", fix="true", checkpoint="facebook/sam3", opset="17", device="cpu",
                min_batch="1", opt_batch="4", max_batch="", classes="", k_max="5", compact_slots="false", trt_args="", prune="")
MAX_BATCH = {"baked": 16, "text": 4}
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
    compact = raw["compact_slots"].strip().lower()
    assert compact in ("true", "false"), f"compact_slots must be true or false, not {raw['compact_slots']!r}"
    assert compact == "false" or raw["mode"] == "text", "compact_slots applies to the text mode only"
    return dict(
        path=os.path.abspath(path), mode=raw["mode"], imgsz=imgsz, fix=fix == "true", checkpoint=raw["checkpoint"], opset=int(raw["opset"]),
        device=raw["device"], min_batch=int(raw["min_batch"]), opt_batch=int(raw["opt_batch"]),
        max_batch=int(raw["max_batch"]) if raw["max_batch"].strip() else MAX_BATCH[raw["mode"]],
        classes=[c.strip() for c in raw["classes"].split(",") if c.strip()], k_max=int(raw["k_max"]), compact_slots=compact == "true",
        trt_args=raw["trt_args"], prune=parse_prune(raw["prune"]))


def variant_tag(cfg):
    return ("_compact" if cfg["compact_slots"] else "") + ("_pruned" if cfg["prune"] else "") + ("" if cfg["fix"] else "_stock")


def engine_dir(cfg, classes=None):
    S, mode = cfg["imgsz"], cfg["mode"]
    if mode == "baked":
        name = f"sam3_{S}_baked_" + "_".join(normalize_class(c) for c in (classes if classes is not None else cfg["classes"]))
    else:
        name = f"sam3_{S}_{mode}"
    return os.path.join(ROOT, "weight", name + variant_tag(cfg))


def manifest(cfg, classes=None):
    S, mode = cfg["imgsz"], cfg["mode"]
    classes = cfg["classes"] if classes is None else classes
    m = dict(contract=CONTRACT, model="sam3", engine="vision_decoder.engine" if mode == "text" else "sam3.engine",
             input=dict(name="pixel_values", size=S, color="RGB", resize="stretch", mean=127.5, scale=1 / 127.5),
             outputs=dict(detections="detections", masks="masks"), max_batch=cfg["max_batch"])
    if mode == "baked":
        m["classes"] = dict(mode="baked", labels=list(classes))
    else:
        m["classes"] = dict(mode="text", k_max=cfg["k_max"], max_len=CTX_LEN, dim=TEXT_DIM,
                            inputs=dict(features="text_features", mask="text_mask"),
                            text_encoder=dict(engine="text_encoder.engine", tokenizer=cfg["checkpoint"],
                                              inputs=dict(ids="input_ids", mask="attention_mask"),
                                              outputs=dict(features="text_features", mask="text_mask")))
    m["source"] = dict(exporter="SAM3-Edge export.py", mode=mode, checkpoint=cfg["checkpoint"], fix=cfg["fix"],
                       prune=[f"{a}:{k}" for a, k in cfg["prune"]])
    if mode == "text":
        m["source"]["compact_slots"] = cfg["compact_slots"]
    return m


def write_manifest(cfg, out_dir, classes=None):
    path = os.path.join(out_dir, "manifest.json")
    with open(path, "w") as f:
        json.dump(manifest(cfg, classes), f, indent=2)
        f.write("\n")
    print(f"[Manifest] {path}")
    return path
