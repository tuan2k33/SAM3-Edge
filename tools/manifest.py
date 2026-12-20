#!/usr/bin/env python3
"""Write manifest.json (contract ovd/1) into an engine folder that already exists, without rebuilding it; export.py writes it for new builds.
The engine is checked against the export config first: input size, max batch and, for set-classes, the number of class slots.

    python3 tools/manifest.py configs/set_classes.txt --set classes=car,truck
    python3 tools/manifest.py configs/open_text.txt [--output-dir weight/sam3_420_open-text]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def engine_io(path):
    import tensorrt as trt
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, "rb").read())
    assert eng is not None, f"{path} does not load in TensorRT {trt.__version__}"
    io = {}
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        inp = eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT
        shape = tuple(eng.get_tensor_shape(n))
        io[n] = (shape, tuple(eng.get_tensor_profile_shape(n, 0)[2]) if inp and -1 in shape else shape)
    del eng
    return io


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--output-dir")
    a = p.parse_args()
    cfg = config.read(a.config, a.set)
    out_dir = a.output_dir or config.engine_dir(cfg)
    m = config.manifest(cfg)
    engine = os.path.join(out_dir, m["engine"])
    assert os.path.exists(engine), f"no engine at {engine}"
    io = engine_io(engine)
    S, B = cfg["imgsz"], cfg["max_batch"]
    shape, mx = io[m["input"]["name"]]
    assert shape[-2:] == (S, S), f"{engine} takes {shape[-2:]}, the config says imgsz = {S}"
    assert mx[0] == B, f"{engine} has max batch {mx[0]}, the config says max_batch = {B}"
    if cfg["mode"] == "set-classes":
        n = io["detections"][0][1]
        assert n == len(cfg["classes"]) * 200, f"{engine} has {n} detection rows, not {len(cfg['classes'])} classes x 200"
        labels = os.path.join(out_dir, "labels.txt")
        if os.path.exists(labels):
            have = [l.strip() for l in open(labels) if l.strip()]
            assert have == cfg["classes"], f"{labels} lists {have}, the config says {cfg['classes']}"
    if cfg["mode"] == "open-text":
        assert io["text_features"][1][1] == cfg["k_max"], f"{engine} has {io['text_features'][1][1]} class slots, the config says k_max = {cfg['k_max']}"
        text = os.path.join(out_dir, m["classes"]["text_encoder"]["engine"])
        assert os.path.exists(text), f"no text encoder at {text}"
    config.write_manifest(cfg, out_dir)


if __name__ == "__main__":
    main()
