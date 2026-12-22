#!/usr/bin/env python3
"""Write manifest.json (ovd/1 baked, ovd/2 text) into an engine folder that already exists, without rebuilding it; export.py writes it for new builds.
The engine is checked against the export config first: input size, max batch and the number of detection rows (classes or slots x 200).

    python3 tools/manifest.py configs/baked.txt --set classes=car,truck
    python3 tools/manifest.py configs/text.txt --set slots=2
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
    if cfg["mode"] == "text":
        import ctypes
        ctypes.CDLL(os.path.join(out_dir, m["classes"]["plugin"]), mode=ctypes.RTLD_GLOBAL)
    io = engine_io(engine)
    W, H, B = m["input"]["width"], m["input"]["height"], cfg["max_batch"]
    shape, mx = io[m["input"]["name"]]
    assert shape[-2:] == (H, W), f"{engine} takes {shape[-2:]}, the config says {W}x{H}"
    assert mx[0] == B, f"{engine} has max batch {mx[0]}, the config says max_batch = {B}"
    k = len(cfg["classes"]) if cfg["mode"] == "baked" else cfg["slots"]
    n = io["detections"][0][1]
    assert n == k * 200, f"{engine} has {n} detection rows, not {k} x 200"
    if cfg["mode"] == "text":
        text = os.path.normpath(os.path.join(out_dir, m["classes"]["text_encoder"]["engine"]))
        assert os.path.exists(text), f"no text encoder at {text}"
    config.write_manifest(cfg, out_dir)


if __name__ == "__main__":
    main()
