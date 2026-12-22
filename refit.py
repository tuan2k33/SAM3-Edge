"""Baked shell engines: build an engine whose class text (text_features, text_mask) stays refittable, then write one engine per class set by refitting
those two weights instead of building (export.py runs both in a child process, so the builder does not share the 7 GB with torch).

    python refit.py build  <baked sam3.onnx> <shell.engine> --batch 1 2 4 --size 672 [--trt-args "--memPoolSize=workspace:1536 --builderOptimizationLevel=3"]
    python refit.py refit  <shell.engine> <out sam3.engine> <text.npz>     (text_features [N,32,256], text_mask [N,32])
build exits with 2 when --trt-args has a flag it does not translate (export.py then builds with trtexec)."""
import argparse, os, shlex, sys, time
import numpy as np
import tensorrt as trt

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = trt.Logger(trt.Logger.WARNING)
REFIT = ("text_features", "text_mask")
UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}


def translate(trt_args):
    out = {}
    for f in shlex.split(trt_args or ""):
        k, _, v = f.partition("=")
        if k == "--memPoolSize" and v.startswith("workspace:"):
            n = v.split(":", 1)[1]
            out["workspace"] = int(float(n[:-1]) * UNITS[n[-1].upper()]) if n[-1].upper() in UNITS else int(float(n) * UNITS["M"])
        elif k == "--builderOptimizationLevel":
            out["level"] = int(v)
        else:
            return None
    return out


def build(onnx_path, engine_path, batch, size, opts):
    t0 = time.perf_counter()
    b = trt.Builder(LOG)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(net, LOG)
    if not p.parse_from_file(onnx_path):
        raise RuntimeError("; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
    c = b.create_builder_config()
    c.set_flag(trt.BuilderFlag.REFIT_INDIVIDUAL)
    for n in REFIT:
        if not net.mark_weights_refittable(n):
            raise RuntimeError(f"{n} is not a weight of {onnx_path}")
    if "workspace" in opts:
        c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, opts["workspace"])
    if "level" in opts:
        c.builder_optimization_level = opts["level"]
    prof = b.create_optimization_profile()
    prof.set_shape("pixel_values", *[(k, 3, size, size) for k in batch])
    c.add_optimization_profile(prof)
    cache_path = os.path.join(ROOT, "weight", "timing.cache")
    c.set_timing_cache(c.create_timing_cache(open(cache_path, "rb").read() if os.path.exists(cache_path) else b""), False)
    plan = b.build_serialized_network(net, c)
    if plan is None:
        raise RuntimeError("build failed")
    tmp = engine_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(plan)
    os.replace(tmp, engine_path)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        f.write(memoryview(c.get_timing_cache().serialize()))
    print(f"[Shell] {engine_path} built in {time.perf_counter() - t0:.0f}s", flush=True)


def refit(shell_path, engine_path, npz):
    t0 = time.perf_counter()
    z = np.load(npz)
    eng = trt.Runtime(LOG).deserialize_cuda_engine(open(shell_path, "rb").read())
    r = trt.Refitter(eng, LOG)
    keep = {"text_features": np.ascontiguousarray(z["text_features"].astype(np.float16)), "text_mask": np.ascontiguousarray(z["text_mask"].astype(bool))}
    for n, v in keep.items():
        if not r.set_named_weights(n, trt.Weights(v)):
            raise RuntimeError(f"refit {n}: shape {v.shape} does not fit the shell")
    if r.get_missing_weights() or not r.refit_cuda_engine():
        raise RuntimeError(f"refit failed (missing {r.get_missing_weights()})")
    with open(engine_path, "wb") as f:
        f.write(eng.serialize())
    print(f"[Refit] {engine_path} from {shell_path} in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build"); a.add_argument("onnx"); a.add_argument("engine"); a.add_argument("--batch", type=int, nargs=3, required=True)
    a.add_argument("--size", type=int, required=True); a.add_argument("--trt-args", default="")
    a = sp.add_parser("refit"); a.add_argument("shell"); a.add_argument("engine"); a.add_argument("npz")
    x = ap.parse_args()
    if x.cmd == "build":
        opts = translate(x.trt_args)
        if opts is None:
            print(f"[Shell] trt_args {x.trt_args!r}: a flag the shell builder does not translate", flush=True)
            sys.exit(2)
        build(x.onnx, x.engine, x.batch, x.size, opts)
    else:
        refit(x.shell, x.engine, x.npz)
