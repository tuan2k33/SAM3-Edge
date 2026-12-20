"""TensorRT per-layer times of an engine (trtexec --dumpProfile --separateProfileRun), grouped back into the blocks of eager.py by the ONNX node
names TensorRT keeps in its layer names. Myelin kernels without a node name (__myl_*, _gemm_mha_*) go to the block of the nearest named layer
before them in the same Myelin graph (_myl<N>_), else the nearest after it ("by order": a residual add + LayerNorm between two ViT layers lands
in the earlier one). A fused layer whose names span several blocks is reported as `fused: a..b`; what is left is `unattributed`. End-to-end time is trtexec's GPU compute median of the run without profiling; device memory is the execution context's.

    python research/profile/trt.py ENGINE --batch 1 4 [--tag e420_k1]
    -> research/profile/trt_<tag>_b<batch>.json (+ the raw trtexec profile in output/profile/)"""
import argparse, json, os, re, subprocess
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(ROOT, "output", "profile")

RULES = [
    (r"vision_enc/patch_embed|vit_pos_embed|vision_enc/layer_norm|vision_enc/dropout", "vit_embed"),
    (r"vision_enc/layers\.(\d+)/", "vit_layer"),
    (r"vision_enc/neck|fpn_pos", "fpn_neck"),
    (r"prompt_cross_attn", "mask:prompt_cross_attn"),
    (r"pixel_decoder", "mask:pixel_decoder"),
    (r"instance_proj", "mask:instance_projection"),
    (r"mask_embedder|Einsum|einsum|/core/Sigmoid", "mask:mask_embedder+einsum"),
    (r"/core/Resize", "mask:resize_36"),
    (r"detr_encoder", "detr_encoder"),
    (r"detr_decoder|box_head|dot_product_scoring|/core/decoder/", "detr_decoder"),
]


def blocks_of(name, glob):
    out = []
    for part in re.split(r" \+ |\.\.\.|\[|\]|,", name):
        for pat, blk in RULES:
            m = re.search(pat, part)
            if m:
                if blk == "vit_layer":
                    i = int(m.group(1)); blk = f"vit_layer_{i:02d}"
                out.append(blk); break
    return out


def group_of(blk, glob):
    if blk.startswith("vit_layer_"): return "vit_global" if int(blk[-2:]) in glob else "vit_window"
    if blk.startswith("mask:"): return "mask_head"
    return blk


def main():
    a = argparse.ArgumentParser()
    a.add_argument("engine")
    a.add_argument("--batch", type=int, nargs="+", default=[1])
    a.add_argument("--tag", required=True)
    a.add_argument("--global-layers", default="7,15,23,31")
    a = a.parse_args()
    glob = {int(x) for x in a.global_layers.split(",")}
    os.makedirs(RAW, exist_ok=True)
    import tensorrt as trt
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(a.engine, "rb").read())
    S = eng.get_tensor_shape("pixel_values")[-1]
    del eng
    for B in a.batch:
        prof, info = os.path.join(RAW, f"{a.tag}_b{B}_profile.json"), os.path.join(RAW, f"{a.tag}_b{B}_layers.json")
        cmd = ["trtexec", f"--loadEngine={a.engine}", f"--shapes=pixel_values:{B}x3x{S}x{S}", "--dumpProfile", "--separateProfileRun",
               f"--exportProfile={prof}", f"--exportLayerInfo={info}", "--noDataTransfers", "--warmUp=1000", "--duration=10"]
        log = subprocess.run(cmd, capture_output=True, text=True).stdout
        open(os.path.join(RAW, f"{a.tag}_b{B}.log"), "w").write(log)
        med = float(re.search(r"GPU Compute Time: .*?median = ([\d.]+) ms", log).group(1))
        mem = re.search(r"device memory size: ([\d.]+) MiB", log)
        p = json.load(open(prof))
        layers = [x for x in p if "name" in x]
        by = defaultdict(float); fused = defaultdict(float); una = defaultdict(float)
        per_layer = []
        own = [sorted(set(blocks_of(x["name"], glob))) for x in layers]
        graph = [(re.search(r"_myl(\d+)_\d+$", x["name"]) or [None, None])[1] for x in layers]
        inferred = list(own)
        by_order = 0.0
        for order in (range(len(layers)), range(len(layers) - 1, -1, -1)):
            last = {}
            for i in order:
                if own[i]: last[graph[i]] = own[i]
                elif not inferred[i] and graph[i] is not None and graph[i] in last:
                    inferred[i] = last[graph[i]]
        for x, bl, u in zip(layers, own, inferred):
            t = x.get("medianMs", x["averageMs"])
            if u and not bl: by_order += t
            per_layer.append(dict(name=x["name"][:300], ms=t, blocks=u, by_order=not bl))
            if not u: una[x["name"][:120]] += t
            elif len(u) == 1: by[u[0]] += t
            else: fused[f"fused: {u[0]}..{u[-1]}"] += t
        tot = sum(x.get("medianMs", x["averageMs"]) for x in layers)
        res = dict(engine=a.engine, imgsz=S, batch=B, gpu_compute_median_ms=med, context_mem_mb=float(mem.group(1)) if mem else None,
                   profiled_sum_ms=tot, by_order_ms=by_order, blocks=dict(by), groups={}, fused=dict(fused), unattributed=dict(una), layers=per_layer)
        g = defaultdict(float)
        for k, v in by.items(): g[group_of(k, glob)] += v
        res["groups"] = dict(g)
        json.dump(res, open(os.path.join(HERE, f"trt_{a.tag}_b{B}.json"), "w"), indent=1)
        print(f"[{a.tag} b{B}] GPU compute median {med:.2f} ms, profiled sum {tot:.2f} ms, context memory {res['context_mem_mb']} MiB")
        for k, v in sorted(g.items(), key=lambda kv: -kv[1]): print(f"  {k:30s} {v:8.2f} ms {100 * v / tot:5.1f}%")
        for k, v in sorted(fused.items(), key=lambda kv: -kv[1]): print(f"  {k:30s} {v:8.2f} ms {100 * v / tot:5.1f}%")
        print(f"  attributed by order {by_order:.2f} ms; unattributed {sum(una.values()):.2f} ms in {len(una)} layers")


main()
