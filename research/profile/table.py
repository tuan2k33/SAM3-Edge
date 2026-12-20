"""Block table from eager_<imgsz>.json and trt_<tag>_b<batch>.json: ms, % of the sum of blocks, peak GPU memory (eager), GFLOP. TensorRT block
times are scaled to the unprofiled GPU compute median (per-layer profiling adds ~30% of overhead spread over ~1000 kernels).

    python research/profile/table.py > research/profile/results.txt"""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["vit_embed", "vit_window", "vit_global", "fpn_neck", "detr_encoder", "detr_decoder", "mask:prompt_cross_attn", "mask:pixel_decoder",
         "mask:instance_projection", "mask:mask_embedder+einsum", "mask:resize_36"]
NAMES = {"vit_embed": "patch_embed+pos"}


def eager_rows(r):
    agg = {}
    for b in r["blocks"]:
        k = b["block"] if b["group"] == "mask_head" else b["group"]
        a = agg.setdefault(k, dict(ms=0, peak=0, gf=0, n=0))
        a["ms"] += b["ms"]; a["peak"] = max(a["peak"], b["peak_mb"]); a["gf"] += b["gflops"]; a["n"] += 1
    return agg


def main():
    L = []
    for path in sorted(glob.glob(os.path.join(HERE, "eager_*.json"))):
        for r in json.load(open(path)):
            agg = eager_rows(r); tot = sum(a["ms"] for a in agg.values()); gf = sum(a["gflops"] for a in r["blocks"])
            e = r["end_to_end"]
            L += [f"## Eager FP16 {r['imgsz']} b{r['batch']} {r['classes']} class(es)", "",
                  f"End-to-end {e['ms']:.1f} ms (sum of blocks {tot:.1f} ms), peak {e['peak_mb']:.0f} MB on top of {r['weights_mb']:.0f} MB of weights, "
                  f"{gf:.0f} GFLOP; text encoder {r['text_encoder']['ms']:.1f} ms, {r['text_encoder']['peak_mb']:.0f} MB, {r['text_encoder']['weights_mb']:.0f} MB of weights, "
                  f"{r['text_encoder']['gflops']:.1f} GFLOP. GPU {r.get('gpu_temp_end', '?')} C at the end.", "",
                  "| block | ms | % | peak MB | GFLOP | per layer ms |", "|---|---|---|---|---|---|"]
            for k in ORDER:
                if k not in agg: continue
                a = agg[k]
                L.append(f"| {NAMES.get(k, k)} | {a['ms']:.2f} | {100 * a['ms'] / tot:.1f} | {a['peak']:.0f} | {a['gf']:.1f} | "
                         + (f"{a['ms'] / a['n']:.2f} x {a['n']}" if a["n"] > 1 else "") + " |")
            L.append("")
    for path in sorted(glob.glob(os.path.join(HERE, "trt_*.json"))):
        r = json.load(open(path))
        f = r["gpu_compute_median_ms"] / r["profiled_sum_ms"]
        L += [f"## TensorRT {os.path.basename(path)[4:-5]} ({r['imgsz']}, batch {r['batch']})", "",
              f"GPU compute median {r['gpu_compute_median_ms']:.1f} ms, execution context memory {r['context_mem_mb']:.0f} MiB; "
              f"profiled sum {r['profiled_sum_ms']:.1f} ms, of it {r['by_order_ms']:.1f} ms attributed by order, "
              f"{sum(r['fused'].values()):.2f} ms fused across blocks, {sum(r['unattributed'].values()):.2f} ms unattributed.", "",
              "| block | ms (scaled) | % |", "|---|---|---|"]
        g = dict(r["groups"])
        for k, v in r["blocks"].items():
            if k.startswith("mask:"): g[k] = v
        g.pop("mask_head", None)
        for k in ORDER:
            if k in g: L.append(f"| {NAMES.get(k, k)} | {g[k] * f:.2f} | {100 * g[k] / r['profiled_sum_ms']:.1f} |")
        for k, v in list(r["fused"].items()) + [("unattributed", sum(r["unattributed"].values()))]:
            L.append(f"| {k} | {v * f:.2f} | {100 * v / r['profiled_sum_ms']:.1f} |")
        L.append("")
    print("\n".join(L))


main()
