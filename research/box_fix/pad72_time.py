"""Eager FP16 cost of the pad72 idea (research/NOTES.md section 5, "Residual after the fix"): the ViT at imgsz, and the head (_Head.rows: DETR encoder,
decoder, box/score and mask heads) at the imgsz grid against the head at the 72 x 72 grid of 1008 that pad72 runs, for 1 and 4 rows. Median of --iters
after warm-up; let the GPU cool first.

    HF_TOKEN=offline HF_HUB_OFFLINE=1 python research/box_fix/pad72_time.py --sizes 336 420 700"""
import argparse, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import export as E
from transformers.models.sam3 import Sam3Model, Sam3Processor

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", nargs="+", type=int, default=[336, 420, 700])
ap.add_argument("--rows", nargs="+", type=int, default=[1, 4])
ap.add_argument("--iters", type=int, default=20)
a = ap.parse_args()

tok = os.environ.get("HF_TOKEN")
model = Sam3Model.from_pretrained("facebook/sam3", token=tok).half().to("cuda").eval()
te, am = E.encode_concepts(model, Sam3Processor.from_pretrained("facebook/sam3", token=tok), ["person"])
te, am = te.cuda(), am.cuda() > 0


def clock(fn):
    with torch.no_grad():
        for _ in range(3):
            fn()
        ts = []
        for _ in range(a.iters):
            torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t))
    return sorted(ts)[len(ts) // 2]


def head_ms(S, R):
    h = E._Head(model, "cuda", S).cuda().eval().half()
    g = S // 14
    f2 = torch.randn(R, 256, g, g, device="cuda", dtype=torch.float16)
    pos = E._sine_pos_enc(1, g, g, torch.device("cuda"), torch.float32, 128).half().expand(R, -1, -1, -1)
    f0 = torch.randn(R, 256, 4 * g, 4 * g, device="cuda", dtype=torch.float16)
    f1 = torch.randn(R, 256, 2 * g, 2 * g, device="cuda", dtype=torch.float16)
    return clock(lambda: h.rows(f2, pos, f0, f1, te.expand(R, -1, -1), am.expand(R, -1)))


ref = {R: head_ms(1008, R) for R in a.rows}
for S in a.sizes:
    v = E._VisionEncoderFull(model, "cuda", S).cuda().eval().half()
    x = torch.randn(1, 3, S, S, device="cuda", dtype=torch.float16)
    vit = clock(lambda: v(x)); del v; torch.cuda.empty_cache()
    print(f"{S}: ViT {vit:.1f} ms | " + " | ".join(f"{R} rows: head at grid {S // 14} {head_ms(S, R):.1f} ms, at 72 (pad72) {ref[R]:.1f} ms" for R in a.rows), flush=True)
