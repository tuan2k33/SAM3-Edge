"""OWLv2 objectness as an ovd/1 baked engine with one class "object": the image-only path of OWLv2 (ViT, box head, objectness head),
no text. pixel_values fp32 [B,3,S,S] RGB stretched to S x S, values pixel / 255 (manifest mean 0, scale 1/255; the CLIP
normalisation is inside the graph) -> detections [B,K,6] = x1 y1 x2 y2 score 0, pixels of the input, the K best patches by
objectness (one box per 16 px patch before top-k). No masks.

    build: HF_HUB_OFFLINE=1 .venv/bin/python research/objectness/export_owlv2.py build --imgsz 640 [--topk 300] [--max-batch 4] [--skip-trt | --trt-only]
             -> output/objectness/owlv2_{imgsz}_baked_object/{owlv2.onnx, owlv2.engine, manifest.json}
    eval:  flock ~/.dev/gpu.lock .venv/bin/python research/objectness/export_owlv2.py eval output/objectness/owlv2_640_baked_object --out X.json
             (first --n COCO val2017 images, class-agnostic NMS --nms like run_hf.py, json for score.py, engine time per image)
"""
import argparse, json, os, sys, time, zipfile
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
CKPT = "google/owlv2-base-patch16-ensemble"


class OwlObjectness(nn.Module):
    def __init__(self, m, S, topk, mean, std):
        super().__init__()
        self.m, self.S, self.topk = m, S, topk
        self.interp = S != m.config.vision_config.image_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, pixel_values):
        x = (pixel_values - self.mean) / self.std
        fm, _ = self.m.image_embedder(pixel_values=x, interpolate_pos_encoding=self.interp)
        b, hh, ww, d = fm.shape
        feats = fm.reshape(b, hh * ww, d)
        box = self.m.box_predictor(feats, fm, self.interp)
        score = self.m.objectness_predictor(feats).sigmoid()
        xyxy = torch.cat([box[..., :2] - box[..., 2:] / 2, box[..., :2] + box[..., 2:] / 2], -1).clamp(0, 1) * self.S
        s, i = score.topk(min(self.topk, hh * ww), dim=1)
        xyxy = torch.gather(xyxy, 1, i.unsqueeze(-1).expand(-1, -1, 4))
        return torch.cat([xyxy, s.unsqueeze(-1), torch.zeros_like(s).unsqueeze(-1)], -1)


def build(a):
    import export as E
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    out = a.output_dir or os.path.join(ROOT, "output", "objectness", f"owlv2_{a.imgsz}_baked_object")
    os.makedirs(out, exist_ok=True)
    m = Owlv2ForObjectDetection.from_pretrained(CKPT).eval()
    ip = Owlv2Processor.from_pretrained(CKPT).image_processor
    w = OwlObjectness(m, a.imgsz, a.topk, ip.image_mean, ip.image_std).eval()
    f32, f16, eng = (os.path.join(out, n) for n in ("owlv2_fp32.onnx", "owlv2.onnx", "owlv2.engine"))
    if not (a.trt_only and os.path.exists(f16)):
        E.export_onnx(w, (torch.rand(1, 3, a.imgsz, a.imgsz),), f32, ["pixel_values"], ["detections"],
                      {"pixel_values": {0: "batch"}, "detections": {0: "batch"}}, 17)
        del m, w; E.free_memory()
        E.onnx_to_fp16(f32, f16)
        os.remove(f32)
    if a.skip_trt: return
    s = f"3x{a.imgsz}x{a.imgsz}"
    E.run_trtexec(f16, eng, {"pixel_values": (f"1x{s}", f"1x{s}", f"{a.max_batch}x{s}")},
                  ["--memPoolSize=workspace:1536", f"--timingCacheFile={os.path.join(out, 'timing.cache')}"])
    man = {"contract": "ovd/1", "model": "owlv2-objectness", "engine": "owlv2.engine",
           "input": {"name": "pixel_values", "size": a.imgsz, "color": "RGB", "resize": "stretch", "mean": 0.0, "scale": 1 / 255},
           "outputs": {"detections": "detections"}, "max_batch": a.max_batch,
           "classes": {"mode": "baked", "labels": ["object"]},
           "source": {"exporter": "SAM3-Edge research/objectness/export_owlv2.py", "mode": "baked", "checkpoint": CKPT, "head": "objectness", "topk": a.topk}}
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=2)
    print(f"[Done] {out}")


def evaluate(a):
    import cv2, tensorrt as trt
    from torchvision.ops import nms
    man = json.load(open(os.path.join(a.folder, "manifest.json")))
    S, inp = man["input"]["size"], man["input"]
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(os.path.join(a.folder, man["engine"]), "rb").read())
    ctx = eng.create_execution_context()
    ctx.set_input_shape(inp["name"], (1, 3, S, S))
    det = torch.zeros(tuple(ctx.get_tensor_shape(man["outputs"]["detections"])), dtype=torch.float16, device="cuda")
    ctx.set_tensor_address(man["outputs"]["detections"], det.data_ptr())
    coco = os.path.join(ROOT, "test", "data", "coco")
    imgs = sorted(json.load(open(f"{coco}/instances_val2017.json"))["images"], key=lambda i: i["id"])[: a.n]
    z = zipfile.ZipFile(f"{coco}/val2017.zip")
    preds, times = [], []
    st = torch.cuda.current_stream().cuda_stream
    for k, im in enumerate(imgs):
        img = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        x = (cv2.cvtColor(cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) - inp["mean"]) * inp["scale"]
        x = torch.from_numpy(x).permute(2, 0, 1)[None].contiguous().cuda()
        ctx.set_tensor_address(inp["name"], x.data_ptr())
        torch.cuda.synchronize(); t = time.perf_counter()
        ctx.execute_async_v3(st); torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        d = det[0].float()
        b, s = d[:, :4] * torch.tensor([w / S, h / S, w / S, h / S], device="cuda"), d[:, 4]
        keep = nms(b, s, a.nms)[:100] if a.nms < 1 else s.argsort(descending=True)[:100]
        for bb, ss in zip(b[keep].cpu().numpy(), s[keep].cpu().numpy()):
            preds.append({"image_id": im["id"], "category_id": 1, "bbox": [float(bb[0]), float(bb[1]), float(bb[2] - bb[0]), float(bb[3] - bb[1])], "score": float(ss)})
    json.dump(preds, open(a.out, "w"))
    t = np.array(times[10:]) * 1000
    print(f"{a.folder}: {len(imgs)} images, engine median {np.median(t):.1f} ms (batch 1, incl. sync) -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--topk", type=int, default=300)
    b.add_argument("--max-batch", type=int, default=4)
    b.add_argument("--output-dir")
    b.add_argument("--skip-trt", action="store_true")
    b.add_argument("--trt-only", action="store_true")
    e = sp.add_parser("eval")
    e.add_argument("folder")
    e.add_argument("--n", type=int, default=500)
    e.add_argument("--nms", type=float, default=0.5)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else evaluate(a)


if __name__ == "__main__":
    main()
