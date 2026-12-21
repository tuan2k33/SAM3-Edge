"""Class-agnostic boxes from Hugging Face detectors on the first N COCO val2017 images, eager PyTorch FP16.

Writes COCO-style json (category_id 1, score = objectness) for research/objectness/score.py and prints the
forward time per image at batch 1 (model only, GPU synchronised, after warm-up).

    owlv2      : google/owlv2-base-patch16-ensemble, image-only path: objectness head + box head (no text);
                 --resize pad (the model's own: pad bottom/right to square) or stretch (the ovd/1 input)
    owlv2-text : same model, text query --prompt, score = max class logit sigmoid
    gdino      : IDEA-Research/grounding-dino-tiny (or an mm_grounding_dino --ckpt), text --prompt (default "object."), score = max token sigmoid
    omdet      : omlab/omdet-turbo-swin-tiny-hf, classes from --prompt split on ".", processor pre/post-process (640)
    dfine      : ustc-community/dfine-*-coco (--ckpt), max class sigmoid (supervised on all 80 COCO classes)

    flock ~/.dev/gpu.lock .venv/bin/python research/objectness/run_hf.py owlv2 --imgsz 960 --out output/objectness/owlv2_960.json
"""
import argparse, json, os, time, zipfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms, box_convert

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = "cuda"


def to_tensor(img):
    return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(DEV).permute(2, 0, 1).float()[None] / 255.0


class Owl:
    def __init__(self, a):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.ckpt = a.ckpt or "google/owlv2-base-patch16-ensemble"
        self.m = Owlv2ForObjectDetection.from_pretrained(self.ckpt).to(DEV).half().eval()
        p = Owlv2Processor.from_pretrained(self.ckpt)
        ip = p.image_processor
        self.mean = torch.tensor(ip.image_mean, device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=DEV).view(1, 3, 1, 1)
        self.S = a.imgsz
        self.stretch = a.resize == "stretch"
        self.text = a.mode == "owlv2-text"
        if self.text:
            t = p.tokenizer([a.prompt], padding="max_length", return_tensors="pt")
            self.ids = t["input_ids"].to(DEV); self.am = t["attention_mask"].to(DEV)

    def prep(self, img):
        x = to_tensor(img)
        h, w = x.shape[-2:]; s = max(h, w)
        if not self.stretch: x = F.pad(x, (0, s - w, 0, s - h), value=0.5)
        x = F.interpolate(x, size=(self.S, self.S), mode="bilinear", antialias=True, align_corners=False)
        return ((x - self.mean) / self.std).half(), torch.tensor([w, h, w, h], device=DEV) if self.stretch else s

    def forward(self, x):
        interp = self.S != self.m.config.vision_config.image_size
        if self.text:
            o = self.m(input_ids=self.ids, attention_mask=self.am, pixel_values=x, interpolate_pos_encoding=interp)
            return o.pred_boxes[0], o.logits[0].max(-1).values.sigmoid()
        fm, _ = self.m.image_embedder(pixel_values=x, interpolate_pos_encoding=interp)
        b, hh, ww, d = fm.shape
        feats = fm.reshape(b, hh * ww, d)
        return self.m.box_predictor(feats, fm, interp)[0], self.m.objectness_predictor(feats)[0].sigmoid()

    def boxes(self, out, meta, hw):
        b, s = out
        return box_convert(b.float() * meta, "cxcywh", "xyxy"), s.float()


class GDino:
    def __init__(self, a):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        ck = a.ckpt or "IDEA-Research/grounding-dino-tiny"
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(ck).to(DEV).half().eval()
        self.p = AutoProcessor.from_pretrained(ck)
        self.prompt = a.prompt
        self.S = a.imgsz
        t = self.p.tokenizer([a.prompt], return_tensors="pt")
        ids = t["input_ids"][0].tolist()
        sp = {self.p.tokenizer.cls_token_id, self.p.tokenizer.sep_token_id, self.p.tokenizer.convert_tokens_to_ids(".")}
        self.tok = torch.tensor([i not in sp for i in ids], device=DEV)
        self.text = {k: v.to(DEV) for k, v in t.items()}
        mean, std = self.p.image_processor.image_mean, self.p.image_processor.image_std
        self.mean = torch.tensor(mean, device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=DEV).view(1, 3, 1, 1)

    def prep(self, img):
        x = to_tensor(img)
        h, w = x.shape[-2:]
        r = min(self.S / min(h, w), 1333 / max(h, w))
        x = F.interpolate(x, size=(round(h * r), round(w * r)), mode="bilinear", antialias=True, align_corners=False)
        return ((x - self.mean) / self.std).half(), None

    def forward(self, x):
        o = self.m(pixel_values=x, pixel_mask=torch.ones(x.shape[0], *x.shape[2:], dtype=torch.long, device=DEV), **self.text)
        lg = o.logits[0][:, : self.tok.numel()].float().sigmoid()
        return o.pred_boxes[0], lg[:, self.tok].max(-1).values

    def boxes(self, out, meta, hw):
        b, s = out
        h, w = hw
        return box_convert(b.float(), "cxcywh", "xyxy") * torch.tensor([w, h, w, h], device=DEV), s


class OmDet:
    def __init__(self, a):
        from transformers import AutoProcessor, OmDetTurboForObjectDetection
        ck = a.ckpt or "omlab/omdet-turbo-swin-tiny-hf"
        self.m = OmDetTurboForObjectDetection.from_pretrained(ck).to(DEV).half().eval()
        self.p = AutoProcessor.from_pretrained(ck)
        self.cls = [c.strip() for c in a.prompt.strip(".").split(".") if c.strip()]
        self.nms = a.nms

    def prep(self, img):
        from PIL import Image
        x = self.p(images=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), text=self.cls, return_tensors="pt").to(DEV)
        x["pixel_values"] = x["pixel_values"].half()
        return x, None

    def forward(self, x):
        return self.m(**x)

    def boxes(self, out, meta, hw):
        r = self.p.post_process_grounded_object_detection(out, text_labels=[self.cls], threshold=0.0, nms_threshold=self.nms, target_sizes=[hw], max_num_det=None)[0]
        return r["boxes"].float(), r["scores"].float()


class DFine:
    def __init__(self, a):
        from transformers import DFineForObjectDetection
        ck = a.ckpt or "ustc-community/dfine-small-coco"
        self.m = DFineForObjectDetection.from_pretrained(ck).to(DEV).half().eval()
        self.S = a.imgsz

    def prep(self, img):
        x = to_tensor(img)
        return F.interpolate(x, size=(self.S, self.S), mode="bilinear", align_corners=False).half(), None

    def forward(self, x):
        o = self.m(pixel_values=x)
        return o.pred_boxes[0], o.logits[0].float().sigmoid().max(-1).values

    def boxes(self, out, meta, hw):
        b, s = out
        h, w = hw
        return box_convert(b.float(), "cxcywh", "xyxy") * torch.tensor([w, h, w, h], device=DEV), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["owlv2", "owlv2-text", "gdino", "omdet", "dfine"])
    ap.add_argument("--ckpt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--prompt", default="object.")
    ap.add_argument("--resize", choices=["pad", "stretch"], default="pad")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--pre-top", type=int, default=0, help="keep only the K best boxes before NMS, as the engine's top-k does")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
    a = ap.parse_args()
    ann = json.load(open(f"{a.coco}/instances_val2017.json"))
    imgs = sorted(ann["images"], key=lambda i: i["id"])[: a.n]
    z = zipfile.ZipFile(f"{a.coco}/val2017.zip")
    read = lambda n: cv2.imdecode(np.frombuffer(z.read("val2017/" + n), np.uint8), cv2.IMREAD_COLOR)
    model = {"owlv2": Owl, "owlv2-text": Owl, "gdino": GDino, "omdet": OmDet, "dfine": DFine}[a.mode](a)
    preds, times = [], []
    with torch.inference_mode():
        warm = read(imgs[0]["file_name"])
        for _ in range(5): model.forward(model.prep(warm)[0])
        for im in imgs:
            img = read(im["file_name"])
            x, meta = model.prep(img)
            torch.cuda.synchronize(); t = time.perf_counter()
            out = model.forward(x)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t)
            b, s = model.boxes(out, meta, img.shape[:2])
            if a.pre_top: k = s.topk(min(a.pre_top, s.numel())).indices; b, s = b[k], s[k]
            if a.nms < 1: k = nms(b, s, a.nms)[: a.top]
            else: k = s.argsort(descending=True)[: a.top]
            b, s = b[k].cpu().numpy(), s[k].cpu().numpy()
            for bb, ss in zip(b, s):
                preds.append({"image_id": im["id"], "category_id": 1, "bbox": [float(bb[0]), float(bb[1]), float(bb[2] - bb[0]), float(bb[3] - bb[1])], "score": float(ss)})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(preds, open(a.out, "w"))
    t = np.array(times[5:]) * 1000
    mem = torch.cuda.max_memory_allocated() / 2**20
    print(f"{a.mode} {a.ckpt or ''} imgsz {a.imgsz} prompt {a.prompt!r}: {len(imgs)} images, forward median {np.median(t):.1f} ms, mean {t.mean():.1f} ms, peak {mem:.0f} MiB -> {a.out}")


if __name__ == "__main__":
    main()
