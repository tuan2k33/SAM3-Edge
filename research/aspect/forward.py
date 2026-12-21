import argparse, os, sys
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--size", default="672")
ap.add_argument("--out", required=True)
ap.add_argument("--image", default="test/bus.jpg")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.root))
import cv2
import export as E
from transformers import Sam3Model, Sam3Processor

size = tuple(int(v) for v in a.size.split("x"))
size = size[0] if len(size) == 1 else size
H, W = (size, size) if isinstance(size, int) else (size[1], size[0])
m = Sam3Model.from_pretrained("facebook/sam3").to("cuda").half().eval()
proc = Sam3Processor.from_pretrained("facebook/sam3")
with torch.no_grad():
    t = proc(text="person", return_tensors="pt").to("cuda")
    tf = m.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
    w = E.DynamicVisionDecoderWrapper(m, "cuda", size, K=1).to("cuda").half().eval()
    img = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1)[None].float().cuda()
    x = ((x - 127.5) / 127.5).half()
    det, masks = w(x, tf[None], (t["attention_mask"] > 0)[None])
np.savez(a.out, det=det.float().cpu().numpy(), masks=masks.float().cpu().numpy())
d = det[0].float().cpu().numpy()
print(a.size, "top scores", np.sort(d[:, 4])[-5:].round(3))
