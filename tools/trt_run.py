"""Run a baked engine, or a text vision_decoder engine (its sibling text_encoder.engine encodes `classes` into the first slots, the rest stay empty), on images (RGB, resized straight to S x S, (x - 127.5) / 127.5, fp32 [1,3,S,S]) and compare boxes: run() -> {name: detections fp16 [N,6]}, iou()."""
import cv2, numpy as np, tensorrt as trt, torch


def encode_text(engine, classes, K):
    import os
    from transformers import Sam3Processor
    tok = Sam3Processor.from_pretrained("facebook/sam3").tokenizer
    enc = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(os.path.join(os.path.dirname(engine), "text_encoder.engine"), "rb").read())
    ctx = enc.create_execution_context()
    feats = torch.zeros(K, 32, 256, dtype=torch.float16, device="cuda")
    mask = torch.zeros(K, 32, dtype=torch.bool, device="cuda")
    for k, c in enumerate(classes):
        t = tok(c, padding="max_length", max_length=32, return_tensors="pt")
        ids, am = t["input_ids"].cuda(), t["attention_mask"].cuda()
        f, m = torch.zeros(1, 32, 256, dtype=torch.float16, device="cuda"), torch.zeros(1, 32, dtype=torch.bool, device="cuda")
        ctx.set_input_shape("input_ids", tuple(ids.shape)); ctx.set_input_shape("attention_mask", tuple(am.shape))
        for n, x in (("input_ids", ids), ("attention_mask", am), ("text_features", f), ("text_mask", m)):
            ctx.set_tensor_address(n, x.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
        feats[k], mask[k] = f[0], m[0]
    return feats, mask


def run(engine, S, loaders, classes=("person",)):
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(engine, "rb").read())
    ctx = eng.create_execution_context()
    ctx.set_input_shape("pixel_values", (1, 3, S, S))
    outs = [n for n in (eng.get_tensor_name(i) for i in range(eng.num_io_tensors)) if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    in_dt = torch.float16 if eng.get_tensor_dtype("pixel_values") == trt.float16 else torch.float32
    text = encode_text(engine, classes, eng.get_tensor_shape("text_mask")[1]) if "text_mask" in [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)] else None
    if text:
        ctx.set_input_shape("text_features", (1,) + tuple(text[0].shape)); ctx.set_input_shape("text_mask", (1,) + tuple(text[1].shape))
        ctx.set_tensor_address("text_features", text[0].data_ptr()); ctx.set_tensor_address("text_mask", text[1].data_ptr())
    res = {}
    for name, load in loaders.items():
        x = (cv2.cvtColor(cv2.resize(load(), (S, S)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        inp = torch.from_numpy(x).permute(2, 0, 1)[None].to(in_dt).contiguous().cuda()
        bufs = {n: torch.zeros(tuple(ctx.get_tensor_shape(n)), dtype=torch.float16, device="cuda") for n in outs}
        ctx.set_tensor_address("pixel_values", inp.data_ptr())
        for n, t in bufs.items():
            ctx.set_tensor_address(n, t.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
        res[name] = bufs["detections"][0].float().cpu().numpy()
    return res


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
