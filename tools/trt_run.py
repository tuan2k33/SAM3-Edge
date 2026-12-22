"""Run an ovd/2 text folder (manifest.json: the shared text encoder and tokenizer encode `classes`, the plugin is fed them, then the K-slot engine runs; the
detection class column is the index in `classes`) or a baked engine, on images (RGB, resized straight to W x H, (x - 127.5) / 127.5, fp32 [1,3,H,W]) and compare boxes:
run() -> {name: detections fp16 [N,6]}, iou(), wh(): a size S or WxH as (W, H)."""
import json, os
import cv2, numpy as np, tensorrt as trt, torch


def wh(size):
    w, _, h = str(size).lower().partition("x")
    return int(w), int(h or w)


def run(engine, size, loaders, classes=("person",)):
    if os.path.isdir(engine):
        return run_folder(engine, size, loaders, classes)
    W, H = wh(size)
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(engine, "rb").read())
    ctx = eng.create_execution_context()
    ctx.set_input_shape("pixel_values", (1, 3, H, W))
    outs = [n for n in (eng.get_tensor_name(i) for i in range(eng.num_io_tensors)) if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    in_dt = torch.float16 if eng.get_tensor_dtype("pixel_values") == trt.float16 else torch.float32
    res = {}
    for name, load in loaders.items():
        x = (cv2.cvtColor(cv2.resize(load(), (W, H)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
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


_TORCH = {trt.float16: torch.float16, trt.float32: torch.float32, trt.bool: torch.bool, trt.int64: torch.int64, trt.int32: torch.int32}


class Engine:
    def __init__(self, path):
        self.eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.outs = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]

    def __call__(self, **inputs):
        keep = []
        for n, t in inputs.items():
            t = t.to(_TORCH[self.eng.get_tensor_dtype(n)]).contiguous().cuda(); keep.append(t)
            self.ctx.set_input_shape(n, tuple(t.shape)); self.ctx.set_tensor_address(n, t.data_ptr())
        bufs = {n: torch.zeros(tuple(self.ctx.get_tensor_shape(n)), dtype=_TORCH[self.eng.get_tensor_dtype(n)], device="cuda") for n in self.outs}
        for n, t in bufs.items():
            self.ctx.set_tensor_address(n, t.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
        return bufs


def run_folder(folder, size, loaders, classes):
    W, H = wh(size)
    import ctypes
    from transformers import AutoTokenizer
    m = json.load(open(os.path.join(folder, "manifest.json")))
    assert m["contract"] == "ovd/2" and m["classes"]["mode"] == "text", "only ovd/2 text folders"
    c = m["classes"]; te = c["text_encoder"]
    P, K = len(classes), c["slots"]
    assert 1 <= P <= K, f"{P} classes, the engine has {K} slots"
    lib = ctypes.CDLL(os.path.join(folder, c["plugin"]), mode=ctypes.RTLD_GLOBAL)
    lib.ovd_set_text.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.ovd_text_version.restype = ctypes.c_ulonglong
    tok = AutoTokenizer.from_pretrained(te["tokenizer"])
    t = tok(list(classes), padding="max_length", max_length=c["max_len"], truncation=True, return_tensors="pt")
    enc = Engine(os.path.normpath(os.path.join(folder, te["engine"])))(**{te["inputs"]["ids"]: t["input_ids"], te["inputs"]["mask"]: t["attention_mask"]})
    feats, mask = enc[te["outputs"]["features"]].contiguous(), enc[te["outputs"]["mask"]].contiguous()
    torch.cuda.synchronize()
    assert lib.ovd_set_text(feats.data_ptr(), mask.data_ptr(), P) == 0
    g = c["generation"]
    gen = lib.ovd_text_version() % g["mod"]
    eng = Engine(os.path.join(folder, m["engine"]))
    res = {}
    for name, load in loaders.items():
        x = (cv2.cvtColor(cv2.resize(load(), (W, H)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        o = eng(**{m["input"]["name"]: torch.from_numpy(x).permute(2, 0, 1)[None].contiguous()})
        d = o[m["outputs"]["detections"]][0].float().cpu().numpy()[:P * 200].copy()
        d[:, 5] -= gen * g["stride"]
        res[name] = d
    return res
