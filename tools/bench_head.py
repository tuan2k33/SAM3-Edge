#!/usr/bin/env python3
"""Memory and time of a split text folder's head.engine (contract ovd/2): context device memory and GPU time per call for R rows, one process.

    .venv/bin/python tools/bench_head.py weight/sam3_420_text [--rows 1 2 4 8] [--iters 30]

`device_memory_size_v2` is what the engine asks for at its largest profile shape; `ctx` is the VRAM the process took when the execution context was created
(automatic allocation); `for rows` is `update_device_memory_size_for_shapes` at that row count, the least a user-managed context needs there."""
import argparse, json, os, statistics

import tensorrt as trt
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    m = json.load(open(os.path.join(a.folder, "manifest.json")))
    path = os.path.join(a.folder, m["head"]["engine"])
    torch.zeros(1, device="cuda")
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, "rb").read())
    free0 = torch.cuda.mem_get_info()[0]
    ctx = eng.create_execution_context()
    ctx_mib = (free0 - torch.cuda.mem_get_info()[0]) / 2**20
    sizing = eng.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
    print(f"{os.path.basename(a.folder)}: max_rows {m['head']['max_rows']}  engine {os.path.getsize(path) / 2**20:.0f} MiB  device_memory_size_v2 {eng.device_memory_size_v2 / 2**20:.0f} MiB  context {ctx_mib:.0f} MiB")
    names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
    ins = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outs = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    R = m["head"]["max_rows"]
    dt = {trt.float16: torch.float16, trt.bool: torch.bool, trt.float32: torch.float32}
    buf = {n: torch.zeros((R,) + tuple(eng.get_tensor_shape(n))[1:], dtype=dt[eng.get_tensor_dtype(n)], device="cuda") for n in ins + outs}
    for n in ins:
        if buf[n].dtype == torch.float16:
            buf[n].normal_()
        else:
            buf[n].fill_(True)
    stream = torch.cuda.Stream()
    for rows in a.rows:
        for n in ins:
            ctx.set_input_shape(n, (rows,) + tuple(buf[n].shape[1:]))
        for n in ins + outs:
            ctx.set_tensor_address(n, buf[n].data_ptr())
        try:
            for n in ins:
                sizing.set_input_shape(n, (rows,) + tuple(buf[n].shape[1:]))
            need = sizing.update_device_memory_size_for_shapes() / 2**20
        except Exception:
            need = float("nan")
        ms = []
        for i in range(a.iters + 5):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(stream)
            assert ctx.execute_async_v3(stream.cuda_stream)
            e1.record(stream)
            stream.synchronize()
            if i >= 5:
                ms.append(e0.elapsed_time(e1))
        print(f"  R={rows}: {statistics.median(ms):.2f} ms (min {min(ms):.2f})  for rows {need:.0f} MiB")


if __name__ == "__main__":
    main()
