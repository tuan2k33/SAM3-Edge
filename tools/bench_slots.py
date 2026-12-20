#!/usr/bin/env python3
"""Time one engine on fixed inputs, one engine per process: median of --runs runs of --iters executions, each run started with the GPU under --cool C.

    python tools/bench_slots.py weight/sam3_420_text_compact/vision_decoder.engine --batch 1 4 --used 1 2 5

--used: how many of the k_max class slots have a text_mask (text engines; ignored for baked engines). Prints the wall time per execution (stream
synchronised after the loop), the CUDA-event GPU time and the host time spent inside execute_async_v3 (large when the engine synchronises, as the
data-dependent shapes of compact_slots do), and the VRAM in use."""
import argparse
import statistics
import subprocess
import time

import tensorrt as trt
import torch


def gpu_temp():
    return float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


def vram_mib():
    return float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--used", type=int, nargs="+", default=[1, 2, 5])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--cool", type=float, default=60)
    a = ap.parse_args()
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(a.engine, "rb").read())
    ctx = eng.create_execution_context()
    names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
    text = "text_mask" in names
    torch.manual_seed(0)
    for b in a.batch:
        for used in (a.used if text else [0]):
            bufs = {}
            for n in names:
                if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                    shape = [b if d == -1 else d for d in eng.get_tensor_shape(n)]
                    ctx.set_input_shape(n, shape)
            for n in names:
                shape = tuple(ctx.get_tensor_shape(n))
                if n == "text_mask":
                    t = torch.zeros(shape, dtype=torch.bool, device="cuda")
                    t[:, :used, :6] = True
                elif n == "text_features":
                    t = torch.randn(shape, dtype=torch.float16, device="cuda")
                elif n == "pixel_values":
                    t = torch.randn(shape, dtype=torch.float32, device="cuda")
                else:
                    t = torch.zeros(shape, dtype=torch.float16, device="cuda")
                bufs[n] = t
                ctx.set_tensor_address(n, t.data_ptr())
            stream = torch.cuda.Stream()
            for _ in range(5):
                ctx.execute_async_v3(stream_handle=stream.cuda_stream)
            stream.synchronize()
            wall, gpu, host, temps = [], [], [], []
            for _ in range(a.runs):
                while gpu_temp() > a.cool:
                    time.sleep(5)
                temps.append(gpu_temp())
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                h = 0.0
                t0 = time.perf_counter()
                with torch.cuda.stream(stream):
                    ev0.record(stream)
                    for _ in range(a.iters):
                        t1 = time.perf_counter()
                        ctx.execute_async_v3(stream_handle=stream.cuda_stream)
                        h += time.perf_counter() - t1
                    ev1.record(stream)
                stream.synchronize()
                wall.append((time.perf_counter() - t0) / a.iters * 1000)
                gpu.append(ev0.elapsed_time(ev1) / a.iters)
                host.append(h / a.iters * 1000)
            m = statistics.median
            print(f"{a.engine} batch {b} used {used if text else '-'}: wall {m(wall):.1f} ms (runs {', '.join(f'{x:.1f}' for x in wall)}), gpu {m(gpu):.1f}, "
                  f"host in enqueue {m(host):.1f}, start {max(temps):.0f} C, VRAM in use {vram_mib():.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
