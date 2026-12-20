"""Eager FP16 cost of every block of the set-classes forward (export.py Sam3Wrapper, fix = true): each block is run on its own, on the inputs it gets
in the full forward, and timed with CUDA events (median of --iters after --warmup); peak = the GPU memory the block allocates on top of what is
already held (its activations and outputs); FLOPs from torch.utils.flop_counter (matmul, conv, SDPA; 2 per multiply-add). The text encoder
(open-text only) is timed at K prompts. One imgsz per process (the ViT windows are set per grid).

    python research/profile/eager.py --imgsz 420 --cases 1x1 1x4 4x1 [--iters 20]
    -> research/profile/eager_<imgsz>.json"""
import argparse, json, os, subprocess, sys

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import export as E, fix
from transformers.models.sam3 import Sam3Model, Sam3Processor

CLASSES = ["person", "car", "dog", "cup"]


def gpu_temp():
    return float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0])


def measure(fn, warmup, iters):
    with torch.no_grad():
        for _ in range(warmup): out = fn()
        torch.cuda.synchronize()
        del out
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        del out
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        for s, e in ev:
            s.record(); fn(); e.record()
        torch.cuda.synchronize()
        ms = sorted(s.elapsed_time(e) for s, e in ev)[iters // 2]
        with FlopCounterMode(display=False) as fc:
            fn()
        return dict(ms=ms, peak_mb=peak / 2**20, gflops=fc.get_total_flops() / 1e9)


def params_mb(*mods):
    return sum(p.numel() * p.element_size() for m in mods for p in m.parameters()) / 2**20


def profile(model, proc, S, B, K, warmup, iters):
    te, am = E.encode_concepts(model, proc, CLASSES[:K])
    w = E.Sam3Wrapper(model, te, am, S).cuda().eval().half()
    w.core.scale = w.core.scale.float()
    c, ve, dec = w.core, w.core.vision_enc, w.core.decoder
    glob = set(model.vision_encoder.backbone.config.global_attn_indexes)
    x = torch.randn(B, 3, S, S, device="cuda", dtype=torch.half).clamp(-1, 1)
    tf = w.text_feat_all.unsqueeze(0).expand(B, -1, -1, -1).flatten(0, 1)
    tm = w.text_mask_all.unsqueeze(0).expand(B, -1, -1).flatten(0, 1)
    rep = lambda t: t.unsqueeze(1).expand(-1, K, *t.shape[1:]).flatten(0, 1)
    rows = []

    def add(block, group, fn, mods=()):
        r = measure(fn, warmup, iters)
        r.update(block=block, group=group, weights_mb=params_mb(*mods))
        rows.append(r)
        print(f"  {block:28s} {r['ms']:8.2f} ms {r['peak_mb']:8.1f} MB {r['gflops']:9.1f} GFLOP", flush=True)

    with torch.no_grad():
        def embed():
            emb = ve.dropout(ve.patch_embed(x) + ve.vit_pos_embed)
            return ve.layer_norm(emb.view(B, ve.Hp, ve.Wp, -1))
        add("patch_embed+pos", "vit_embed", embed, (ve.patch_embed, ve.layer_norm))
        hs = embed()
        for i, layer in enumerate(ve.layers):
            h_in = hs
            add(f"vit_layer_{i:02d}", "vit_global" if i in glob else "vit_window", lambda: layer(h_in), (layer,))
            hs = layer(h_in)
        spatial = hs.view(B, ve.Hp, ve.Wp, -1).permute(0, 3, 1, 2)
        add("fpn_neck", "fpn_neck", lambda: ve.neck(spatial), (ve.neck,))
        fpn, _ = ve.neck(spatial)
        fpn2, fpn_pos, fpn0, fpn1 = fpn[2], ve.fpn_pos_2.expand(B, -1, -1, -1), fpn[0], fpn[1]
        del hs, spatial, fpn

        enc_fn = lambda: dec.detr_encoder(vision_features=[rep(fpn2)], text_features=tf, vision_pos_embeds=[rep(fpn_pos)], text_mask=tm)
        add("detr_encoder", "detr_encoder", enc_fn, (dec.detr_encoder,))
        enc = enc_fn()

        def dec_fn():
            d = dec.detr_decoder(vision_features=enc.last_hidden_state, text_features=enc.text_features, vision_pos_encoding=enc.pos_embeds_flattened,
                                 text_mask=tm, spatial_shapes=enc.spatial_shapes)
            boxes = dec._cxcywh_to_xyxy((dec._inv_sigmoid(d.reference_boxes) + dec.box_head(d.intermediate_hidden_states)).sigmoid())
            logits = dec.dot_product_scoring(decoder_hidden_states=d.intermediate_hidden_states, text_features=enc.text_features, text_mask=tm)
            return boxes, logits, d
        add("detr_decoder+heads", "detr_decoder", dec_fn, (dec.detr_decoder, dec.dot_product_scoring))
        _, _, d = dec_fn()
        dq, eh = d.intermediate_hidden_states[-1], enc.last_hidden_state

        add("mask:prompt_cross_attn", "mask_head", lambda: c._prompt_cross_attn(eh, tf, tm), (c.prompt_cross_attn, c.prompt_cross_attn_norm))
        eh2 = c._prompt_cross_attn(eh, tf, tm)
        enc_vis = lambda: eh2[:, :c.Hp * c.Wp, :].transpose(1, 2).reshape(B * K, -1, c.Hp, c.Wp)
        pix_fn = lambda: c.pixel_decoder([rep(fpn0), rep(fpn1), enc_vis()])
        add("mask:pixel_decoder", "mask_head", pix_fn, (c.pixel_decoder,))
        pix = pix_fn()
        add("mask:instance_projection", "mask_head", lambda: c.instance_proj(pix), (c.instance_proj,))
        protos = c.instance_proj(pix)
        del pix
        emb_fn = lambda: torch.einsum("bqk,bkhw->bqhw", c.mask_embedder(dq), protos).sigmoid()
        add("mask:mask_embedder+einsum", "mask_head", emb_fn, (c.mask_embedder,))
        full = emb_fn()
        add("mask:resize_36", "mask_head", lambda: F.interpolate(full, (E.MASK_SIZE, E.MASK_SIZE), mode="bilinear", align_corners=False))
        del full, protos, eh2, enc, d

        total = measure(lambda: w(x), warmup, iters)
        tw = E.TextEncoderWrapper(model).eval()
        t = proc(text=CLASSES[:K], padding="max_length", max_length=E.CTX_LEN, return_tensors="pt")
        ids, am2 = t["input_ids"].cuda(), t["attention_mask"].cuda()
        text = measure(lambda: tw(ids, am2), warmup, iters)
        text.update(weights_mb=params_mb(tw))
    del w
    torch.cuda.empty_cache()
    return dict(imgsz=S, batch=B, classes=K, blocks=rows, end_to_end=total, text_encoder=text, global_layers=sorted(glob),
                weights_mb=params_mb(model) - text["weights_mb"])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--imgsz", type=int, required=True)
    a.add_argument("--cases", nargs="+", default=["1x1"], help="BxK")
    a.add_argument("--warmup", type=int, default=5)
    a.add_argument("--iters", type=int, default=20)
    a = a.parse_args()
    fix.set_fix(True)
    tok = os.environ.get("HF_TOKEN")
    model = Sam3Model.from_pretrained("facebook/sam3", token=tok).half().to("cuda").eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3", token=tok)
    out = []
    for case in a.cases:
        B, K = map(int, case.split("x"))
        print(f"[{a.imgsz} b{B} k{K}] GPU {gpu_temp()} C", flush=True)
        r = profile(model, proc, a.imgsz, B, K, a.warmup, a.iters)
        r["gpu_temp_end"] = gpu_temp()
        print(f"  end-to-end {r['end_to_end']['ms']:.2f} ms, peak {r['end_to_end']['peak_mb']:.0f} MB; text encoder {r['text_encoder']['ms']:.2f} ms", flush=True)
        out.append(r)
    json.dump(out, open(os.path.join(HERE, f"eager_{a.imgsz}.json"), "w"), indent=1)


main()
