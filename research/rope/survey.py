"""Where the SAM3 ViT puts its RoPE energy and how far it attends, per layer and head, stock 1008 (research/NOTES.md section 7, "Why RoPE steps matter").

Per layer and head, over --n COCO val2017 images (stretched to 1008, stock: set_fix(False)): Q/K magnitude per rotary pair (pair p = dims 2p, 2p+1;
p < 16 the x axis, p >= 16 the y axis, frequency j = p % 16, theta^(-j/16)), the band share of sum_p mean|q_p| * mean|k_p| (high j 0-4: 1..0.1 rad per
position, mid j 5-9: 0.056..0.0056, low j 10-15: 0.0032..0.00018); the attention mass by cell distance (Euclidean, rounded; in a window for the
windowed layers); the attention change (mean total variation of the rows) when the positions are scaled by --gstretch / --wstretch (x3 in the global layers = step
1, x2.4 in the windowed ones), all bands or one band at a time; the change of the attention output (after o_proj) under the all-band
stretch, relative to that output and to the residual stream entering the layer.

    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock -w 7200 ~/.dev/gpu.lock timeout 1800 .venv/bin/python research/rope/survey.py --n 12
Writes output/rope/survey.npz and prints the tables."""
import argparse, os, sys, zipfile
import cv2, numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import export as E, fix
from transformers.models.sam3 import Sam3Model

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--imgsz", type=int, default=1008)
ap.add_argument("--gstretch", type=float, default=3.0)
ap.add_argument("--wstretch", type=float, default=2.4)
ap.add_argument("--out", default=os.path.join(ROOT, "output", "rope", "survey.npz"))
args = ap.parse_args()

BANDS = {"high": range(0, 5), "mid": range(5, 10), "low": range(10, 16)}
VARIANTS = ["all", "high", "mid", "low"]
DMAX = 104

model = Sam3Model.from_pretrained("facebook/sam3", token=os.environ.get("HF_TOKEN")).half().to("cuda").eval()
fix.set_fix(False)
venc = E._VisionEncoderFull(model, "cuda", args.imgsz).cuda().eval().half()
bb = model.vision_encoder.backbone
L, NH = len(venc.layers), bb.config.num_attention_heads
HD = bb.config.hidden_size // NH
inv_freq = venc.layers[0].rotary_emb.inv_freq.float().cuda()
NJ = inv_freq.numel()
glob = set(bb.config.global_attn_indexes)

mq = torch.zeros(L, NH, 2 * NJ, device="cuda"); mk = torch.zeros_like(mq)
mass = torch.zeros(L, NH, DMAX, device="cuda"); npair = torch.zeros(L, DMAX, device="cuda")
tv = torch.zeros(L, NH, len(VARIANTS), device="cuda")
calls = torch.zeros(L, device="cuda")
dout = torch.zeros(L, 3, device="cuda")
RES = {}


def rope(x, pos, jscale):
    ang = pos[:, :, None].float() * (inv_freq * jscale)[None, None]
    ang = ang.flatten(1).repeat_interleave(2, -1)
    x2 = x.view(*x.shape[:-1], -1, 2)
    rot = torch.stack((-x2[..., 1], x2[..., 0]), -1).flatten(-2)
    return x * ang.cos() + rot * ang.sin()


def dist_index(pos):
    d = torch.cdist(pos.float(), pos.float())
    return d.round().clamp(max=DMAX - 1).long()


def hook_for(li, layer):
    def hook(mod, a, kw):
        hs = a[0] if a else kw["hidden_states"]
        nb, h, w, C = hs.shape
        x = hs.reshape(nb, h * w, C)
        q = mod.q_proj(x).float().view(nb, h * w, NH, HD).transpose(1, 2)
        k = mod.k_proj(x).float().view(nb, h * w, NH, HD).transpose(1, 2)
        v = mod.v_proj(x).float().view(nb, h * w, NH, HD).transpose(1, 2)
        ob, oa = torch.zeros_like(v), torch.zeros_like(v)
        qn = q.view(nb, NH, h * w, -1, 2).norm(dim=-1)
        kn = k.view(nb, NH, h * w, -1, 2).norm(dim=-1)
        mq[li] += qn.mean((0, 2)); mk[li] += kn.mean((0, 2))
        cell = fix._grid_positions(h, 1).cuda().float()
        pos = layer.position_ids.float().cuda()
        di = dist_index(cell)
        npair[li] += torch.bincount(di.flatten(), minlength=DMAX).float() / (h * w)
        stretch = args.wstretch if layer.window_size else args.gstretch
        for hd in range(NH):
            for b in range(nb):
                qh, kh = q[b, hd][None], k[b, hd][None]
                base = torch.softmax(rope(qh, pos, torch.ones(NJ, device="cuda")) @ rope(kh, pos, torch.ones(NJ, device="cuda")).transpose(-1, -2) * mod.scaling, -1)[0]
                mass[li, hd] += torch.bincount(di.flatten(), weights=base.flatten(), minlength=DMAX) / (h * w * nb)
                for vi, vn in enumerate(VARIANTS):
                    js = torch.ones(NJ, device="cuda")
                    sel = range(NJ) if vn == "all" else BANDS[vn]
                    js[list(sel)] = stretch
                    alt = torch.softmax(rope(qh, pos, js) @ rope(kh, pos, js).transpose(-1, -2) * mod.scaling, -1)[0]
                    tv[li, hd, vi] += 0.5 * (alt - base).abs().sum(-1).mean() / nb
                    if vn == "all":
                        ob[b, hd], oa[b, hd] = base @ v[b, hd], alt @ v[b, hd]
        W, Bo = mod.o_proj.weight.float(), mod.o_proj.bias.float()
        pb = ob.transpose(1, 2).reshape(nb, h * w, C) @ W.T + Bo
        pa = oa.transpose(1, 2).reshape(nb, h * w, C) @ W.T + Bo
        dn = (pa - pb).norm()
        dout[li] += torch.stack([dn / pb.norm(), dn / RES[li], pb.norm() / RES[li]])
        calls[li] += 1
    return hook


def res_hook(li):
    def hook(mod, a, kw):
        RES[li] = (a[0] if a else kw["hidden_states"]).float().norm()
    return hook


hooks = [l.attention.register_forward_pre_hook(hook_for(i, l), with_kwargs=True) for i, l in enumerate(venc.layers)]
hooks += [l.register_forward_pre_hook(res_hook(i), with_kwargs=True) for i, l in enumerate(venc.layers)]
z = zipfile.ZipFile(os.path.join(ROOT, "test", "data", "coco", "val2017.zip"))
names = sorted(n for n in z.namelist() if n.endswith(".jpg"))[:args.n]
with torch.no_grad():
    for i, n in enumerate(names):
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        x = (cv2.cvtColor(cv2.resize(img, (args.imgsz, args.imgsz)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        venc(torch.from_numpy(x).permute(2, 0, 1)[None].cuda().half())
        print("image", i, flush=True)
for h in hooks:
    h.remove()

c = calls[:, None, None]
mq, mk, mass, tv = (mq / c).cpu().numpy(), (mk / c).cpu().numpy(), (mass / c).cpu().numpy(), (tv / c).cpu().numpy()
npair = (npair / calls[:, None]).cpu().numpy()
dout = (dout / calls[:, None]).cpu().numpy()
np.savez(args.out, mq=mq, mk=mk, mass=mass, npair=npair, tv=tv, dout=dout, glob=np.array(sorted(glob)), inv_freq=inv_freq.cpu().numpy())

e = mq * mk
ej = e[..., :NJ] + e[..., NJ:]
frac = ej / ej.sum(-1, keepdims=True)
band = np.stack([frac[..., list(r)].sum(-1) for r in BANDS.values()], -1)
gl = np.array([i in glob for i in range(L)])
print("\nband share of sum mean|q|*mean|k| (mean over heads; heads with low > 0.5)")
print(f"{'layer':>6s} {'kind':4s} {'high':>6s} {'mid':>6s} {'low':>6s} {'n_low':>5s} | mean_d  d<=1   d<=3   d>12 | TV all  high   mid    low")
md = (mass * np.arange(DMAX)).sum(-1)
cum = np.cumsum(mass, -1)
for i in range(L):
    b = band[i].mean(0)
    print(f"{i:6d} {'glob' if gl[i] else 'win':4s} {b[0]:6.3f} {b[1]:6.3f} {b[2]:6.3f} {(band[i][:, 2] > 0.5).sum():5d} | {md[i].mean():6.2f} {cum[i, :, 1].mean():.3f} {cum[i, :, 3].mean():.3f} "
          f"{1 - cum[i, :, 12].mean():.3f} | " + " ".join(f"{t:.3f}" for t in tv[i].mean(0)))
for name, m in (("windowed", ~gl), ("global", gl)):
    b = band[m].reshape(-1, 3)
    print(f"{name:9s} band high {b[:, 0].mean():.3f} mid {b[:, 1].mean():.3f} low {b[:, 2].mean():.3f} (head p10/p90 low {np.percentile(b[:, 2], 10):.3f}/{np.percentile(b[:, 2], 90):.3f}) "
          f"| mean_d {md[m].mean():.2f} d<=1 {cum[m][..., 1].mean():.3f} d<=3 {cum[m][..., 3].mean():.3f} d>12 {1 - cum[m][..., 12].mean():.3f} "
          f"| TV " + " ".join(f"{v} {t:.3f}" for v, t in zip(VARIANTS, tv[m].reshape(-1, len(VARIANTS)).mean(0))))
    print(f"{'':9s} per-j share: " + " ".join(f"{x:.3f}" for x in frac[m].reshape(-1, NJ).mean(0)))
uni = npair / npair.sum(-1, keepdims=True)
print("uniform-attention reference: window d<=3 %.3f, d>12 %.3f; global d<=3 %.4f, d>12 %.3f" % (
    np.cumsum(uni[~gl].mean(0))[3], 1 - np.cumsum(uni[~gl].mean(0))[12], np.cumsum(uni[gl].mean(0))[3], 1 - np.cumsum(uni[gl].mean(0))[12]))
print("\nattention output change under the 'all' stretch: |d o_proj| / |o_proj|, |d o_proj| / |residual|, |o_proj| / |residual|")
for i in range(L):
    print(f"{i:6d} {'glob' if gl[i] else 'win':4s} " + " ".join(f"{x:.3f}" for x in dout[i]))
for name, m in (("windowed", ~gl), ("global", gl)):
    print(f"{name:9s} " + " ".join(f"{x:.3f}" for x in dout[m].mean(0)))
