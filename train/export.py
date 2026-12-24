"""Export a run for the browser, pick puzzles, and write shared fixtures. Usage: export.py NAME"""
import json, sys
import numpy as np, torch
from core import *
from model import Net
from train import HERE, load, evaluate

name = sys.argv[1]
ck = torch.load(HERE / "runs" / f"{name}.pt", weights_only=True)
cats, T = ck["cats"], ck["T"]
net = Net(len(cats) + 1, ck["width"]); net.load_state_dict(ck["state"]); net.eval()
WEB, SHARED = HERE.parent / "web/public", HERE.parent / "shared"

# Fold batch norm into the convolutions, then store each weight in one byte.
blob, layers, folded = b"", [], []
mods = list(net.body)
def put(arr):
    global blob
    blob += b"\0" * (-len(blob) % 4); at = len(blob); blob += arr.tobytes(); return at
def add(kind, w, b, stride=1):
    w, b = w.detach().numpy(), b.detach().numpy().astype(np.float32)
    s = np.maximum(np.abs(w.reshape(len(w), -1)).max(1) / 127, 1e-12).astype(np.float32)
    q = np.round(w / s.reshape(-1, *[1] * (w.ndim - 1))).clip(-127, 127).astype(np.int8)
    layers.append(dict(type=kind, out=len(w), stride=stride, scale=put(s), bias=put(b), weight=put(q),
                       **{"in": len(w) if kind == "dw" else w.shape[1]}))
    folded.append((torch.from_numpy(q * s.reshape(-1, *[1] * (w.ndim - 1))).float(), torch.from_numpy(b)))
for c, bn in zip(mods[::3], mods[1::3]):
    g = bn.weight / (bn.running_var + bn.eps).sqrt()
    kind = "dw" if c.groups > 1 else "pw" if c.kernel_size == (1, 1) else "conv"
    add(kind, c.weight * g[:, None, None, None], bn.bias - bn.running_mean * g, c.stride[0])
add("linear", net.head.weight, net.head.bias)

# The one-byte model, rebuilt in PyTorch: this is what ships and what gets measured.
qnet = Net(len(cats) + 1, ck["width"]); qnet.eval()
qm = list(qnet.body)
with torch.no_grad():
    for i, (w, b) in enumerate(folded[:-1]):
        qm[3 * i].weight.copy_(w); bn = qm[3 * i + 1]
        bn.weight.fill_(1); bn.bias.copy_(b); bn.running_mean.zero_(); bn.running_var.fill_(1 - bn.eps)
    qnet.head.weight.copy_(folded[-1][0]); qnet.head.bias.copy_(folded[-1][1])
torch.save({"state": qnet.state_dict(), "width": ck["width"], "T": T, "cats": cats}, HERE / "runs" / f"{name}.q.pt")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
acc = lambda n: (lambda o: (o[0].argmax(1) == o[1]).float().mean().item())(evaluate(n.to(dev), "valid", dev))
a32, a8 = acc(net), acc(qnet)
(WEB / "model.bin").write_bytes(blob)
(WEB / "model.json").write_text(json.dumps(dict(version=f"{name}-r2", temperature=T, categories=cats + ["not a drawing"], layers=layers)))

def probs(images):
    with torch.no_grad():
        return torch.cat([(qnet(torch.from_numpy(images[i:i+2048])[:, None].to(dev)) / T).softmax(1).cpu()
                          for i in range(0, len(images), 2048)]).numpy()

# Real unseen sketches under the full game rules, for every category.
pts, off, lab = load("attack")
N, stats = 100, {}
for i, c in enumerate(cats):
    ss = [[smooth(s) for s in sketch_strokes(pts, off, j, 0.75)] for j in np.where(lab == i)[0][:N]]
    P = probs(np.stack([raster(f, sh) for f in map(fit, ss) for sh in SHIFTS])).reshape(len(ss), 5, -1).mean(1)
    ok = (P.argmax(1) == i) & (P[:, i] >= WIN)
    inks = [ink(s) for s, o in zip(ss, ok) if o]
    stats[c] = dict(rate=float(ok.mean()), median=float(np.median(inks)) if inks else None,
                    p10=float(np.percentile(inks, 10)) if inks else None)
good = [c for c in cats if stats[c]["rate"] >= .6]
(HERE.parent / "reports" / f"targets-{name}.json").write_text(json.dumps(stats, indent=1))

rng = np.random.default_rng(1); fx = []
odd = [[[(0.5, 0.5)]], [[(0.0, 0.0), (1.0, 1.0)]], [[(0.01, 0.99)], [(0.99, 0.01), (0.99, 0.6)]],
       [[(float(.5 + .4 * np.cos(t / 9) * t / 200), float(.5 + .4 * np.sin(t / 9) * t / 200)) for t in range(200)]],
       [[(0.2, 0.2), (0.8, 0.2)], [(0.2, 0.2), (0.8, 0.2)]], [[(0.3, 0.3), (0.3, 0.3), (0.3, 0.3)]]]
for k, st in enumerate(odd + [sketch_strokes(pts, off, j, float(rng.uniform(.15, 1))) for j in rng.integers(0, len(lab), 44)]):
    sm = [smooth(s) for s in st]
    P = probs(np.stack([raster(fit(sm), s) for s in SHIFTS])).mean(0); t = int(P.argmax())
    fx.append(dict(strokes=[[list(p) for p in s] for s in st], counts=[len(s) for s in sm], ink=ink(sm), span=span(sm),
                   pixels=np.round(raster(fit(sm)), 4).ravel().tolist(), top=t, p=float(P[t]), win=bool(P[t] >= WIN)))
(SHARED / "fixtures.json").write_text(json.dumps(fx))
print(json.dumps(dict(float_acc=a32, byte_acc=a8, kb=len(blob) / 1024, targets_ge_60=len(good))))
for c in sorted(good, key=lambda c: -stats[c]["rate"]):
    print(f"{c}: {stats[c]['rate']:.0%} median {stats[c]['median']:.0f} p10 {stats[c]['p10']:.0f}", end=" | ")
