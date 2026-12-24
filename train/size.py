"""Does size matter? The same unseen sketches at several sizes, seen as drawn and zoomed to one size. Usage: size.py NAME"""
import json, sys
import numpy as np, torch
from core import *
from model import Net
from train import HERE, load
ck = torch.load(HERE / "runs" / f"{sys.argv[1]}.q.pt", weights_only=True); cats = ck["cats"]
net = Net(len(cats) + 1, ck["width"]); net.load_state_dict(ck["state"]); net.eval().to("mps")
pts, off, lab = load("valid")
names = [t["name"] for t in json.loads((HERE.parent / "web/public/targets.json").read_text())]
S = [(cats.index(n), j) for n in names for j in np.where(lab == cats.index(n))[0][:60]]
def zoom(d, to):
    p = np.array([q for s in d for q in s]); lo, hi = p.min(0), p.max(0); k = to / max((hi - lo).max(), 1e-6); c = (lo + hi) / 2
    return [[tuple(float(v) for v in (np.array(q) - c) * k + .5) for q in s] for s in d]
def wins(draws):
    im = np.stack([raster(d, s) for d in draws for s in SHIFTS])
    with torch.no_grad(): P = torch.cat([(net(torch.from_numpy(im[i:i+4096])[:, None].to("mps")) / ck["T"]).softmax(1).cpu() for i in range(0, len(im), 4096)]).numpy().reshape(len(draws), 5, -1).mean(1)
    t = np.array([x for x, _ in S]); return ((P.argmax(1) == t) & (P[np.arange(len(t)), t] >= WIN)).mean()
for f in (.3, .4, .5, .6, .7, .8, .9, 1.0):
    d = [[smooth(s) for s in sketch_strokes(pts, off, j, f)] for _, j in S]
    print(f"drawn at {f:.0%}: recognized as drawn {wins(d):.0%}, zoomed to 75% {wins([zoom(x, .75) for x in d]):.0%}, 85% {wins([zoom(x, .85) for x in d]):.0%}, 95% {wins([zoom(x, .95) for x in d]):.0%}, ink {np.mean([ink(x) for x in d]):.0f}", flush=True)
