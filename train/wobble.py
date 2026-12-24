"""If tiny drawings are zoomed and cost only their real ink, does an unsteady finger still make tiny hard?
Wobble = random error per point as a share of canvas width (a phone canvas is about 60 mm). Usage: wobble.py NAME"""
import json, sys
import numpy as np, torch
from core import *
from model import Net
from train import HERE, load
ck = torch.load(HERE / "runs" / f"{sys.argv[1]}.q.pt", weights_only=True); cats = ck["cats"]
net = Net(len(cats) + 1, ck["width"]); net.load_state_dict(ck["state"]); net.eval().to("mps")
pts, off, lab = load("valid"); rng = np.random.default_rng(0)
names = [t["name"] for t in json.loads((HERE.parent / "web/public/targets.json").read_text())]
S = [(cats.index(n), j) for n in names for j in np.where(lab == cats.index(n))[0][:20]]; t = np.array([x for x, _ in S])
def wins(draws):
    im = np.stack([raster(f, s) for f in map(fit, draws) for s in SHIFTS])
    with torch.no_grad(): P = torch.cat([(net(torch.from_numpy(im[i:i+4096])[:, None].to("mps")) / ck["T"]).softmax(1).cpu() for i in range(0, len(im), 4096)]).numpy().reshape(len(draws), 5, -1).mean(1)
    return ((P.argmax(1) == t) & (P[np.arange(len(t)), t] >= WIN)).mean()
for f in (.1, .15, .2, .3, .45, .7):
    out = []
    for w in (0, .005, .01, .015):
        d = [[smooth([tuple(np.array(p) + rng.normal(0, w, 2)) for p in s]) for s in sketch_strokes(pts, off, j, f)] for _, j in S]
        out.append(f"{w*60:.1f}mm {wins(d):.0%}")
        if w == .01: spent = np.median([ink(x) for x in d])
    print(f"size {f:.0%} (~{f*60:.0f} mm) ink {spent:.0f} | wins by finger wobble: " + ", ".join(out), flush=True)
