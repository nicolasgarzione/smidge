"""Does detail help or hurt? Usage: detail.py NAME [NAME...]
Unseen validation sketches of the puzzle objects, split by stroke count within each object.
'hurt' = finished drawing scores 20+ points below its own best earlier stage."""
import json, sys
import numpy as np, torch
from core import *
from model import Net
from train import HERE, load

pts, off, lab = load("valid")
def run(name):
    ck = torch.load(HERE / "runs" / f"{name}.pt", weights_only=True); cats = ck["cats"]
    net = Net(len(cats) + 1, ck["width"]); net.load_state_dict(ck["state"]); net.eval().to("mps")
    names = [t["name"] for t in json.loads((HERE.parent / "web/public/targets.json").read_text())]
    rows = []
    for n in names:
        t = cats.index(n); S = [[smooth(s) for s in sketch_strokes(pts, off, j, .8)] for j in np.where(lab == t)[0][:300]]
        pre = [(k, m) for k, s in enumerate(S) for m in range(max(1, len(s) - 6), len(s) + 1)]
        im = np.stack([raster(fit(S[k][:m])) for k, m in pre])
        with torch.no_grad(): P = (net(torch.from_numpy(im)[:, None].to("mps")) / ck["T"]).softmax(1).cpu().numpy()
        order = np.argsort(np.argsort([len(s) for s in S], kind="stable")) * 4 // len(S)
        for k, s in enumerate(S):
            ix = [i for i, (q, _) in enumerate(pre) if q == k]; p = P[ix, t]
            rows.append((n, order[k], P[ix[-1]].argmax() == t and p[-1] >= WIN, p.max() - p[-1] > .2, len(s)))
    q = np.array([r[1] for r in rows]); w = np.array([r[2] for r in rows]); h = np.array([r[3] for r in rows]); L = np.array([r[4] for r in rows])
    print(name, "| plainest to most detailed quarter: win", [f"{w[q==i].mean():.0%}" for i in range(4)],
          "hurt", [f"{h[q==i].mean():.0%}" for i in range(4)], "strokes", [round(L[q==i].mean(), 1) for i in range(4)])
    for n in ("snowman", "ice cream"):
        m = np.array([r[0] == n for r in rows]); print("  ", n, "win", [f"{w[m&(q==i)].mean():.0%}" for i in range(4)])
for n in sys.argv[1:]: run(n)
