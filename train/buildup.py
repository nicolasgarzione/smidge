"""Add sensible details one at a time and watch the target's five-copy probability. Usage: buildup.py NAME..."""
import sys, math
import numpy as np, torch
from core import *
from model import Net
from train import HERE
def circ(x, y, r, n=24): return [(x + r * math.cos(i * 6.2832 / n), y + r * math.sin(i * 6.2832 / n)) for i in range(n + 1)]
D = {"snowman": [("three circles", [circ(.5, .25, .1), circ(.5, .47, .13), circ(.5, .76, .17)]),
      ("+eyes", [[(.46, .23)], [(.54, .23)]]), ("+nose", [[(.5, .26), (.56, .28), (.5, .29)]]),
      ("+buttons", [[(.5, .41)], [(.5, .47)], [(.5, .53)]]),
      ("+top hat", [[(.38, .16), (.62, .16)], [(.43, .16), (.43, .04), (.57, .04), (.57, .16)]]),
      ("+arms", [[(.37, .45), (.2, .35)], [(.63, .45), (.8, .35)]])],
     "ice cream": [("cone+scoop", [[(.34, .42), (.5, .92), (.66, .42), (.34, .42)], [(.34, .42), (.32, .28), (.4, .15), (.5, .11), (.6, .15), (.68, .28), (.66, .42)]]),
      ("+1 sprinkle", [[(.45, .25), (.47, .28)]]), ("+3 more", [[(.55, .22), (.57, .2)], [(.4, .34), (.43, .33)], [(.58, .34), (.6, .37)]]),
      ("+waffle lines", [[(.4, .6), (.58, .45)], [(.45, .77), (.62, .55)], [(.6, .6), (.42, .45)]]), ("+cherry", [circ(.5, .08, .03, 10)])]}
for name in sys.argv[1:]:
    ck = torch.load(HERE / "runs" / f"{name}.pt", weights_only=True); cats = ck["cats"] + ["not a drawing"]
    net = Net(len(cats), ck["width"]); net.load_state_dict(ck["state"]); net.eval()
    for obj, steps in D.items():
        d, line = [], []
        for label, add in steps:
            d += [smooth(s) for s in add]
            with torch.no_grad(): p = (net(torch.from_numpy(np.stack([raster(fit(d), s) for s in SHIFTS]))[:, None]) / ck["T"]).softmax(1).mean(0)
            t = int(p.argmax()); line.append(f"{label} {p[cats.index(obj)]:.0%}" + ("" if cats[t] == obj else f" (says {cats[t]})"))
        print(name, obj, "|", " → ".join(line))
