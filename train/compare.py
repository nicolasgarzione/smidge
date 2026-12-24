"""Compare models on the same unseen sketches under the current rules. Usage: compare.py NAME [NAME...]
junk = random scribbles that count as a win for ANY object (lower is better)."""
import json, sys
import numpy as np, torch
from core import *
from model import Net
from train import HERE, load, evaluate

names = [t["name"] for t in json.loads((HERE.parent / "web/public/targets.json").read_text())]
rng = np.random.default_rng(7)
def corners():
    return [[tuple(map(float, rng.random(2))) for _ in range(rng.integers(2, 6))] for _ in range(rng.integers(1, 4))]
def wander():
    out = []
    for _ in range(rng.integers(1, 4)):
        p = rng.random(2); a = rng.random() * 6.28; s = [tuple(map(float, p))]
        for _ in range(rng.integers(5, 25)):
            a += rng.normal(0, .8); p = np.clip(p + .08 * np.array([np.cos(a), np.sin(a)]), 0, 1); s.append(tuple(map(float, p)))
        out.append(smooth(s))
    return out
J = {"corner scribbles": [corners() for _ in range(3000)], "wandering scribbles": [wander() for _ in range(3000)]}
JI = {k: np.stack([raster(fit(d), s) for d in v for s in SHIFTS]) for k, v in J.items()}
for name in sys.argv[1:]:
    ck = torch.load(HERE / "runs" / f"{name}.pt", weights_only=True); cats, T = ck["cats"], ck["T"]
    net = Net(len(cats) + 1, ck["width"]); net.load_state_dict(ck["state"]); net.eval().to("mps")
    o, y = evaluate(net, "valid", "mps"); P = (o / T).softmax(1); p, t = P.max(1); ok = t == y
    r = np.array([(ok & (p >= WIN))[y == i].float().mean().item() for i in range(len(cats))])
    g = [r[cats.index(n)] for n in names]
    line = [f"top1 {ok.float().mean():.1%}", f"wins {(ok & (p >= WIN)).float().mean():.1%}", f"confident but wrong {(~ok & (p >= WIN)).float().mean():.1%}",
            f"objects >=60% {(r >= .6).sum()}", f"our 24: mean {np.mean(g):.1%} worst {names[int(np.argmin(g))]} {min(g):.0%}"]
    for k, im in JI.items():
        with torch.no_grad(): Q = torch.cat([(net(torch.from_numpy(im[i:i+4096])[:, None].to("mps")) / T).softmax(1).cpu() for i in range(0, len(im), 4096)]).reshape(-1, 5, len(cats) + 1).mean(1)
        q, w = Q.max(1); line.append(f"{k} win {((w < len(cats)) & (q >= WIN)).float().mean():.1%}")
    print(name, "|", " | ".join(line), flush=True)
