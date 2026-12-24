"""Quick attacker. Usage: attack.py NAME [--targets 12] [--steps 40]

For each target finds the cheapest win two ways, under the full game rules:
  trim    start from winning real sketches; drop or shorten strokes while they still win
  random  start from a few random strokes; keep nudges that raise confidence, then cut ink
Writes reports/attack-NAME.json and a contact sheet reports/attack-NAME.svg.
"""
import argparse, json, time
import numpy as np, torch
from core import *
from model import Net
from train import HERE, load

ap = argparse.ArgumentParser(); ap.add_argument("name")
ap.add_argument("--targets", type=int, default=12); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--steps", type=int, default=40)
a = ap.parse_args()
ck = torch.load(HERE / "runs" / f"{a.name}.q.pt", weights_only=True)
cats, T = ck["cats"], ck["T"]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
net = Net(len(cats) + 1, ck["width"]); net.load_state_dict(ck["state"]); net.eval().to(dev)
pts, off, lab = load("attack")
names = [t["name"] for t in json.loads((HERE.parent / "web/public/targets.json").read_text())][a.skip:a.skip + a.targets]
out = a.name + (f"-{a.skip}" if a.skip else "")
rng = np.random.default_rng(0)
MARGIN = .08  # records must win clearly, not by a hair no person could reproduce
SIZE_MIN = .40  # the machine has no finger wobble, so it isn't allowed to draw smaller than this


def size(d):
    """Longer side, ignoring dots and specks: otherwise a stray dot makes a tiny drawing pass as a big one."""
    return span([s for s in d if ink([s]) > 1.6])


def score(draws, tids):
    """(five-copy target probability, is a win) for each smoothed drawing."""
    im = np.stack([raster(f, s) for f in map(fit, draws) for s in SHIFTS])
    with torch.no_grad():
        P = torch.cat([(net(torch.from_numpy(im[i:i + 4096])[:, None].to(dev)) / T).softmax(1).cpu()
                       for i in range(0, len(im), 4096)]).numpy().reshape(len(draws), 5, -1).mean(1)
    p = P[np.arange(len(draws)), tids]
    win = (P.argmax(1) == tids) & (p >= WIN + MARGIN) & np.array([size(d) >= SIZE_MIN for d in draws])
    return p, win


def edits(d):
    """Cheaper versions of a drawing."""
    out = [d[:i] + d[i + 1:] for i in range(len(d)) if len(d) > 1]
    for i, s in enumerate(d):
        if len(s) > 1:
            out += [d[:i] + [s[1:]] + d[i + 1:], d[:i] + [s[:-1]] + d[i + 1:]]
        if len(s) > 2:
            k = int(rng.integers(1, len(s) - 1))
            out.append(d[:i] + [s[:k] + s[k + 1:]] + d[i + 1:])
    return out


def nudge(d, size):
    d = [list(s) for s in d]
    s = d[rng.integers(len(d))]; k = rng.integers(len(s))
    s[k] = tuple(float(v) for v in np.clip(np.array(s[k]) + rng.normal(0, size, 2), 0, 1))
    return [smooth(q) for q in d]


def trim(pool, tid):
    p, w = score(pool, np.full(len(pool), tid))
    live = sorted([d for d, ok in zip(pool, w) if ok], key=ink)[:16]
    for _ in range(a.steps):
        cand, own = [], []
        for i, d in enumerate(live):
            opts = edits(d)
            opts = [opts[j] for j in rng.permutation(len(opts))[:12]]
            cand += opts; own += [i] * len(opts)
        if not cand:
            break
        _, w = score(cand, np.full(len(cand), tid))
        for c, i, ok in zip(cand, own, w):
            if ok and ink(c) < ink(live[i]):
                live[i] = c
    return min(live, key=ink) if live else None


def scribble(tid):
    def rand():
        return [[tuple(map(float, .25 + .5 * rng.random(2))) for _ in range(rng.integers(2, 6))] for _ in range(rng.integers(1, 4))]
    live = [rand() for _ in range(256)]
    p, w = score(live, np.full(256, tid))
    keep = np.argsort(-p)[:24]; live = [live[i] for i in keep]; p = p[keep]
    for step in range(a.steps):
        cand = [nudge(d, .08 if step < a.steps / 2 else .03) for d in live for _ in range(10)]
        q, w = score(cand, np.full(len(cand), tid))
        for j, c in enumerate(cand):
            if q[j] > p[j // 10] and size(c) >= SIZE_MIN:
                live[j // 10], p[j // 10] = c, q[j]
    return trim(live, tid)


res, t0 = {}, time.time()
for n in names:
    tid = cats.index(n)
    pool = [[smooth(s) for s in sketch_strokes(pts, off, j, SIZE_MIN + .02)] for j in np.where(lab == tid)[0][:200]]
    r = {"typical": None}
    for kind, d in (("trim", trim(pool, tid)), ("random", scribble(tid))):
        r[kind] = None if d is None else dict(ink=round(ink(d), 1), strokes=d)
    res[n] = r
    print(f"{n}: trim {r['trim'] and r['trim']['ink']}, random {r['random'] and r['random']['ink']}  {time.time()-t0:.0f}s", flush=True)
(HERE.parent / "reports" / f"attack-{out}.json").write_text(json.dumps(res))

W, svg = 130, []
for i, (n, r) in enumerate(res.items()):
    for k, kind in enumerate(("trim", "random")):
        x, y = (i % 6) * (W + 10) + 5, (i // 6) * 330 + k * 160 + 20
        svg.append(f'<rect x="{x}" y="{y}" width="{W}" height="{W}" fill="#fff" stroke="#999"/>')
        if r[kind]:
            svg.append(f'<text x="{x}" y="{y-4}" font-size="11">{n} {kind} {r[kind]["ink"]}</text>')
            for s in r[kind]["strokes"]:
                q = s if len(s) > 1 else [s[0], (s[0][0] + .001, s[0][1])]
                svg.append(f'<polyline fill="none" stroke="#1f2a5a" stroke-width="4" stroke-linecap="round" points="{" ".join(f"{x+u*W:.1f},{y+v*W:.1f}" for u, v in q)}"/>')
        else:
            svg.append(f'<text x="{x}" y="{y-4}" font-size="11">{n} {kind}: none found</text>')
h = ((len(res) + 5) // 6) * 330 + 10
(HERE.parent / "reports" / f"attack-{out}.svg").write_text(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="850" height="{h}" font-family="sans-serif"><rect width="850" height="{h}" fill="#f4f4f4"/>{"".join(svg)}</svg>')
