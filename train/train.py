"""Train. Usage: train.py NAME [--width 1] [--minutes 12] [--bench]

Time-boxed: the cosine schedule follows the clock, so a run always finishes on time.
"""
import argparse, json, queue, threading, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from core import make_batch
from model import Net

HERE = Path(__file__).parent
DATA = HERE / "data20k"


def load(split):
    z = np.load(DATA / f"{split}.npz")
    pts = np.asarray(np.memmap(DATA / f"{split}.pts", np.int16, "r")).reshape(-1, 3)
    return pts, z["off"], z["lab"].astype(np.int64)


def evaluate(net, split, dev, bs=2048):
    pts, off, lab = load(split)
    net.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(lab), bs):
            x, _ = make_batch(pts, off, np.arange(i, min(i + bs, len(lab))), 0, False, 0.0, 0.0)
            outs.append(net(torch.from_numpy(x)[:, None].to(dev)).float().cpu())
    return torch.cat(outs), torch.from_numpy(lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--width", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=12); ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--detail", type=float, default=0.35, help="share of each batch drawn from the most detailed quarter")
    ap.add_argument("--extra", type=float, default=0.25, help="share of sketches given small random extras")
    ap.add_argument("--lr", type=float, default=4e-3); ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    cats = json.loads((DATA / "categories.json").read_text())
    C = len(cats) + 1
    pts, off, lab = load("train")
    # The most detailed quarter of each category, by stroke count.
    strokes = np.add.reduceat(pts[:, 2], off[:-1], dtype=np.int32)
    rich = np.concatenate([i[np.argsort(-strokes[i], kind="stable")[:len(i) // 4]]
                           for i in np.split(np.arange(len(lab)), np.flatnonzero(np.diff(lab)) + 1)])
    torch.manual_seed(0); rng = np.random.default_rng(0)
    net = Net(C, a.width).to(dev)
    print(f"{sum(p.numel() for p in net.parameters())} params, {len(lab)} sketches, {dev}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02)

    q = queue.Queue(4)
    def feed():
        step = 0
        try:
            while True:
                idx = rng.integers(0, len(lab), a.bs)
                k = int(a.bs * a.detail); idx[:k] = rich[rng.integers(0, len(rich), k)]
                idx.sort()
                x, s = make_batch(pts, off, idx, step, True, 0.05, 0.35, a.extra)
                y = lab[idx].copy(); y[s < 0] = C - 1
                q.put((x, y, np.abs(s))); step += 1
        except BaseException as e:
            q.put(e)  # a dead feeder must stop training, not hang it
    def batch():
        b = q.get(timeout=120)
        if isinstance(b, BaseException):
            raise b
        return b
    threading.Thread(target=feed, daemon=True).start()
    batch()  # compile before the clock starts

    t0, step, seen, limit = time.time(), 0, 0.0, (0.5 if a.bench else a.minutes) * 60
    net.train()
    while (el := time.time() - t0) < limit:
        p = el / limit
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, step / 300) * (0.5 + 0.5 * np.cos(np.pi * p)) + 1e-5
        x, y, s = batch()
        x, y, s = torch.from_numpy(x)[:, None].to(dev), torch.from_numpy(y).to(dev), torch.from_numpy(s).to(dev)
        lp = F.log_softmax(net(x), 1)
        # Cut-off sketches get a softer answer: the rest of the belief is spread evenly.
        loss = -(s * lp.gather(1, y[:, None])[:, 0] + (1 - s) * lp.mean(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 500 == 0:
            (HERE / "runs").mkdir(exist_ok=True)
            torch.save(net.state_dict(), HERE / "runs" / f"{a.name}.partial")
            print(f"{time.time()-t0:5.0f}s step {step} loss {loss.item():.3f} "
                  f"{step*a.bs/(time.time()-t0):.0f} img/s epoch {step*a.bs/len(lab):.2f}", flush=True)
    if a.bench:
        print(f"bench: {step*a.bs/(time.time()-t0):.0f} img/s"); return

    logits, y = evaluate(net, "valid", dev)
    T = min(np.arange(0.5, 2.0, 0.02), key=lambda t: F.cross_entropy(logits / t, y).item())
    pr = (logits / T).softmax(1); top = pr.argmax(1)
    win = (top == y) & (pr.max(1).values >= 0.8)
    rate = {c: win[y == i].float().mean().item() for i, c in enumerate(cats)}
    rep = {"top1": (top == y).float().mean().item(), "win80": win.float().mean().item(), "temperature": float(T),
           "targets_ge_60": sum(v >= .6 for v in rate.values()), "steps": step, "width": a.width}
    print(json.dumps(rep))
    (HERE / "runs").mkdir(exist_ok=True)
    torch.save({"state": net.cpu().state_dict(), "width": a.width, "T": float(T), "cats": cats,
                "report": rep, "rate": rate}, HERE / "runs" / f"{a.name}.pt")


if __name__ == "__main__":
    main()
