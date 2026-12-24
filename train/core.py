"""Shared rules in Python. Must match shared/CONTRACT.md and web/src/core.ts."""
import math
import numba as nb
import numpy as np

SIZE, EPS, WIN = 64, 2 / 255, 0.80
FIT = 0.90  # the model sees every drawing zoomed to this size
SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def smooth(stroke):
    n = len(stroke)
    if n < 3:
        return list(stroke)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        best, at = EPS, -1
        for i in range(a + 1, b):
            d = seg_dist(*stroke[i], *stroke[a], *stroke[b])
            if d > best:
                best, at = d, i
        if at >= 0:
            keep[at] = True
            stack += [(a, at), (at, b)]
    return [p for p, k in zip(stroke, keep) if k]


def ink(strokes):
    return sum(1 + 20 * sum(math.dist(a, b) for a, b in zip(s, s[1:])) for s in strokes)


def span(strokes):
    p = [q for s in strokes for q in s]
    if not p:
        return 0.0
    xs, ys = [q[0] for q in p], [q[1] for q in p]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def fit(strokes):
    """Centre the drawing and zoom it so its longer side is FIT. Size on the canvas then can't matter."""
    p = [q for s in strokes for q in s]
    xs, ys = [q[0] for q in p], [q[1] for q in p]
    side = max(max(xs) - min(xs), max(ys) - min(ys))
    k = FIT / side if side > 0 else 1.0
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return [[((x - cx) * k + .5, (y - cy) * k + .5) for x, y in s] for s in strokes]


def segments(strokes):
    out = []
    for s in strokes:
        if len(s) == 1:
            out.append((*s[0], *s[0]))
        out += [(*a, *b) for a, b in zip(s, s[1:])]
    return np.array(out, np.float32).reshape(-1, 4)


@nb.njit(fastmath=False, cache=True)
def draw_seg(img, ax, ay, bx, by):
    """Pixel-space segment; only touches pixels the 1.5 px falloff can reach."""
    n = img.shape[0]
    x0, x1 = max(0, int(math.floor(min(ax, bx) - 2))), min(n - 1, int(math.ceil(max(ax, bx) + 2)))
    y0, y1 = max(0, int(math.floor(min(ay, by) - 2))), min(n - 1, int(math.ceil(max(ay, by) + 2)))
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    for r in range(y0, y1 + 1):
        for c in range(x0, x1 + 1):
            ex, ey = c + 0.5 - ax, r + 0.5 - ay
            t = 0.0 if l2 == 0 else min(1.0, max(0.0, (ex * dx + ey * dy) / l2))
            v = 1.5 - math.sqrt((ex - t * dx) ** 2 + (ey - t * dy) ** 2)
            if v > img[r, c]:
                img[r, c] = min(1.0, v)


@nb.njit(cache=True)
def _raster(segs, sx, sy):
    img = np.zeros((64, 64), np.float32)
    for i in range(len(segs)):
        draw_seg(img, segs[i, 0] * 64.0 + sx, segs[i, 1] * 64.0 + sy,
                 segs[i, 2] * 64.0 + sx, segs[i, 3] * 64.0 + sy)
    return img


def raster(strokes, shift=(0, 0)):
    return _raster(segments(strokes), float(shift[0]), float(shift[1]))


@nb.njit(parallel=True, cache=True)
def make_batch(pts, off, idx, seed, augment, junk_frac, cut_frac, extra_frac=0.0):
    """Draw sketches idx. Returns images (B,64,64) and strength (B): how much of the
    correct label to trust; -1 marks generated junk."""
    B = len(idx)
    out = np.zeros((B, 64, 64), np.float32)
    strength = np.ones(B, np.float32)
    for b in nb.prange(B):
        np.random.seed((seed * 1000003 + b * 7919) % 4294967291)
        img = out[b]
        if augment and np.random.random() < junk_frac:
            strength[b] = -1.0
            kind = np.random.randint(0, 4)
            for _ in range(np.random.randint(1, 7)):
                x, y = np.random.random() * 64, np.random.random() * 64
                if kind == 0:      # dots
                    draw_seg(img, x, y, x, y)
                elif kind == 1:    # straight lines
                    draw_seg(img, x, y, np.random.random() * 64, np.random.random() * 64)
                else:              # wandering scribble / zigzag
                    a = np.random.random() * 6.28
                    step = 2 + np.random.random() * (6 if kind == 2 else 25)
                    for _ in range(np.random.randint(3, 25)):
                        a += np.random.normal(0.0, 0.7 if kind == 2 else 2.0)
                        nx = min(62.0, max(2.0, x + step * math.cos(a)))
                        ny = min(62.0, max(2.0, y + step * math.sin(a)))
                        draw_seg(img, x, y, nx, ny)
                        x, y = nx, ny
            continue
        s, e = off[idx[b]], off[idx[b] + 1]
        n = e - s
        rot = np.random.uniform(-0.2, 0.2) if augment else 0.0
        ca, sa = math.cos(rot), math.sin(rot)
        flip = -1.0 if augment and np.random.random() < 0.5 else 1.0
        P = np.zeros((n, 2))
        x = y = 0.0
        for i in range(n):
            x += pts[s + i, 0]; y += pts[s + i, 1]
            P[i, 0], P[i, 1] = flip * (ca * x - sa * y), sa * x + ca * y
        x0, x1, y0, y1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
        side = max(x1 - x0, y1 - y0, 1.0)
        frac = np.random.uniform(0.70, 1.0) if augment else 0.85
        k = 64.0 * frac / side
        w, h = (x1 - x0) * k, (y1 - y0) * k
        ox = (np.random.random() if augment else 0.5) * (64 - w) - x0 * k
        oy = (np.random.random() if augment else 0.5) * (64 - h) - y0 * k
        m = n
        # Cut after scaling, so a half-drawn sketch stays its real size.
        if augment and np.random.random() < cut_frac:
            f = np.random.uniform(0.15, 1.0)
            m = max(2, int(n * f))
            strength[b] = min(1.0, m / n / 0.8)
        new = True
        qx = qy = 0.0
        for i in range(m):
            px, py = P[i, 0] * k + ox, P[i, 1] * k + oy
            if new:
                if pts[s + i, 2] == 1:
                    draw_seg(img, px, py, px, py)
            else:
                draw_seg(img, qx, qy, px, py)
            qx, qy = px, py
            new = pts[s + i, 2] == 1
        # Small extras (sprinkles, buttons, ticks) that must not change the answer.
        if augment and np.random.random() < extra_frac:
            for _ in range(np.random.randint(1, 8)):
                cx = ox + x0 * k + np.random.uniform(0.1, 0.9) * w
                cy = oy + y0 * k + np.random.uniform(0.1, 0.9) * h
                kind = np.random.randint(0, 3)
                if kind == 0:
                    draw_seg(img, cx, cy, cx, cy)
                elif kind == 1:
                    a, ln = np.random.random() * 6.28, np.random.uniform(2.0, 7.0)
                    draw_seg(img, cx, cy, cx + ln * math.cos(a), cy + ln * math.sin(a))
                else:
                    rad = np.random.uniform(1.5, 4.0)
                    for j in range(8):
                        draw_seg(img, cx + rad * math.cos(j * .7854), cy + rad * math.sin(j * .7854),
                                 cx + rad * math.cos((j + 1) * .7854), cy + rad * math.sin((j + 1) * .7854))
    return out, strength


def sketch_strokes(pts, off, i, frac=0.85):
    """One dataset sketch as unit-square strokes, centred, for the game rules."""
    a = pts[off[i]:off[i + 1]].astype(np.float64)
    P = np.cumsum(a[:, :2], 0)
    lo, hi = P.min(0), P.max(0)
    k = frac / max((hi - lo).max(), 1)
    P = (P - lo) * k + (1 - (hi - lo) * k) / 2
    out, cur = [], []
    for p, up in zip(P, a[:, 2]):
        cur.append((float(p[0]), float(p[1])))
        if up == 1:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out
