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


@nb.njit(cache=True)
def _smooth(P, a, b, eps, keep):
    """Ramer-Douglas-Peucker on P[a..b], marking kept points."""
    keep[a] = keep[b] = True
    stack = [(a, b)]
    while stack:
        a, b = stack.pop()
        best, at = eps, -1
        dx, dy = P[b, 0] - P[a, 0], P[b, 1] - P[a, 1]
        l2 = dx * dx + dy * dy
        for i in range(a + 1, b):
            ex, ey = P[i, 0] - P[a, 0], P[i, 1] - P[a, 1]
            t = 0.0 if l2 == 0 else min(1.0, max(0.0, (ex * dx + ey * dy) / l2))
            d = math.sqrt((ex - t * dx) ** 2 + (ey - t * dy) ** 2)
            if d > best:
                best, at = d, i
        if at >= 0:
            keep[at] = True
            stack.append((a, at)); stack.append((at, b))


@nb.njit(parallel=True, cache=True)
def make_batch(pts, off, idx, seed, augment, junk_frac, cut_frac, extra_frac=0.0):
    """Draw sketches idx the way the game shows them: drawn at some size by an unsteady finger, smoothed,
    then zoomed to FIT. Returns images (B,64,64) and strength (B): how much of the correct label to trust;
    -1 marks generated junk."""
    B = len(idx)
    out = np.zeros((B, 64, 64), np.float32)
    strength = np.ones(B, np.float32)
    for b in nb.prange(B):
        np.random.seed((seed * 1000003 + b * 7919) % 4294967291)
        img = out[b]
        # Segments in drawing units, collected first so the finished drawing can be zoomed as a whole.
        S = np.zeros((1400, 4)); m = 0
        if augment and np.random.random() < junk_frac:
            strength[b] = -1.0
            kind = np.random.randint(0, 5)
            for _ in range(np.random.randint(1, 4 if kind == 4 else 7)):
                x, y = np.random.random(), np.random.random()
                if kind == 0:      # dots
                    S[m] = (x, y, x, y); m += 1
                elif kind == 1:    # straight lines
                    S[m] = (x, y, np.random.random(), np.random.random()); m += 1
                elif kind == 4:    # a few random corners: how the attacker starts
                    for _ in range(np.random.randint(1, 5)):
                        nx, ny = np.random.random(), np.random.random()
                        S[m] = (x, y, nx, ny); m += 1
                        x, y = nx, ny
                else:              # wandering scribble / zigzag
                    a = np.random.random() * 6.28
                    step = 0.03 + np.random.random() * (0.1 if kind == 2 else 0.4)
                    for _ in range(np.random.randint(3, 25)):
                        a += np.random.normal(0.0, 0.7 if kind == 2 else 2.0)
                        nx = min(1.0, max(0.0, x + step * math.cos(a)))
                        ny = min(1.0, max(0.0, y + step * math.sin(a)))
                        S[m] = (x, y, nx, ny); m += 1
                        x, y = nx, ny
        else:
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
            side = max(P[:, 0].max() - P[:, 0].min(), P[:, 1].max() - P[:, 1].min(), 1.0)
            # Finger wobble and smoothing are fixed amounts of canvas, so they grow as the drawing shrinks.
            size = np.random.uniform(0.15, 0.95) if augment else 0.90
            wob = np.random.uniform(0.0, 0.008) / size if augment and np.random.random() < 0.6 else 0.0
            for i in range(n):
                P[i, 0] = P[i, 0] / side + (np.random.normal(0.0, wob) if wob > 0 else 0.0)
                P[i, 1] = P[i, 1] / side + (np.random.normal(0.0, wob) if wob > 0 else 0.0)
            c = n
            if augment and np.random.random() < cut_frac:
                c = max(2, int(n * np.random.uniform(0.15, 1.0)))
                strength[b] = min(1.0, c / n / 0.8)
            keep = np.ones(n, np.bool_)
            if augment:
                keep[:] = False
                a = 0
                for i in range(c):
                    if pts[s + i, 2] == 1 or i == c - 1:
                        _smooth(P, a, i, 2 / 255 / size, keep)
                        a = i + 1
            q, new = 0, True
            for i in range(c):
                up = pts[s + i, 2] == 1
                if new and up:
                    S[m] = (P[i, 0], P[i, 1], P[i, 0], P[i, 1]); m += 1
                elif not new and keep[i]:
                    S[m] = (P[q, 0], P[q, 1], P[i, 0], P[i, 1]); m += 1
                if new or keep[i]:
                    q = i
                new = up
                if m >= 1300:
                    break
        if m == 0:
            continue
        x0 = min(S[:m, 0].min(), S[:m, 2].min()); x1 = max(S[:m, 0].max(), S[:m, 2].max())
        y0 = min(S[:m, 1].min(), S[:m, 3].min()); y1 = max(S[:m, 1].max(), S[:m, 3].max())
        # Small extras (sprinkles, buttons, ticks) that must not change the answer.
        if augment and strength[b] >= 0 and np.random.random() < extra_frac:
            for _ in range(np.random.randint(1, 8)):
                cx, cy = x0 + np.random.uniform(0.1, 0.9) * (x1 - x0), y0 + np.random.uniform(0.1, 0.9) * (y1 - y0)
                kind = np.random.randint(0, 3)
                if kind == 0:
                    S[m] = (cx, cy, cx, cy); m += 1
                elif kind == 1:
                    a, ln = np.random.random() * 6.28, np.random.uniform(0.03, 0.12)
                    S[m] = (cx, cy, cx + ln * math.cos(a), cy + ln * math.sin(a)); m += 1
                else:
                    rad = np.random.uniform(0.025, 0.07)
                    for j in range(8):
                        S[m] = (cx + rad * math.cos(j * .7854), cy + rad * math.sin(j * .7854),
                                cx + rad * math.cos((j + 1) * .7854), cy + rad * math.sin((j + 1) * .7854)); m += 1
        side = max(x1 - x0, y1 - y0)
        k = 64.0 * (FIT * (np.random.uniform(0.96, 1.04) if augment else 1.0)) / side if side > 0 else 64.0
        ox = 32.0 - (x0 + x1) / 2 * k + (np.random.uniform(-1.5, 1.5) if augment else 0.0)
        oy = 32.0 - (y0 + y1) / 2 * k + (np.random.uniform(-1.5, 1.5) if augment else 0.0)
        for i in range(m):
            draw_seg(img, S[i, 0] * k + ox, S[i, 1] * k + oy, S[i, 2] * k + ox, S[i, 3] * k + oy)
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
