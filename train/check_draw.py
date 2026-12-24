"""Quick check: the fast batch drawer matches the contract drawer."""
import numpy as np
from core import *
from train import load
p, o, l = load("attack")
im, _ = make_batch(p, o, np.arange(0, len(l), 3000), 0, False, 0., 0.)
worst = max(abs(im[k] - raster(fit(sketch_strokes(p, o, i)))).max() for k, i in enumerate(range(0, len(l), 3000)))
print("batch vs contract drawer, worst pixel:", worst); assert worst < 0.01
for r in im[2][::2, ::2]: print("".join(" .#"[int(v * 2)] for v in r))
