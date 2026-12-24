"""Download Quick, Draw! Sketch-RNN files, keep a slice of each, discard the rest.

Output (train/data20k/):
  categories.json     kept category names, in label order
  {split}.pts         raw int16 (N,3) = dx,dy,pen_lifted, memory-mapped when read
  {split}.npz         off int64 (M+1); lab int16 (M)
Splits: train = first TRAIN rows; attack = the next ATTACK rows (never trained on);
valid and test come from Google's own splits.
"""
import io, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

TRAIN, ATTACK, EVAL = 20000, 1000, 500
MERGED = {"line", "squiggle", "zigzag"}  # these are "not a drawing", see CONTRACT.md
OUT = Path(__file__).parent / "data20k"
CATS_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
BASE = "https://storage.googleapis.com/quickdraw_dataset/sketchrnn/"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def one(cat):
    raw = get(BASE + urllib.parse.quote(cat) + ".npz")
    z = np.load(io.BytesIO(raw), encoding="latin1", allow_pickle=True)
    tr = z["train"]
    pick = {"train": tr[:TRAIN], "attack": tr[TRAIN:TRAIN + ATTACK],
            "valid": z["valid"][:EVAL], "test": z["test"][:EVAL]}
    return {k: ([len(s) for s in v], np.concatenate(list(v)).astype(np.int16)) for k, v in pick.items()}


def main():
    OUT.mkdir(exist_ok=True)
    cats = [c for c in get(CATS_URL).decode().split("\n") if c.strip()]
    cats = [c for c in cats if c not in MERGED]
    acc = {k: ([], open(OUT / f"{k}.pts", "wb"), []) for k in ("train", "attack", "valid", "test")}
    t = time.time()
    with ThreadPoolExecutor(6) as ex:
        for i, res in enumerate(ex.map(one, cats)):
            for k, (lens, pts) in res.items():
                acc[k][0].extend(lens); acc[k][1].write(pts.tobytes()); acc[k][2].extend([i] * len(lens))
            if i % 20 == 0:
                print(i, cats[i], f"{time.time()-t:.0f}s", flush=True)
    for k, (lens, pts, lab) in acc.items():
        pts.close()
        np.savez(OUT / f"{k}.npz", lab=np.array(lab, np.int16),
                 off=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
        print(k, len(lab), flush=True)
    (OUT / "categories.json").write_text(json.dumps(cats))
    print("done", f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
