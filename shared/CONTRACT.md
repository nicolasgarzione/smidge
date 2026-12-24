# Smidge contract v1

Python (`train/core.py`) and TypeScript (`web/src/core.ts`) both implement this. `shared/fixtures.json` checks them.

- **Coordinates:** canvas is the unit square, x right, y down. A drawing is a list of strokes; a stroke is a list of [x, y].
- **Smoothing:** Ramer–Douglas–Peucker per stroke, epsilon 2/255, distance to the *segment*. Keep a point when distance > epsilon; on ties the first farthest point wins. Applied live as well as on release.
- **Ink (drops):** sum over smoothed strokes of 20 × length + 1.
- **Frame rule:** max(bbox width, bbox height) of smoothed points ≥ 0.70.
- **Pixels:** 64 × 64, value 0 = blank, 1 = ink. Points scale by 64. Pixel (row, col) has its centre at (col + 0.5, row + 0.5). d = distance to the nearest segment; value = clamp(1.5 − d, 0, 1). A one-point stroke is a zero-length segment.
- **Model input:** that image, unnormalized.
- **Win:** average the softmax probabilities (after temperature) of five copies shifted by (0,0), (1,0), (−1,0), (0,1), (0,−1) pixels. Shifts move the points before drawing. Win = target is the top answer, with probability ≥ 0.80, and the frame rule passes. Judged when the finger lifts.
- **Answers:** 342 Quick, Draw! categories in `categories` order, then "not a drawing" last. "line", "squiggle" and "zigzag" are merged into it.
- **Model file:** `model.json` (layers, categories, temperature, version, byte offsets) and `model.bin`. Each layer stores float32 scale per output channel, float32 bias per output channel, then int8 weights in PyTorch order. Weight = int8 × scale. Convolutions are 3 × 3 with padding 1; ReLU follows every convolution.
