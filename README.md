# Smidge

Draw the object before your ink runs out. A small neural network guesses as you draw, and it runs entirely on your phone.

- `web/`: the game (TypeScript, no framework), its model runner and a small WebAssembly SIMD kernel
- `train/`: Python code that draws the training images, trains the model, exports it and attacks it
- `shared/`: the rules both languages follow, and drawings that check they agree

```
cd web && npm install && npm run dev                 # play locally
npm test                                             # check the rules, the model and scoring
cd train && uv run python fetch.py                   # download sketches (3.9 GB)
uv run python train.py NAME --width 3 --minutes 60   # train
uv run python export.py NAME                         # put it in the game
```

## Copyright

© 2026 Nicolas Garzione. All rights reserved. This is not open source: please don’t copy, host or sell it. See [LICENSE](LICENSE).

## Credit

The model was trained on [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches by Google, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Scoreboard

`server/` is a Cloudflare Worker with a D1 database. Players send their winning drawings and the Worker works out the points with the game's own code. It doesn't run the model.

Remove a player: `npx wrangler d1 execute smidge-scores --remote --command "DELETE FROM turns WHERE key='name'; DELETE FROM bests WHERE key='name'; UPDATE players SET token='' WHERE key='name'"` (lowercase, no spaces or accents). The name stays blocked.
