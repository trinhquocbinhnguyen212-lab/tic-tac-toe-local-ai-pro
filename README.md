# Tic Tac Toe — 3×3, 4×4, 5×5 vs a local AI

Open `index.html`, or run `node server.js` and open `index.html` (this also saves learning into `learned/`).

| Mode | Win | Model (4 layers, 256 wide) | Parameters |
|---|---|---|---|
| 3×3 | 3 in a row | `models/model_3x3.js` | 138,761 |
| 4×4 | 4 in a row | `models/model_4x4.js` | 144,144 |
| 5×5 | 4 in a row | `models/model_5x5.js` | 151,065 |

- `learned/`: what the bots learned (see `learned/README.md`).
- `train/`: how the models were made (`mcts.c` makes training data, `train.py` trains).
- `netlify/`, `package.json`: optional shared learning of 3×3 games on Netlify.
- Corner terminal `>_`: shows the model's move scores, and `train` / `reset` / `original` / `export` act on the current mode.

YOU CAN ALSO TRY IN THIS LINK: https://trinhquocbinhnguyen212-lab.github.io/tic-tac-toe-local-ai-pro/

My 5x5 win logic is broken so you can try fix it im so lazy
