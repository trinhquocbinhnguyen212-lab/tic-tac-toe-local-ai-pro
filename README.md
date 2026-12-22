# Tic Tac Toe — 3×3, 4×4, 5×5 vs a local AI

| Mode | Win | Model | Parameters |
|---|---|---|---|
| 3×3 | 3 in a row | `models/model_3x3.js` | 138,761 |
| 4×4 | 4 in a row | `models/model_4x4.js` | 144,144 |
| 5×5 | **5 in a row** | `models/model_5x5.js` | 151,065 |

## Run
- **GitHub Pages**: push everything, then Settings → Pages → Deploy from branch → `main` / root. The game opens at `https://<user>.github.io/<repo>/`.
- **Windows, one click**: double-click `TicTacToe-Launcher.exe` (keep it in the same folder as `server.js`). It checks that Node.js is installed, runs `node server.js`, opens the game, and stops the server when you close its window. Source: `launcher/launcher.c`; rebuild with the command at the top of that file. Windows may show a SmartScreen warning for an unsigned .exe: More info → Run anyway.
- **Locally**: `npm start` (or `node server.js`), open http://localhost:8080. Learning is written into `learned/` by the server.

## Modes
- **vs bot**: levels 1-7, pick X or O. The bot learns from every game and when you press **train** in the terminal.
- **Solo (2 players)**: tick *Solo (2 players)*. Two people share the screen, X and O take turns, no bot and no learning. It has its own X / Draws / O score.

## Where learning is saved
The terminal (`>_`) prints `saving to: ...` when a model loads.
1. **This browser**: always (localStorage).
2. **`node server.js`**: also writes into `learned/` by itself.
3. **By hand**: **export** downloads `weights_<mode>.json` and `games_<mode>.json`; put them in `learned/`, then commit and push.

When the page loads it uses the newest of: this browser, `learned/` on the site, the built-in model. Files you push to `learned/` are loaded by everyone who opens the page. GitHub Pages is static, so a visitor's learning stays in their own browser.

## Folders
- `train/`: `mcts.c` makes training data, `train.py` trains (`./mcts 5 5 1500 30000 1 data/5x5_a.bin`, `python3 train.py 5x5 270`).

virustotal scan https://www.virustotal.com/gui/file/e0f80d26bef0dbc01d8a300cb5429bcb7b5ac83980b2bbe3c016b45319922525?nocache=1
