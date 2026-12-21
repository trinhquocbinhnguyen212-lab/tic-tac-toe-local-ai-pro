# learned/

What the bots have learned lives here, one pair of files per mode:

- `weights_3x3.json`, `weights_4x4.json`, `weights_5x5.json`: the trained network (base64 float32).
- `games_3x3.json`, `games_4x4.json`, `games_5x5.json`: the games that were played (lists of cells).

The page loads `weights_*.json` from this folder when it exists and uses it instead of the built-in model.
Run `node server.js` to have the game write into this folder automatically.
On static hosting (Netlify, GitHub Pages) nothing can write here: use the **export** button in the
terminal and copy the downloaded files into this folder, then deploy again.
