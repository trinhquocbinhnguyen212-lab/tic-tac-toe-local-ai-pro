/* Policy networks (one per mode) and where their learning is stored.
   Network: inputs (my marks, their marks) -> 256 -> 256 -> 256 -> one score per cell. */
const MODES = {
  "3x3": { n: 3, k: 3 }, // 3 in a row on a 3x3 board
  "4x4": { n: 4, k: 4 }, // 4 in a row on a 4x4 board
  "5x5": { n: 5, k: 5 }, // 5 in a row on a 5x5 board
};
const HIDDEN = 256;

/* the 8 rotations/mirrors of an n x n board, as lists of cell indexes */
const SYM = (() => {
  const cache = {};
  return (n) =>
    (cache[n] ||= [
      (r, c) => [r, c], (r, c) => [r, n - 1 - c], (r, c) => [n - 1 - r, c], (r, c) => [n - 1 - r, n - 1 - c],
      (r, c) => [c, r], (r, c) => [c, n - 1 - r], (r, c) => [n - 1 - c, r], (r, c) => [n - 1 - c, n - 1 - r],
    ].map((f) => {
      const p = [];
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { const [a, b] = f(r, c); p.push(a * n + b); }
      return p;
    }));
})();

class Net {
  constructor(mode, b64) {
    this.mode = mode;
    this.C = MODES[mode].n ** 2;
    this.sizes = [2 * this.C, HIDDEN, HIDDEN, HIDDEN, this.C];
    this.layers = [];
    let total = 0;
    for (let l = 0; l < 4; l++) {
      const inp = this.sizes[l], out = this.sizes[l + 1];
      this.layers.push({ inp, out, w: total, b: total + inp * out });
      total += inp * out + out;
    }
    this.params = total;
    this.original = Net.decode(b64);
    if (this.original.length !== total) throw new Error(`${mode}: weights do not fit the network`);
    this.w = new Float32Array(this.original);
    this.acts = this.sizes.map((s) => new Float32Array(s));
    this.source = "built-in model";
  }

  static decode(b64) {
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }
  toB64() {
    const bytes = new Uint8Array(this.w.buffer, this.w.byteOffset, this.w.byteLength);
    let s = "";
    for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return btoa(s);
  }
  setB64(b64) {
    const w = Net.decode(b64);
    if (w.length !== this.params) throw new Error("saved weights do not fit this network");
    this.w.set(w);
  }
  restore() { this.w.set(this.original); }
  randomize() {
    for (const { inp, out, w, b } of this.layers) {
      const limit = Math.sqrt(6 / inp);
      for (let i = 0; i < inp * out; i++) this.w[w + i] = (Math.random() * 2 - 1) * limit;
      this.w.fill(0, b, b + out);
    }
  }

  forward(board, me) {
    const x = this.acts[0], C = this.C;
    for (let i = 0; i < C; i++) {
      x[i] = board[i] === me ? 1 : 0;
      x[C + i] = board[i] && board[i] !== me ? 1 : 0;
    }
    for (let l = 0; l < 4; l++) {
      const { inp, out, w, b } = this.layers[l];
      const src = this.acts[l], dst = this.acts[l + 1], W = this.w;
      for (let o = 0; o < out; o++) {
        let s = W[b + o];
        const row = w + o * inp;
        for (let i = 0; i < inp; i++) if (src[i] !== 0) s += W[row + i] * src[i];
        dst[o] = l < 3 && s < 0 ? 0 : s;
      }
    }
  }

  /* probability of every cell being the right move (0 for taken cells) */
  predict(board, me) {
    this.forward(board, me);
    const z = this.acts[4], C = this.C;
    let top = -Infinity;
    for (let i = 0; i < C; i++) if (!board[i] && z[i] > top) top = z[i];
    const p = new Array(C).fill(0);
    let sum = 0;
    for (let i = 0; i < C; i++) if (!board[i]) sum += p[i] = Math.exp(z[i] - top);
    return p.map((v) => v / sum);
  }

  /* one SGD step towards the target distribution; returns the loss */
  train(board, me, target, rate) {
    const p = this.predict(board, me), C = this.C;
    let loss = 0;
    let delta = new Float32Array(C);
    for (let i = 0; i < C; i++) if (!board[i]) { delta[i] = p[i] - target[i]; loss -= target[i] * Math.log(p[i] + 1e-9); }
    for (let l = 3; l >= 0; l--) {
      const { inp, out, w, b } = this.layers[l];
      const x = this.acts[l], W = this.w;
      const prev = new Float32Array(inp);
      for (let o = 0; o < out; o++) {
        const d = delta[o];
        if (d === 0) continue;
        const row = w + o * inp, g = rate * d;
        for (let i = 0; i < inp; i++) {
          const wi = W[row + i];
          prev[i] += d * wi;
          W[row + i] = wi - g * x[i];
        }
        W[b + o] -= g;
      }
      if (l > 0) for (let i = 0; i < inp; i++) if (x[i] <= 0) prev[i] = 0; // ReLU
      delta = prev;
    }
    return loss;
  }
}

/* ---------- storage ----------
   Always: this browser (localStorage).
   Also, when available: the learned/ folder through `node server.js`,
   use export to download them. */
const Store = {
  serverOk: null, // null = not checked yet
  onStatus: null, // the terminal sets this to show messages
  say(msg, cls) { this.onStatus?.(msg, cls); },

  read(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } },
  write(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
  },

  /* is `node server.js` running? */
  async detect() {
    if (this.serverOk !== null) return;
    try {
      const r = await fetch("api/status", { cache: "no-store" });
      this.serverOk = r.ok && (r.headers.get("content-type") || "").includes("json");
    } catch { this.serverOk = false; }
  },

  describe() {
    if (this.serverOk) return "saving to: this browser + learned/ folder (node server).";
    return "saving to: this browser. Use export to download files for learned/.";
  },

  push(mode, kind, data) {
    if (!this.serverOk) return;
    fetch("api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, kind, data }),
    }).then((r) => { if (!r.ok) this.say(`server refused ${kind}_${mode}.json (${r.status})`, "warn"); },
            () => this.say("server not reachable any more", "warn"));
  },

  record(mode, net) {
    return { mode, params: net.params, updated: new Date().toISOString(), b64: net.toB64() };
  },

  /* newest of: this browser, learned/weights_<mode>.json, the built-in model */
  async loadWeights(mode, net) {
    await this.detect();
    const found = [];
    const local = this.read(`ttt_w_${mode}`);
    if (local?.b64) found.push({ ...local, from: "this browser" });
    try {
      const r = await fetch(`learned/weights_${mode}.json`, { cache: "no-store" });
      if (r.ok) found.push({ ...(await r.json()), from: "learned/ folder" });
    } catch {}
    found.sort((a, b) => String(b.updated).localeCompare(String(a.updated)));
    for (const f of found) {
      try { net.setB64(f.b64); return f.from; } catch {}
    }
    return "built-in model";
  },

  saveWeights(mode, net) {
    const record = this.record(mode, net);
    if (!this.write(`ttt_w_${mode}`, record)) this.say("this browser's storage is full: the model was not kept here", "warn");
    this.push(mode, "weights", record);
  },

  loadGames(mode) {
    const local = this.read(`ttt_games_${mode}`);
    return Array.isArray(local) ? local : [];
  },

  /* games already committed to learned/ (shared by everyone who opens the page) */
  async remoteGames(mode) {
    try {
      const r = await fetch(`learned/games_${mode}.json`, { cache: "no-store" });
      if (r.ok) { const list = await r.json(); if (Array.isArray(list)) return list; }
    } catch {}
    return [];
  },

  /* one finished game: `all` is the full list kept in this browser */
  addGame(mode, game, all) {
    if (!this.write(`ttt_games_${mode}`, all)) this.say("this browser's storage is full: games were not kept here", "warn");
    this.push(mode, "games", [game]);
  },

  /* download the files to copy into learned/ by hand */
  exportFiles(mode, net, games) {
    const files = {
      [`weights_${mode}.json`]: this.record(mode, net),
      [`games_${mode}.json`]: games,
    };
    for (const [name, data] of Object.entries(files)) {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" }));
      a.download = name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }
  },
};
// top-level const/class are not window properties: expose them for the other scripts
Object.assign(window, { Store, Net, SYM, MODES });

/* ---------- loading the model of a mode ---------- */
const nets = {};
function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error("cannot load " + src));
    document.head.append(s);
  });
}
async function getNet(mode) {
  if (nets[mode]) return nets[mode];
  if (!window.MODEL_DATA?.[mode]) await loadScript(`models/model_${mode}.js`);
  const net = new Net(mode, window.MODEL_DATA[mode]);
  net.source = await Store.loadWeights(mode, net);
  return (nets[mode] = net);
}
