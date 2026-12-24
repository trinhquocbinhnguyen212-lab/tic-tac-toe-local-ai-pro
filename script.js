/* Tic Tac Toe 3x3 / 4x4 / 5x5 against local AI models (model.js, one model per mode) */

const LEVEL_NAMES = ["Rookie", "Casual", "Chill", "Sharp", "Cunning", "Expert", "Master"];

const FALLBACK_MODES = {
  "3x3": { n: 3, k: 3 },
  "4x4": { n: 4, k: 4 },
  "5x5": { n: 5, k: 5 },
};

function fallbackSym(n) {
  const out = [];
  for (let rot = 0; rot < 4; rot++) {
    const p = [];
    const flip = [];
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        let rr = r, cc = c;
        for (let k = 0; k < rot; k++) [rr, cc] = [cc, n - 1 - rr];
        p.push(rr * n + cc);
        flip.push(rr * n + (n - 1 - cc));
      }
    }
    out.push(p, flip);
  }
  return out;
}

const MODE_CFG = typeof MODES !== "undefined" ? MODES : FALLBACK_MODES;
const symFn = typeof SYM === "function" ? SYM : fallbackSym;

/* ---------- state ---------- */
let mode = "3x3";
let N = 3, K = 3, C = 9;
let LINES = [];
let SYMMETRIES = [];
let net = null;
let modelReady = false;
let modeToken = 0;
let board = Array(9).fill(null);
let humanSym = "X";
let botSym = "O";
let humanTurn = true;
let gameOver = false;
let busy = false;
let level = 4;
let lastBotMoveAt = 0;
const allScores = {};
let scores = { you: 0, draw: 0, bot: 0 };
/* solo = two people on the same screen, X and O take turns, no bot and no learning */
let solo = false;
let soloTurn = "X";
const soloScores = { you: 0, draw: 0, bot: 0 };
let winCells = [];
let gameId = 0;
let history = [];
let cells = [];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* ---------- elements ---------- */
const $ = (id) => document.getElementById(id);
const boardEl = $("board");
const statusEl = $("status");
const overlay = $("overlay");
const overlayTitle = $("overlayTitle");
const overlaySub = $("overlaySub");
const levelNameEl = $("levelName");

/* ---------- helpers ---------- */
function buildLines(n, k) {
  const out = [];
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
        const er = r + dr * (k - 1), ec = c + dc * (k - 1);
        if (er < 0 || er >= n || ec < 0 || ec >= n) continue;
        out.push(Array.from({ length: k }, (_, j) => (r + dr * j) * n + (c + dc * j)));
      }
    }
  }
  return out;
}

function winnerOf(b) {
  for (const line of LINES) {
    const first = b[line[0]];
    if (first && line.every((i) => b[i] === first)) return { sym: first, line };
  }
  return b.every(Boolean) ? { sym: "draw" } : null;
}

function boardString(b) {
  return b.map((c) => c || ".").join("");
}

function setCell(i, sym) {
  board[i] = sym;
  history.push(i);
  const el = cells[i];
  el.textContent = sym;
  el.disabled = true;
  el.setAttribute("aria-label", "Cell " + (i + 1) + ", " + sym);
  tone(sym === "X" ? 490 : 345);
  el.classList.add(sym === "X" ? "x" : "o", "pop");
}

function updateStatus(html) {
  statusEl.innerHTML = html;
}

const readyText = () => {
  const symbol = solo ? soloTurn : humanSym;
  return '<i class="mark ' + symbol.toLowerCase() + '"></i>' + (solo ? symbol + "’s turn" : "Your turn");
};

function buildBoard() {
  boardEl.innerHTML = "";
  boardEl.dataset.n = N;
  boardEl.style.setProperty("--n", N);
  cells = [];
  for (let i = 0; i < C; i++) {
    const btn = document.createElement("button");
    btn.className = "cell";
    btn.setAttribute("aria-label", "Cell " + (i + 1));
    btn.addEventListener("click", () => onCellClick(i));
    boardEl.append(btn);
    cells.push(btn);
  }
}

/* ---------- game flow ---------- */
function newGame() {
  gameId++;
  history = [];
  board = Array(C).fill(null);
  winCells = [];
  gameOver = false;
  busy = false;
  humanTurn = true;
  soloTurn = "X";
  cells.forEach((el, i) => {
    el.setAttribute("aria-label", "Cell " + (i + 1));
    el.textContent = "";
    el.disabled = false;
    el.classList.remove("x", "o", "win", "pop");
  });
  overlay.hidden = true;
  boardEl.classList.remove("locked");
  const left = solo ? "X" : humanSym;
  $("player").className = "mark " + left.toLowerCase();
  $("rival").className = "mark " + (left === "X" ? "o" : "x");
  $("summary").textContent = mode.replace("x", "×") + " · " + (solo ? "2 players" : LEVEL_NAMES[level - 1]);
  updateStatus(readyText());
}

function onCellClick(i) {
  if ((!modelReady && !solo) || gameOver || busy || board[i] || !humanTurn) return;
  if (solo) {
    setCell(i, soloTurn);
    const r = winnerOf(board);
    if (r) return endSolo(r);
    soloTurn = soloTurn === "X" ? "O" : "X";
    return updateStatus(readyText());
  }
  humanTurn = false;
  setCell(i, humanSym);
  const res = winnerOf(board);
  if (res) return endGame(res);
  boardEl.classList.add("locked");
  updateStatus(`<span class="thinking">Bot is thinking…</span>`);
  const id = gameId;
  botMove()
    .then((move) => {
      if (id !== gameId) return;
      if (move != null && board[move] == null) setCell(move, botSym);
      const res = winnerOf(board);
      if (res) return endGame(res);
      humanTurn = true;
      boardEl.classList.remove("locked");
      updateStatus(readyText());
    })
    .catch(() => {
      if (id !== gameId) return;
      humanTurn = true;
      boardEl.classList.remove("locked");
      updateStatus(`Your move.`);
    });
}

function endSolo(res) {
  gameOver = true;
  if (res.sym === "draw") {
    scores.draw++;
    showOverlay("It's a draw!", "Nobody wins this round.", "draw");
  } else {
    if (res.sym === "X") scores.you++; else scores.bot++;
    winCells = res.line || [];
    cells.forEach((el, i) => el.classList.toggle("win", winCells.includes(i)));
    showOverlay(`${res.sym} wins! 🎉`, "Nice game.", "win");
  }
  renderScores();
}

function endGame(res) {
  gameOver = true;
  const snapshot = {
    mode,
    N,
    K,
    C,
    humanSym,
    botSym,
    moves: [...history],
  };
  learnGame(snapshot);
  window.TERM?.learnFrom(snapshot);
  boardEl.classList.remove("locked");
  if (res.sym === "draw") {
    scores.draw++;
    showOverlay("It's a draw!", "No one wins this round.", "draw");
  } else if (res.sym === humanSym) {
    scores.you++;
    winCells = res.line;
    res.line.forEach((i) => cells[i].classList.add("win"));
    showOverlay("You win! 🎉", `Bot level ${level} couldn't stop you.`, "win");
  } else {
    scores.bot++;
    winCells = res.line;
    res.line.forEach((i) => cells[i].classList.add("win"));
    showOverlay("Bot wins", `Level ${level} · ${LEVEL_NAMES[level - 1]} gets you this time.`, "lose");
  }
  renderScores();
}

function showOverlay(title, sub, cls) {
  overlayTitle.textContent = title;
  overlaySub.textContent = sub;
  overlayTitle.className = "overlay-title " + cls;
  overlay.hidden = false;
  updateStatus("Round over");
  $("againBtn").focus({preventScroll:true});
}

function renderScores() {
  $("scoreHuman").textContent = scores.you;
  $("scoreDraw").textContent = scores.draw;
  $("scoreBot").textContent = scores.bot;
}

/* ---------- bot helpers ---------- */
function emptyCells(b) {
  const out = [];
  for (let i = 0; i < b.length; i++) if (!b[i]) out.push(i);
  return out;
}

function findWinMove(b, sym) {
  for (const i of emptyCells(b)) {
    b[i] = sym;
    const r = winnerOf(b);
    b[i] = null;
    if (r && r.sym === sym) return i;
  }
  return null;
}

const memo = new Map();
function solve(b, me, opp) {
  const terminal = winnerOf(b);
  if (terminal) return terminal.sym === "draw" ? 0 : -(emptyCells(b).length + 1);
  const key = boardString(b) + me;
  if (memo.has(key)) return memo.get(key);
  let best = -Infinity;
  for (const i of emptyCells(b)) {
    b[i] = me;
    const r = winnerOf(b);
    const v = r ? (r.sym === "draw" ? 0 : emptyCells(b).length + 1) : -solve(b, opp, me);
    b[i] = null;
    if (v > best) best = v;
  }
  memo.set(key, best);
  return best;
}

/* ---------- learning your habits (3x3 only) ---------- */
let myGames = [];
let myStats = new Map();
let sharedStats = new Map();

function canon(b, cell, syms = SYMMETRIES, hSym = humanSym) {
  let best = null;
  for (const t of syms) {
    const key = t.map((i) => (!b[i] ? "." : b[i] === hSym ? "H" : "B")).join("");
    const c = t.indexOf(cell);
    if (!best || key < best.key || (key === best.key && c < best.cell)) best = { key, cell: c };
  }
  return best;
}

function countGame(stats, moves, cellCount = C, hSym = humanSym, bSym = botSym, syms = SYMMETRIES) {
  const b = Array(cellCount).fill(null);
  moves.forEach((cell, n) => {
    const sym = n % 2 === 0 ? hSym : bSym;
    if (n % 2 === 0) {
      const { key, cell: c } = canon(b, cell, syms, hSym);
      const counts = stats.get(key) || Array(cellCount).fill(0);
      counts[c]++;
      stats.set(key, counts);
    }
    b[cell] = sym;
  });
}

function statsFrom(games, cellCount = C, hSym = humanSym, bSym = botSym, syms = SYMMETRIES) {
  const stats = new Map();
  games.forEach((g) => countGame(stats, g, cellCount, hSym, bSym, syms));
  return stats;
}

function replyOdds(replies) {
  const weights = replies.map((j) => {
    const { key, cell } = canon(board, j);
    return 0.5 + 3 * (myStats.get(key)?.[cell] || 0) + (sharedStats.get(key)?.[cell] || 0);
  });
  const total = weights.reduce((a, w) => a + w, 0);
  return weights.map((w) => w / total);
}

function learnGame(snapshot) {
  const game = snapshot.moves;
  if (snapshot.mode === mode) {
    myGames.push(game);
    myGames = myGames.slice(-2000);
    Store.addGame(snapshot.mode, game, myGames);
  }
  if (snapshot.mode !== "3x3") return;
  countGame(myStats, game, snapshot.C, snapshot.humanSym, snapshot.botSym, symFn(snapshot.N));
}

async function loadHabits(targetMode = mode) {
  myGames = Store.loadGames(targetMode).slice(-2000);
  if (targetMode !== "3x3") return;
  myStats = statsFrom(myGames, C, humanSym, botSym, SYMMETRIES);
  // games committed to learned/ are shared by everyone who opens the page
  const shared = await Store.remoteGames(targetMode);
  if (targetMode === mode) sharedStats = statsFrom(shared, C, humanSym, botSym, SYMMETRIES);
}

function trapScore(i) {
  board[i] = botSym;
  const replies = emptyCells(board);
  let risk = 0;
  if (!winnerOf(board) && replies.length) {
    const odds = replyOdds(replies);
    replies.forEach((j, n) => {
      board[j] = humanSym;
      if (!winnerOf(board) && solve(board, botSym, humanSym) > 0) risk += odds[n];
      board[j] = null;
    });
  }
  board[i] = null;
  return risk;
}

/* ---------- the bot ---------- */
const SMARTNESS = [0, 0.2, 0.4, 0.6, 0.75, 0.9, 1];

function localMove(lvl) {
  const empt = emptyCells(board);
  if (!empt.length) return null;
  const pick = (a) => a[Math.floor(Math.random() * a.length)];

  const say = (i, why) => {
    window.TERM?.think(board, botSym, i, why);
    return i;
  };

  const myWin = findWinMove(board, botSym);
  if (lvl >= 4 && myWin !== null) return say(myWin, "winning move");
  const mustBlock = findWinMove(board, humanSym);
  if (lvl >= 6 && mustBlock !== null) return say(mustBlock, "blocks your winning move");
  if (Math.random() >= SMARTNESS[lvl - 1]) return say(pick(empt), `random (level ${lvl} mistake)`);
  if (!net?.predict) return say(pick(empt), "fallback random (no model)");

  const p = net.predict(board, botSym);
  const top = Math.max(...empt.map((i) => p[i]));

  if (mode !== "3x3") {
    const good = empt.filter((i) => p[i] >= top * 0.7);
    const pool = good.length ? good : empt;
    return say(pick(pool), pool.length > 1 ? "one of the model's best moves" : "model's top move");
  }

  const good = empt.filter((i) => p[i] >= top * 0.5);
  const pool = good.length ? good : empt;
  const scored = pool.map((i) => ({ i, t: trapScore(i) }));
  const bestT = Math.max(...scored.map((m) => m.t));
  const choice = pick(scored.filter((m) => m.t === bestT)).i;
  return say(choice, pool.length > 1 ? `trap chance ${Math.round(bestT * 100)}%` : "model's top move");
}

async function botMove() {
  const wait = 1000 - (Date.now() - lastBotMoveAt);
  if (wait > 0) await sleep(wait);
  const move = localMove(level);
  lastBotMoveAt = Date.now();
  return move;
}

/* ---------- modes ---------- */
async function setMode(m) {
  const cfg = MODE_CFG[m] || FALLBACK_MODES["3x3"];
  const token = ++modeToken;
  mode = m;
  N = cfg.n;
  K = cfg.k;
  C = N * N;
  LINES = buildLines(N, K);
  SYMMETRIES = symFn(N);
  scores = solo ? soloScores : (allScores[m] ||= { you: 0, draw: 0, bot: 0 });
  document.querySelectorAll(".mode-pill").forEach((p) => p.classList.toggle("active", p.dataset.mode === m));
  modelReady = false;
  buildBoard();
  renderScores();
  newGame();
  if (!solo) updateStatus(`<span class="thinking">Loading the ${m} model…</span>`);
  try {
    if (typeof getNet !== "function") throw new Error("getNet is not defined");
    const loaded = await getNet(m);
    if (token !== modeToken) return;
    await loadHabits(m);
    if (token !== modeToken) return;
    net = loaded;
  } catch (e) {
    if (token === modeToken) updateStatus(`Could not load the ${m} model: ${e.message}`);
    return;
  }
  modelReady = true;
  window.TERM?.onMode(m, net);
  if (!solo) newGame();
}

/* ---------- events ---------- */
$("againBtn").addEventListener("click", newGame);
$("newGameBtn").addEventListener("click", newGame);

document.querySelectorAll(".mode-pill").forEach((p) => {
  p.addEventListener("click", () => p.dataset.mode !== mode && setMode(p.dataset.mode));
});

document.querySelectorAll(".level-pill").forEach((p) => {
  p.addEventListener("click", () => {
    level = +p.dataset.level;
    selectLevel();
    newGame();
  });
});

function selectLevel() {
  document.querySelectorAll(".level-pill").forEach((p) =>
    p.classList.toggle("active", +p.dataset.level === level)
  );
  levelNameEl.textContent = LEVEL_NAMES[level - 1];
}

$("asOToggle").addEventListener("change", (e) => {
  const asO = e.target.checked;
  [humanSym, botSym] = asO ? ["O", "X"] : ["X", "O"];
  $("asSymbol").textContent = humanSym;
  newGame();
});

$("soloToggle").addEventListener("change", (e) => {
  solo = e.target.checked;
  document.body.classList.toggle("solo", solo);
  scores = solo ? soloScores : (allScores[mode] ||= { you: 0, draw: 0, bot: 0 });
  const labels = document.querySelectorAll(".score-label");
  labels[0].textContent = solo ? "P1" : "You";
  labels[2].textContent = solo ? "P2" : "Bot";
  renderScores();
  newGame();
});

const settings = document.querySelector("dialog");
$("settingsBtn").onclick = () => settings.showModal();
settings.onclick = e => {
  const box = settings.getBoundingClientRect();
  if (e.target === settings && (e.clientX < box.left || e.clientX > box.right ||
      e.clientY < box.top || e.clientY > box.bottom)) settings.close();
};
let audio;
function tone(hz) {
  if ($("sound").ariaPressed !== "true" || !window.AudioContext) return;
  try {
    audio ||= new AudioContext();
    const osc = audio.createOscillator(), gain = audio.createGain(), t = audio.currentTime;
    osc.frequency.setValueAtTime(hz, t);
    osc.frequency.exponentialRampToValueAtTime(hz * 1.5, t + .09);
    gain.gain.setValueAtTime(.075, t);
    gain.gain.exponentialRampToValueAtTime(.001, t + .15);
    osc.connect(gain).connect(audio.destination);
    osc.start(); osc.stop(t + .16);
  } catch {}
}
$("sound").onclick = e => {
  const button = e.currentTarget;
  button.ariaPressed = String(button.ariaPressed !== "true");
  tone(600);
};

/* ---------- init ---------- */
selectLevel();
window.addEventListener("load", () => setMode(mode));
// Reuse the same controls so switching themes never restarts a round.
const themePicker = $("theme");
function applyTheme(theme) {
  if (!["classic", "pixel", "comic"].includes(theme)) theme = "comic";
  themePicker.value = theme;
  document.body.dataset.theme = theme;
  if (theme === "classic") $("classicOptions").append($("boardOptions"));
  else $("asOLabel").before($("boardOptions"));
}
let initialTheme;
try { initialTheme = localStorage.getItem("ttt_theme"); } catch {}
applyTheme(initialTheme);
themePicker.addEventListener("change", () => {
  applyTheme(themePicker.value);
  try { localStorage.setItem("ttt_theme", themePicker.value); } catch {}
});
