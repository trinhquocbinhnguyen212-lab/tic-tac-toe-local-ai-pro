/* Corner terminal: shows the model's numbers for each move and runs self-training.
   Loaded after script.js: uses its board, winnerOf(), emptyCells(), solve(), N, K, C and mode. */
window.TERM = (() => {
  const OPEN_KEY = "ttt_term_open";
  const el = (id) => document.getElementById(id);
  const panel = el("terminal"), output = el("termLog"), opener = el("termOpen");
  const trainBtn = el("termTrain"), titleEl = el("termTitle");
  const PLAYOUTS = 200;

  let model = null;
  let activeMode = "3x3";
  let training = false;
  let round = 0;

  function log(text, cls = "") {
    const follow = output.scrollHeight - output.scrollTop - output.clientHeight < 24;
    const line = document.createElement("div");
    line.className = cls;
    if (text instanceof Node) line.append(text);
    else line.textContent = text;
    output.append(line);
    while (output.childElementCount > 200) output.firstChild.remove();
    if (follow) output.scrollTop = output.scrollHeight;
  }

  function setOpen(open) {
    const changed = panel.hidden === open;
    document.body.classList.toggle("with-terminal", open);
    opener.setAttribute("aria-expanded", String(open));
    panel.hidden = !open;
    opener.hidden = open;
    output.scrollTop = output.scrollHeight;
    if (changed) {
      const target = open ? el("termClose") : opener;
      target.focus({ preventScroll: true });
      if (matchMedia("(max-width: 900px), (orientation: landscape) and (max-height: 550px)").matches)
        (open ? panel : document.querySelector("main")).scrollIntoView({ block: "center" });
    }
    try { localStorage.setItem(OPEN_KEY, open ? "1" : ""); } catch {}
  }

  const save = () => model && Store.saveWeights(activeMode, model);
  const uniform = (best, cellCount = C) =>
    Array.from({ length: cellCount }, (_, i) => (best.includes(i) ? 1 / best.length : 0));
  const argmax = (p, allowed) => allowed.reduce((a, i) => (p[i] > p[a] ? i : a), allowed[0]);

  function augment(b, t, size = N) {
    const syms = typeof SYM === "function" ? SYM(size) : fallbackSym(size);
    const perm = syms[Math.floor(Math.random() * syms.length)];
    return { b: perm.map((i) => b[i]), t: perm.map((i) => t[i]) };
  }

  const study = (s, rate, size = N) => {
    const a = augment(s.board, s.target, size);
    return model.train(a.b, s.me, a.t, rate);
  };

  const agrees = (s) => {
    const empt = emptyCells(s.board);
    if (!empt.length) return true;
    const pick = argmax(model.predict(s.board, s.me), empt);
    return s.target[pick] >= 0.5 * Math.max(...s.target);
  };

  /* ---------- 3x3: exact answers from the solver ---------- */
  let lessons = null;
  function answerKey() {
    if (lessons) return lessons;
    lessons = new Map();
    const b = Array(9).fill(null);
    (function walk(me, opp) {
      const id = boardString(b) + me;
      if (lessons.has(id) || winnerOf(b)) return;
      const empt = emptyCells(b);
      if (!empt.length) return;
      const values = empt.map((i) => {
        b[i] = me;
        const r = winnerOf(b);
        const v = r ? (r.sym === "draw" ? 0 : emptyCells(b).length + 1) : -solve(b, opp, me);
        b[i] = null;
        return { i, v };
      });
      const top = Math.max(...values.map((m) => m.v));
      const best = values.filter((m) => m.v === top).map((m) => m.i);
      lessons.set(id, { board: [...b], me, best, target: uniform(best, 9) });
      for (const { i } of values) {
        b[i] = me;
        walk(opp, me);
        b[i] = null;
      }
    })("X", "O");
    return lessons;
  }

  const isRight3 = ({ board: b, me, best }) => {
    const p = model.predict(b, me);
    const top = Math.max(...p);
    return p.every((v, i) => v < top * 0.5 || best.includes(i));
  };

  function selfPlayGame3() {
    const b = Array(9).fill(null);
    const seen = [];
    let me = "X";
    while (!winnerOf(b)) {
      const lesson = answerKey().get(boardString(b) + me);
      if (lesson) seen.push(lesson);
      const e = emptyCells(b);
      const i = Math.random() < 0.3 ? e[Math.floor(Math.random() * e.length)] : argmax(model.predict(b, me), e);
      b[i] = me;
      me = me === "X" ? "O" : "X";
    }
    return seen;
  }

  function trainRound3() {
    const all = [...answerKey().values()];
    const wrong = all.filter((s) => !isRight3(s));
    const accuracy = (100 * (all.length - wrong.length)) / all.length;
    if (!wrong.length) {
      log(`100% correct on ${all.length} positions. Training done.`, "ok");
      return stop();
    }
    const batch = [...wrong];
    for (let g = 0; g < 80; g++) batch.push(...selfPlayGame3());
    batch.sort(() => Math.random() - 0.5);
    let at = 0, loss = 0;
    (function slice() {
      if (!training || activeMode !== "3x3") return;
      const end = Math.min(at + 100, batch.length);
      for (; at < end; at++) loss += study(batch[at], 0.02, 3);
      if (at < batch.length) return setTimeout(slice, 0);
      log(`round ${++round} | correct ${accuracy.toFixed(1)}% | loss ${(loss / batch.length).toFixed(3)}`);
      if (round % 5 === 0) save();
      setTimeout(() => training && trainRound3(), 0);
    })();
  }

  /* ---------- 4x4 / 5x5: MCTS teacher ---------- */
  function selfPlayGameBig() {
    const b = Array(C).fill(null);
    const out = [];
    let me = "X";
    while (!winnerOf(b)) {
      const target = typeof Teacher !== "undefined"
        ? Teacher.policy(b, me, PLAYOUTS, N, K)
        : uniform(emptyCells(b), C);
      out.push({ board: [...b], me, target });
      const e = emptyCells(b);
      const i = Math.random() < 0.25 ? e[Math.floor(Math.random() * e.length)] : argmax(model.predict(b, me), e);
      b[i] = me;
      me = me === "X" ? "O" : "X";
    }
    return out;
  }

  function trainRoundBig() {
    if (!training || activeMode === "3x3") return;
    const batch = [];
    for (let g = 0; g < 4; g++) batch.push(...selfPlayGameBig());
    if (!batch.length) return setTimeout(trainRoundBig, 0);
    const agree = (100 * batch.filter(agrees).length) / batch.length;
    let loss = 0;
    batch.sort(() => Math.random() - 0.5).forEach((s) => (loss += study(s, 0.01, N)));
    log(`round ${++round} | ${batch.length} positions | agrees with teacher ${agree.toFixed(0)}% | loss ${(loss / batch.length).toFixed(3)}`);
    if (round % 10 === 0) save();
    setTimeout(trainRoundBig, 0);
  }

  function stop() {
    training = false;
    trainBtn.textContent = "Train";
    save();
  }

  function think(b, sym, chosen, why) {
    if (!model) return;
    const p = model.predict(b, sym);
    const ranked = emptyCells(b).sort((x, y) => p[y] - p[x]).slice(0, 4);
    log(`> bot (${sym}) to move`, "head");
    ranked.forEach((i) => {
      const pct = Math.round((p[i] || 0) * 100);
      const bar = document.createElement("progress");
      bar.max = 100;
      bar.value = pct;
      bar.setAttribute("aria-label", "Cell " + (i + 1));
      const row = document.createDocumentFragment();
      row.append("Cell " + String(i + 1).padStart(2, "0") + " ", bar, pct + "%");
      log(row, "move-score");
    });
    log(`  pick cell ${chosen + 1}: ${why}`, "ok");
  }

  function learnFrom(snapshotOrMoves) {
    if (!model) return;
    const snap = Array.isArray(snapshotOrMoves)
      ? { mode, N, K, C, humanSym, botSym, moves: [...snapshotOrMoves] }
      : { ...snapshotOrMoves, moves: [...snapshotOrMoves.moves] };

    setTimeout(() => {
      if (snap.mode !== activeMode) return;
      const b = Array(snap.C).fill(null);
      const samples = [];
      snap.moves.forEach((cell, n) => {
        const me = n % 2 === 0 ? snap.humanSym : snap.botSym;
        if (snap.mode === "3x3") {
          const as = (c) => (!c ? null : c === snap.humanSym ? "X" : "O");
          const lesson = answerKey().get(boardString(b.map(as)) + as(me));
          if (lesson) samples.push(lesson);
        } else {
          const target = typeof Teacher !== "undefined"
            ? Teacher.policy(b, me, 120, snap.N, snap.K)
            : uniform(emptyCells(b), snap.C);
          samples.push({ board: [...b], me, target });
        }
        b[cell] = me;
      });
      let fixed = 0;
      for (const s of samples) {
        const before = snap.mode === "3x3" ? isRight3(s) : agrees(s);
        for (let k = 0; k < 3; k++) study(s, 0.01, snap.N);
        if (!before && (snap.mode === "3x3" ? isRight3(s) : agrees(s))) fixed++;
      }
      save();
      log(`learned from your game: ${samples.length} positions, ${fixed} mistakes fixed`, "head");
    }, 50);
  }

  function onMode(m, net) {
    stop();
    activeMode = m;
    model = net;
    round = 0;
    const params = typeof net?.params === "number" ? net.params.toLocaleString("en-US") : "?";
    const source = net?.source || "local";
    titleEl.textContent = `${m} · ${params} params`;
    log(`${m} model ready: ${params} parameters, weights from ${source}.`, "head");
    log(Store.describe(), Store.serverOk ? "ok" : "warn");
  }

  trainBtn.addEventListener("click", () => {
    if (!model) return;
    if (training) return stop();
    training = true;
    trainBtn.textContent = "Stop";
    log(activeMode === "3x3" ? "training on the solver's answers..." : "self-play, graded by tree search...", "head");
    setTimeout(activeMode === "3x3" ? trainRound3 : trainRoundBig, 50);
  });

  el("termReset").addEventListener("click", () => {
    if (!model) return;
    stop();
    model.randomize?.();
    round = 0;
    save();
    log(`${activeMode} model wiped. Press train to watch it learn from zero.`, "warn");
  });

  el("termRestore").addEventListener("click", () => {
    if (!model) return;
    stop();
    model.restore?.();
    save();
    log(`original pre-trained ${activeMode} model restored.`, "ok");
  });

  el("termExport").addEventListener("click", () => {
    if (!model) return;
    Store.exportFiles(activeMode, model, myGames);
    log(`exported weights_${activeMode}.json and games_${activeMode}.json. Put them in the learned/ folder.`, "head");
  });

  el("termClose").addEventListener("click", () => setOpen(false));
  opener.addEventListener("click", () => setOpen(true));

  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !panel.hidden && !document.querySelector("dialog[open]")) setOpen(false);
  });
  Store.onStatus = log;

  let open = false;
  try { open = !!localStorage.getItem(OPEN_KEY); } catch {}
  setOpen(open);

  return { log, think, learnFrom, onMode };
})();