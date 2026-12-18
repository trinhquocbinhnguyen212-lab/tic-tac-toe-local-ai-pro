/* Monte-Carlo tree search, used as the "teacher" when NxN train themselves.
   Teacher.policy(cells, me, playouts, n, k, opts?) -> how often each cell was chosen (sums to 1). */
const Teacher = (() => {
  const cache = Object.create(null);

  function lineSet(n, k) {
    const key = n + "x" + k;
    if (cache[key]) return cache[key];
    const out = [];
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
          const er = r + dr * (k - 1), ec = c + dc * (k - 1);
          if (er < 0 || er >= n || ec < 0 || ec >= n) continue;
          for (let j = 0; j < k; j++) out.push((r + dr * j) * n + (c + dc * j));
        }
      }
    }
    return (cache[key] = { lines: Int16Array.from(out), count: out.length / k });
  }

  function makeRng(seed) {
    if (seed == null) return () => Math.random();
    let a = seed >>> 0;
    return () => {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function policy(cells, me, playouts, n, k, opts = {}) {
    const C = n * n;
    const { lines, count } = lineSet(n, k);
    const cPuct = opts.cPuct ?? 1.4;
    const dirEps = opts.dirichletEps ?? 0;
    const rand = makeRng(opts.seed);

    const root = new Int8Array(C);
    for (let i = 0; i < C; i++) {
      const v = cells[i];
      root[i] = !v ? 0 : v === me ? 1 : 2;
    }

    const winner = (b) => {
      for (let l = 0; l < count; l++) {
        const base = l * k;
        const p = b[lines[base]];
        if (!p) continue;
        let j = 1;
        while (j < k && b[lines[base + j]] === p) j++;
        if (j === k) return p;
      }
      return 0;
    };

    const winMove = (b, p) => {
      for (let l = 0; l < count; l++) {
        const base = l * k;
        let mine = 0, empty = -1, bad = false;
        for (let j = 0; j < k; j++) {
          const idx = lines[base + j];
          const v = b[idx];
          if (v === p) mine++;
          else if (v === 0) empty = idx;
          else { bad = true; break; }
        }
        if (!bad && mine === k - 1 && empty >= 0) return empty;
      }
      return -1;
    };

    const full = (b) => {
      for (let i = 0; i < C; i++) if (!b[i]) return false;
      return true;
    };

    const empties = new Int16Array(C);
    const rollout = (b, turn) => {
      for (;;) {
        const w = winner(b);
        if (w) return w;
        if (full(b)) return 0;
        let m = winMove(b, turn);
        if (m < 0) m = winMove(b, 3 - turn);
        if (m < 0) {
          let cnt = 0;
          for (let i = 0; i < C; i++) if (!b[i]) empties[cnt++] = i;
          if (cnt === 0) return 0;
          m = empties[(rand() * cnt) | 0];
        }
        b[m] = turn;
        turn = 3 - turn;
      }
    };

    const size = Math.max(2, playouts + 2);
    const parent = new Int32Array(size);
    const move = new Int16Array(size);
    const player = new Int8Array(size);
    const visits = new Int32Array(size);
    const wins = new Float64Array(size);
    const child = new Int32Array(size * C).fill(-1);
    const untried = new Int16Array(size * C);
    const nun = new Int16Array(size);
    let used = 0;

    const newNode = (par, mv, pl, b) => {
      const id = used++;
      parent[id] = par;
      move[id] = mv;
      player[id] = pl;
      let nEmpty = 0;
      const off = id * C;
      for (let i = 0; i < C; i++) if (!b[i]) untried[off + nEmpty++] = i;
      nun[id] = nEmpty;
      return id;
    };

    newNode(-1, -1, 2, root);

    const b = new Int8Array(C);
    for (let it = 0; it < playouts; it++) {
      b.set(root);
      let cur = 0, t = 1, w = 0;
      for (;;) {
        w = winner(b);
        if (w || full(b)) break;
        const off = cur * C;
        if (nun[cur] > 0) {
          const pick = (rand() * nun[cur]) | 0;
          const m = untried[off + pick];
          untried[off + pick] = untried[off + (--nun[cur])];
          b[m] = t;
          const ch = newNode(cur, m, t, b);
          child[off + m] = ch;
          cur = ch;
          t = 3 - t;
          w = winner(b);
          if (!w && !full(b)) w = rollout(b, t);
          break;
        }
        let best = -Infinity, bc = -1;
        const lp = Math.log(visits[cur] + 1);
        for (let i = 0; i < C; i++) {
          const ch = child[off + i];
          if (ch < 0) continue;
          let prior = 0;
          if (cur === 0 && dirEps > 0) {
            const noise = -Math.log(Math.max(rand(), 1e-12));
            prior = (dirEps * noise) / Math.sqrt(visits[ch] + 1);
          }
          const s = wins[ch] / visits[ch] + cPuct * Math.sqrt(lp / visits[ch]) + prior;
          if (s > best) { best = s; bc = ch; }
        }
        if (bc < 0) break;
        cur = bc;
        b[move[cur]] = t;
        t = 3 - t;
      }
      for (let x = cur; x >= 0; x = parent[x]) {
        visits[x]++;
        if (w === 0) wins[x] += 0.5;
        else if (w === player[x]) wins[x] += 1;
      }
    }

    const out = new Array(C).fill(0);
    let total = 0;
    for (let i = 0; i < C; i++) {
      const ch = child[i];
      if (ch >= 0) total += out[i] = visits[ch];
    }
    return total ? out.map((v) => v / total) : out;
  }

  return { policy };
})();