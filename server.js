/* Local server: serves the game and writes what it learns into the learned/ folder.
   Run:  node server.js   then open http://localhost:8080  (no packages needed) */
const http = require("http");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname);
const LEARNED = path.join(ROOT, "learned");
const PORT = Number(process.env.PORT) || 8080;
const MODES = new Set(["3x3", "4x4", "5x5"]);
const KINDS = new Set(["weights", "games"]);
const MAX_BODY_BYTES = 8 * 1024 * 1024;
const MAX_GAMES = 5000;

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".md": "text/plain; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
};

function writeJsonAtomic(filePath, payload) {
  fs.mkdirSync(LEARNED, { recursive: true });
  const tmp = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(payload));
  fs.renameSync(tmp, filePath);
}

function mergeGames(filePath, incoming) {
  const list = Array.isArray(incoming) ? incoming : [incoming];
  let existing = [];
  if (fs.existsSync(filePath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(filePath, "utf8"));
      if (Array.isArray(parsed)) existing = parsed;
    } catch {
      existing = [];
    }
  }
  const merged = existing.concat(list).slice(-MAX_GAMES);
  writeJsonAtomic(filePath, merged);
  return merged.length;
}

http.createServer((req, res) => {
  const url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);

  if (req.method === "GET" && url.pathname === "/api/status") {
    const status = {};
    for (const mode of MODES) {
      status[mode] = {};
      for (const kind of KINDS) {
        const p = path.join(LEARNED, `${kind}_${mode}.json`);
        status[mode][kind] = fs.existsSync(p) ? fs.statSync(p).size : 0;
      }
    }
    res.writeHead(200, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
    return res.end(JSON.stringify(status));
  }

  if (req.method === "POST" && url.pathname === "/api/save") {
    let size = 0;
    let rejected = false;
    const chunks = [];

    req.on("data", (chunk) => {
      if (rejected) return;
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        rejected = true;
        res.writeHead(413, { "Content-Type": "text/plain; charset=utf-8" }).end("payload too large");
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });

    req.on("end", () => {
      if (rejected) return;
      try {
        const raw = Buffer.concat(chunks).toString("utf8");
        const { mode, kind, data } = JSON.parse(raw);
        if (!MODES.has(mode) || !KINDS.has(kind) || data === undefined) {
          throw new Error("invalid payload");
        }
        const file = path.join(LEARNED, `${kind}_${mode}.json`);
        if (kind === "games") {
          const count = mergeGames(file, data);
          res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
          return res.end(JSON.stringify({ ok: true, count }));
        }
        writeJsonAtomic(file, data);
        res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ ok: true }));
      } catch {
        if (!res.headersSent) {
          res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" }).end("bad request");
        }
      }
    });
    return;
  }

  if (req.method !== "GET" && req.method !== "HEAD") {
    return res.writeHead(405).end();
  }

  let rel;
  try {
    rel = decodeURIComponent(url.pathname);
  } catch {
    return res.writeHead(400).end("bad path");
  }
  if (rel.endsWith("/")) rel += "index.html";
  if (rel.includes("\0") || /(?:^|[\\/])(?:node_modules|\.git)(?:[\\/]|$)/.test(rel)) {
    return res.writeHead(403).end("forbidden");
  }

  const file = path.resolve(ROOT, "." + rel);
  const rootPrefix = ROOT.endsWith(path.sep) ? ROOT : ROOT + path.sep;
  if (file !== ROOT && !file.startsWith(rootPrefix)) {
    return res.writeHead(403).end("forbidden");
  }

  fs.readFile(file, (err, body) => {
    if (err) {
      return res.writeHead(err.code === "ENOENT" ? 404 : 500, { "Content-Type": "text/plain; charset=utf-8" })
        .end(err.code === "ENOENT" ? "not found" : "server error");
    }
    const ext = path.extname(file).toLowerCase();
    const isLearned = file.startsWith(LEARNED + path.sep);
    res.writeHead(200, {
      "Content-Type": TYPES[ext] || "application/octet-stream",
      "Cache-Control": isLearned ? "no-store" : "no-cache",
    });
    res.end(req.method === "HEAD" ? undefined : body);
  });
}).listen(PORT, () => {
  console.log(`Tic Tac Toe on http://localhost:${PORT}  (learning is saved in ${LEARNED})`);
});