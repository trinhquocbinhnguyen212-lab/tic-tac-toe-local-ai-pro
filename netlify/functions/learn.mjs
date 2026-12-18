import { getStore } from "@netlify/blobs";

const LINES = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8],
  [0, 3, 6], [1, 4, 7], [2, 5, 8],
  [0, 4, 8], [2, 4, 6],
];

const MAX_GAMES = 5000;
const KEY_RE = /^([0-8]{5,9})_[0-9a-fA-F-]+$/;

function validGame(moves) {
  if (!Array.isArray(moves) || moves.length < 5 || moves.length > 9) return false;
  const b = Array(9).fill(null);
  for (let n = 0; n < moves.length; n++) {
    const c = moves[n];
    if (!Number.isInteger(c) || c < 0 || c > 8 || b[c]) return false;
    b[c] = n % 2 ? "B" : "H";
    const won = LINES.some((l) => l.every((i) => b[i] === b[c]));
    if (won) return n === moves.length - 1;
  }
  return moves.length === 9;
}

function parseKeyMoves(key) {
  const m = KEY_RE.exec(key);
  if (!m) return null;
  const moves = m[1].split("").map(Number);
  return validGame(moves) ? moves : null;
}

export default async (req) => {
  if (req.method !== "GET" && req.method !== "POST") {
    return new Response("Method Not Allowed", { status: 405 });
  }

  const store = getStore("ttt-games");

  if (req.method === "POST") {
    let payload;
    try {
      payload = await req.json();
    } catch {
      return new Response("Invalid JSON", { status: 400 });
    }
    const moves = payload?.moves;
    if (!validGame(moves)) {
      return new Response("Invalid game", { status: 400 });
    }
    const key = `${moves.join("")}_${crypto.randomUUID()}`;
    await store.set(key, "1", {
      metadata: { ts: Date.now(), len: moves.length },
    });
    return new Response("ok", {
      status: 200,
      headers: { "Cache-Control": "no-store" },
    });
  }

  const { blobs } = await store.list();
  const games = [];
  for (const blob of blobs) {
    const moves = parseKeyMoves(blob.key);
    if (moves) games.push(moves);
    if (games.length >= MAX_GAMES) break;
  }

  return Response.json(
    { games, total: games.length },
    { headers: { "Cache-Control": "public, max-age=15" } }
  );
};