// Songs listeners asked senti to score: saved songs from a linked Spotify or Apple Music library that aren't on the
// map yet. Only "title|artist" strings are stored, counted across everyone, with no account or listener id, so the
// most-wanted songs can be scored next (offline, with the same lyrics + audio pipeline as the catalogue).
//   score:requests   "title|artist" -> how many listeners asked (sorted set)
// Export: redis ZREVRANGE score:requests 0 -1 WITHSCORES

const URL = process.env.KV_REST_API_URL ?? process.env.UPSTASH_REDIS_REST_URL;
const TOKEN = process.env.KV_REST_API_TOKEN ?? process.env.UPSTASH_REDIS_REST_TOKEN;
const MAX_PER_MINUTE = 6; // requests per IP; each can carry a whole library
const MAX_SONGS = 2000;

const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

async function redis(commands) {
  const r = await fetch(`${URL}/pipeline`, {
    method: "POST",
    headers: { Authorization: `Bearer ${TOKEN}` },
    body: JSON.stringify(commands),
  });
  if (!r.ok) throw new Error(`redis ${r.status}`);
  return (await r.json()).map((x) => x.result);
}

export async function POST(request) {
  if (!URL || !TOKEN) return json({ error: "no database" }, 503);
  let body;
  try {
    body = await request.json();
  } catch {
    return json({ error: "bad json" }, 400);
  }
  const songs = Array.isArray(body?.songs) ? body.songs : null;
  if (!songs || songs.length < 1 || songs.length > MAX_SONGS) return json({ error: "bad songs" }, 400);
  const clean = [...new Set(songs
    .filter((s) => typeof s === "string" && s.length <= 300 && s.split("|").length === 2 && s.split("|").every((x) => x.trim()))
    .map((s) => s.trim().toLowerCase()))];
  if (!clean.length) return json({ error: "bad songs" }, 400);
  const ip = (request.headers.get("x-forwarded-for") ?? "unknown").split(",")[0].trim();
  const minute = Math.floor(Date.now() / 60000);
  const [count] = await redis([["INCR", `sr:rl:${ip}:${minute}`], ["EXPIRE", `sr:rl:${ip}:${minute}`, 120]]);
  if (count > MAX_PER_MINUTE) return json({ error: "slow down" }, 429);
  for (let i = 0; i < clean.length; i += 500) {
    await redis(clean.slice(i, i + 500).map((s) => ["ZINCRBY", "score:requests", 1, s]));
  }
  return json({ ok: true, queued: clean.length });
}
