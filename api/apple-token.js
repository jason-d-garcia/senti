// Apple Music developer token for MusicKit on the web: an ES256 JWT signed with a MusicKit private key from the
// Apple Developer account. Needs APPLE_TEAM_ID, APPLE_KEY_ID and APPLE_MUSICKIT_KEY (the .p8 file's contents) in
// the Vercel env. Without them this answers 503 and the site keeps the Apple Music button disabled.
import { createPrivateKey, sign } from "node:crypto";

const TEAM = process.env.APPLE_TEAM_ID;
const KID = process.env.APPLE_KEY_ID;
const KEY = process.env.APPLE_MUSICKIT_KEY?.replace(/\\n/g, "\n");
const LIFETIME = 12 * 60 * 60; // seconds; Apple allows up to six months, shorter limits what a leaked token is worth
const ORIGINS = ["https://playsenti.com", "https://www.playsenti.com"];

let cached = null; // { token, exp }

const b64url = (x) => Buffer.from(typeof x === "string" ? x : JSON.stringify(x)).toString("base64url");

const json = (body, status = 200, extra = {}) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...extra } });

export function GET() {
  if (!TEAM || !KID || !KEY) return json({ error: "apple music not configured" }, 503);
  const now = Math.floor(Date.now() / 1000);
  if (!cached || cached.exp - now < 3600) {
    const head = b64url({ alg: "ES256", kid: KID });
    const body = b64url({ iss: TEAM, iat: now, exp: now + LIFETIME, origin: ORIGINS });
    const sig = sign("sha256", Buffer.from(`${head}.${body}`), { key: createPrivateKey(KEY), dsaEncoding: "ieee-p1363" });
    cached = { token: `${head}.${body}.${sig.toString("base64url")}`, exp: now + LIFETIME };
  }
  return json({ token: cached.token }, 200, { "cache-control": "private, max-age=3600" });
}
