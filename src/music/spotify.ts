import { matchLibrary } from "./match";
import type { LibraryTrack, MusicProvider, Playlist } from "./types";

/**
 * Spotify, signed in from the browser with Authorization Code + PKCE, so no client secret and no server.
 *
 * Development-mode rules since February 2026: the app owner needs Premium, at most five allow-listed accounts can
 * sign in, playlist tracks live under /playlists/{id}/items, new playlists are created at /me/playlists, search
 * returns at most 10 results, and tracks no longer carry ISRCs. Redirect URIs must be HTTPS or a loopback IP
 * (http://127.0.0.1:5173/), never "localhost".
 */

const CLIENT_ID = import.meta.env.VITE_SPOTIFY_CLIENT_ID as string | undefined;
const SCOPES = "user-library-read playlist-read-private playlist-read-collaborative playlist-modify-private playlist-modify-public";
const API = "https://api.spotify.com/v1";
const KEY = "senti:spotify";
const VERIFIER = "senti:spotify:verifier";

interface Tokens { access: string; refresh?: string; expires: number }

const redirectUri = () => `${window.location.origin}${window.location.pathname}`;

function load(): Tokens | null {
  try { return JSON.parse(localStorage.getItem(KEY) ?? "null"); } catch { return null; }
}
function save(t: Tokens | null) {
  try { if (t) localStorage.setItem(KEY, JSON.stringify(t)); else localStorage.removeItem(KEY); } catch { /* blocked */ }
}

const b64url = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");

async function token(body: Record<string, string>): Promise<Tokens> {
  const r = await fetch("https://accounts.spotify.com/api/token", {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ client_id: CLIENT_ID ?? "", ...body }),
  });
  if (!r.ok) throw new Error(`Spotify sign-in failed (${r.status})`);
  const j = await r.json();
  const t: Tokens = { access: j.access_token, refresh: j.refresh_token ?? load()?.refresh, expires: Date.now() + (j.expires_in - 60) * 1000 };
  save(t);
  return t;
}

/**
 * Back from Spotify's sign-in page: swap the code for tokens and tidy the address bar. Returns true if this page
 * load was a Spotify redirect (whether or not it worked), so the caller can open the library panel.
 */
export async function finishSpotifySignIn(): Promise<boolean> {
  const q = new URLSearchParams(window.location.search);
  const code = q.get("code"), state = q.get("state");
  if (state !== "spotify" || (!code && !q.has("error"))) return false;
  const verifier = sessionStorage.getItem(VERIFIER);
  ["code", "state", "error"].forEach((k) => q.delete(k));
  window.history.replaceState(null, "", `${window.location.pathname}${q.size ? `?${q}` : ""}${window.location.hash}`);
  if (code && verifier) {
    sessionStorage.removeItem(VERIFIER);
    await token({ grant_type: "authorization_code", code, redirect_uri: redirectUri(), code_verifier: verifier });
  }
  return true;
}

async function access(): Promise<string> {
  const t = load();
  if (!t) throw new Error("Not connected to Spotify");
  if (Date.now() < t.expires) return t.access;
  if (!t.refresh) { save(null); throw new Error("Spotify sign-in expired"); }
  return (await token({ grant_type: "refresh_token", refresh_token: t.refresh })).access;
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    const r = await fetch(path.startsWith("http") ? path : `${API}${path}`, {
      ...init,
      headers: { Authorization: `Bearer ${await access()}`, "content-type": "application/json", ...init?.headers },
    });
    // Rate limited: wait as long as Spotify asks, a few times at most.
    if (r.status === 429 && attempt < 3) {
      await new Promise((ok) => setTimeout(ok, (Number(r.headers.get("retry-after")) || 2) * 1000));
      continue;
    }
    if (r.status === 401) { save(null); throw new Error("Spotify sign-in expired"); }
    // 403 in development mode usually means this account isn't on the app's allow-list.
    if (r.status === 403) throw new Error("Spotify refused: this account may not be on senti's Spotify allow-list yet");
    if (!r.ok) throw new Error(`Spotify ${r.status}`);
    return r.status === 204 ? (undefined as T) : r.json();
  }
}

interface SpTrack { uri: string; name: string; artists: { name: string }[]; external_urls?: { spotify?: string }; is_local?: boolean }
const toTrack = (t: SpTrack): LibraryTrack => ({
  title: t.name, artist: t.artists.map((a) => a.name).join(", "), ref: t.uri, url: t.external_urls?.spotify,
});

export const spotify: MusicProvider = {
  id: "spotify",
  name: "Spotify",
  available: async () => !!CLIENT_ID,
  connected: () => !!load(),

  async connect() {
    if (!CLIENT_ID) throw new Error("Spotify isn't set up on this site yet");
    const verifier = b64url(crypto.getRandomValues(new Uint8Array(64)));
    const challenge = b64url(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier))));
    sessionStorage.setItem(VERIFIER, verifier);
    const q = new URLSearchParams({
      client_id: CLIENT_ID, response_type: "code", redirect_uri: redirectUri(), scope: SCOPES,
      code_challenge_method: "S256", code_challenge: challenge, state: "spotify",
    });
    window.location.assign(`https://accounts.spotify.com/authorize?${q}`);
  },

  disconnect: () => save(null),

  async library(onProgress) {
    const out: LibraryTrack[] = [];
    let next: string | null = "/me/tracks?limit=50";
    while (next) {
      const page: { items: { track: SpTrack | null }[]; next: string | null; total: number } = await api(next);
      for (const it of page.items) if (it.track && !it.track.is_local) out.push(toTrack(it.track));
      onProgress?.(out.length, page.total);
      next = page.next;
    }
    return out;
  },

  async playlists() {
    const me: { id: string } = await api("/me");
    const out: Playlist[] = [];
    let next: string | null = "/me/playlists?limit=50";
    while (next) {
      const page: { items: { id: string; name: string; owner: { id: string }; collaborative: boolean }[]; next: string | null } = await api(next);
      // Only playlists they can change: their own, or collaborative ones.
      for (const p of page.items) if (p && (p.owner.id === me.id || p.collaborative)) out.push({ id: p.id, name: p.name });
      next = page.next;
    }
    return out;
  },

  async createPlaylist(name, description) {
    const p: { id: string; name: string } = await api("/me/playlists", {
      method: "POST", body: JSON.stringify({ name, description, public: false }),
    });
    return { id: p.id, name: p.name };
  },

  async addToPlaylist(playlistId, refs) {
    for (let i = 0; i < refs.length; i += 100) {
      await api(`/playlists/${playlistId}/items`, { method: "POST", body: JSON.stringify({ uris: refs.slice(i, i + 100) }) });
    }
  },

  async find(song) {
    const q = new URLSearchParams({ q: `track:${song.title} artist:${song.artist.split(/,| featuring | feat\.? | & | and /i)[0]}`, type: "track", limit: "5" });
    const r: { tracks: { items: SpTrack[] } } = await api(`/search?${q}`);
    const { matched } = matchLibrary(r.tracks.items.map(toTrack), [song]);
    return matched[0]?.song ?? null;
  },
};
