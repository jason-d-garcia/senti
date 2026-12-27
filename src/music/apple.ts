import { matchLibrary } from "./match";
import type { LibraryTrack, MusicProvider, Playlist } from "./types";

/**
 * Apple Music through MusicKit on the web (v3). It needs a developer token, signed by /api/apple-token with a
 * MusicKit key from a paid Apple Developer account; until those env vars exist the endpoint answers 503 and the
 * Apple Music button stays disabled. Sign-in is Apple's own popup, which provisions the user token.
 */

interface MusicKitInstance {
  isAuthorized: boolean;
  storefrontId: string;
  authorize(): Promise<string>;
  unauthorize(): Promise<void>;
  api: { music<T>(path: string, query?: Record<string, unknown>, options?: { fetchOptions?: RequestInit }): Promise<{ data: T }> };
}
declare global {
  interface Window { MusicKit?: { configure(o: object): Promise<MusicKitInstance>; getInstance(): MusicKitInstance } }
}

const SCRIPT = "https://js-cdn.music.apple.com/musickit/v3/musickit.js";
let kit: Promise<MusicKitInstance | null> | null = null;
let ready: MusicKitInstance | null = null;

async function devToken(): Promise<string | null> {
  try {
    const r = await fetch("/api/apple-token");
    return r.ok ? ((await r.json()) as { token: string }).token : null;
  } catch { return null; }
}

function loadKit(): Promise<MusicKitInstance | null> {
  kit ??= devToken().then((token) => !token ? null : new Promise<MusicKitInstance | null>((resolve) => {
    const configure = () => window.MusicKit!.configure({ developerToken: token, app: { name: "senti", build: "1" } })
      .then((k) => { ready = k; resolve(k); }, () => resolve(null));
    if (window.MusicKit) { void configure(); return; }
    document.addEventListener("musickitloaded", () => void configure(), { once: true });
    const s = document.createElement("script");
    s.src = SCRIPT; s.async = true; s.onerror = () => resolve(null);
    document.head.appendChild(s);
  }));
  return kit;
}

async function music(): Promise<MusicKitInstance> {
  const k = await loadKit();
  if (!k) throw new Error("Apple Music isn't set up on this site yet");
  if (!k.isAuthorized) throw new Error("Not connected to Apple Music");
  return k;
}

interface AmSong { id: string; attributes: { name: string; artistName: string; url?: string; playParams?: { catalogId?: string } } }
interface Page<T> { data: T[]; next?: string; meta?: { total?: number } }

const json = (method: string, body: unknown) => ({ fetchOptions: { method, body: JSON.stringify(body) } });

export const apple: MusicProvider = {
  id: "apple",
  name: "Apple Music",
  available: async () => !!(await loadKit()),
  // MusicKit keeps the user token itself; before it loads, fall back to whether they connected last visit.
  connected: () => ready?.isAuthorized ?? localStorage.getItem("senti:apple") === "1",

  async connect() {
    const k = await loadKit();
    if (!k) throw new Error("Apple Music isn't set up on this site yet");
    await k.authorize();
    try { localStorage.setItem("senti:apple", "1"); } catch { /* blocked */ }
  },

  disconnect() {
    void ready?.unauthorize();
    try { localStorage.removeItem("senti:apple"); } catch { /* blocked */ }
  },

  async library(onProgress) {
    const k = await music();
    const out: LibraryTrack[] = [];
    for (let offset = 0; ; offset += 100) {
      const { data } = await k.api.music<Page<AmSong>>("/v1/me/library/songs", { limit: 100, offset });
      for (const s of data.data) {
        // Library ids (i.…) can't go into playlists across devices; use the catalogue id when there is one.
        const ref = s.attributes.playParams?.catalogId ?? s.id;
        out.push({ title: s.attributes.name, artist: s.attributes.artistName, ref, url: s.attributes.url });
      }
      onProgress?.(out.length, data.meta?.total);
      if (!data.next || !data.data.length) return out;
    }
  },

  async playlists() {
    const k = await music();
    const out: Playlist[] = [];
    for (let offset = 0; ; offset += 100) {
      const { data } = await k.api.music<Page<{ id: string; attributes: { name: string; canEdit?: boolean } }>>(
        "/v1/me/library/playlists", { limit: 100, offset });
      for (const p of data.data) if (p.attributes.canEdit !== false) out.push({ id: p.id, name: p.attributes.name });
      if (!data.next || !data.data.length) return out;
    }
  },

  async createPlaylist(name, description) {
    const k = await music();
    const { data } = await k.api.music<{ data: { id: string; attributes: { name: string } }[] }>(
      "/v1/me/library/playlists", {}, json("POST", { attributes: { name, description } }));
    return { id: data.data[0].id, name: data.data[0].attributes.name };
  },

  async addToPlaylist(playlistId, refs) {
    const k = await music();
    for (let i = 0; i < refs.length; i += 100) {
      await k.api.music(`/v1/me/library/playlists/${playlistId}/tracks`, {},
        json("POST", { data: refs.slice(i, i + 100).map((id) => ({ id, type: id.startsWith("i.") ? "library-songs" : "songs" })) }));
    }
  },

  async find(song) {
    const k = await music();
    const { data } = await k.api.music<{ results: { songs?: { data: AmSong[] } } }>(
      `/v1/catalog/${k.storefrontId}/search`, { term: `${song.title} ${song.artist}`, types: "songs", limit: 5 });
    const tracks = (data.results.songs?.data ?? []).map((s) => ({ title: s.attributes.name, artist: s.attributes.artistName, ref: s.id, url: s.attributes.url }));
    return matchLibrary(tracks, [song]).matched[0]?.song ?? null;
  },
};
