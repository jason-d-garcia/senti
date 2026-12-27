import { useCallback, useEffect, useMemo, useState } from "react";
import { songKey } from "../feedback";
import { apple } from "./apple";
import { matchLibrary } from "./match";
import { finishSpotifySignIn, spotify } from "./spotify";
import type { LibraryTrack, MusicProvider, Playlist, ProviderId } from "./types";

const PROVIDERS: Record<ProviderId, MusicProvider> = { spotify, apple };
const CACHE = "senti:library";
/** A saved library is re-read after this long, or when they press Refresh. */
const STALE_MS = 24 * 60 * 60 * 1000;

interface Cached { provider: ProviderId; at: number; tracks: LibraryTrack[] }

function readCache(): Cached | null {
  try { return JSON.parse(localStorage.getItem(CACHE) ?? "null"); } catch { return null; }
}
function writeCache(c: Cached | null) {
  try { if (c) localStorage.setItem(CACHE, JSON.stringify(c)); else localStorage.removeItem(CACHE); } catch { /* full or blocked */ }
}

export type ImportState = { kind: "idle" } | { kind: "reading"; done: number; total?: number } | { kind: "error"; message: string };

/**
 * The listener's linked music service: which one, their saved songs, which of those senti has scored, and their
 * playlists. The library is read once and kept in localStorage (it never leaves the browser unless they choose to
 * send the unscored titles to /api/score-requests).
 */
export function useMusic<S extends { title: string; artist: string }>(catalogue: S[]) {
  const [available, setAvailable] = useState<Record<ProviderId, boolean>>({ spotify: false, apple: false });
  const [providerId, setProviderId] = useState<ProviderId | null>(
    () => (spotify.connected() ? "spotify" : apple.connected() ? "apple" : null));
  const [tracks, setTracks] = useState<LibraryTrack[]>(() => readCache()?.tracks ?? []);
  const [state, setState] = useState<ImportState>({ kind: "idle" });
  const [playlists, setPlaylists] = useState<Playlist[] | null>(null);
  /** True on the page load that comes back from Spotify's sign-in, so the panel can open itself. */
  const [justConnected, setJustConnected] = useState(false);
  const provider = providerId ? PROVIDERS[providerId] : null;

  useEffect(() => {
    void spotify.available().then((ok) => setAvailable((a) => ({ ...a, spotify: ok })));
    // Apple's check fetches a developer token and loads MusicKit, so only do it if Spotify's isn't the one in use.
    if (!spotify.connected()) void apple.available().then((ok) => setAvailable((a) => ({ ...a, apple: ok })));
    finishSpotifySignIn().then((back) => {
      if (!back) return;
      setJustConnected(true);
      if (spotify.connected()) setProviderId("spotify");
      else setState({ kind: "error", message: "Spotify sign-in was cancelled." });
    }, (e: Error) => { setJustConnected(true); setState({ kind: "error", message: e.message }); });
  }, []);

  const refresh = useCallback(async (p: MusicProvider | null = provider) => {
    if (!p) return;
    setState({ kind: "reading", done: 0 });
    try {
      const list = await p.library((done, total) => setState({ kind: "reading", done, total }));
      setTracks(list);
      writeCache({ provider: p.id, at: Date.now(), tracks: list });
      setState({ kind: "idle" });
    } catch (e) {
      setState({ kind: "error", message: (e as Error).message });
      if (!p.connected()) setProviderId(null);
    }
  }, [provider]);

  // Read the library once connected, unless a fresh copy for the same service is saved.
  useEffect(() => {
    if (!provider) return;
    const c = readCache();
    if (c && c.provider === provider.id && Date.now() - c.at < STALE_MS) return;
    void refresh(provider);
  }, [provider]); // eslint-disable-line react-hooks/exhaustive-deps

  const connect = async (id: ProviderId) => {
    setState({ kind: "idle" });
    try {
      await PROVIDERS[id].connect(); // Spotify navigates away here and comes back through finishSpotifySignIn
      setProviderId(id);
    } catch (e) {
      setState({ kind: "error", message: (e as Error).message });
    }
  };

  const disconnect = () => {
    provider?.disconnect();
    writeCache(null);
    setTracks([]); setPlaylists(null); setProviderId(null); setState({ kind: "idle" });
  };

  const { matched, missing } = useMemo(() => matchLibrary(catalogue, tracks), [catalogue, tracks]);
  /** Saved song for a catalogue song, by title|artist. */
  const saved = useMemo(() => new Map(matched.map((m) => [songKey(m.song), m.track])), [matched]);
  const mine = useMemo(() => matched.map((m) => m.song), [matched]);

  const loadPlaylists = useCallback(async () => {
    if (!provider) return [];
    const list = await provider.playlists();
    setPlaylists(list);
    return list;
  }, [provider]);

  /** The service's own reference for a catalogue song: from the library if saved, otherwise by search. */
  const refFor = useCallback(async (song: S) => {
    const t = saved.get(songKey(song)) ?? (provider ? await provider.find(song) : null);
    return t?.ref ?? null;
  }, [saved, provider]);

  /** Add songs to a playlist (a new one if `target` is a name). Returns how many were found in the service. */
  const addToPlaylist = useCallback(async (songs: S[], target: { id: string } | { name: string; description: string }) => {
    if (!provider) throw new Error("Not connected");
    const refs: string[] = [];
    for (const s of songs) { const r = await refFor(s); if (r) refs.push(r); }
    if (!refs.length) return { added: 0, playlist: null };
    let playlist: Playlist;
    if ("id" in target) playlist = playlists?.find((p) => p.id === target.id) ?? { id: target.id, name: "" };
    else { playlist = await provider.createPlaylist(target.name, target.description); setPlaylists((l) => (l ? [playlist, ...l] : l)); }
    await provider.addToPlaylist(playlist.id, refs);
    return { added: refs.length, playlist };
  }, [provider, refFor, playlists]);

  /** Send the unscored songs' titles and artists so they can be scored next. */
  const requestScores = async () => {
    const songs = missing.slice(0, 2000).map((t) => `${t.title.replace(/\|/g, "/")}|${t.artist.replace(/\|/g, "/")}`);
    const r = await fetch("/api/score-requests", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ songs }) });
    if (!r.ok) throw new Error(`score-requests ${r.status}`);
  };

  return {
    available, provider, state, justConnected, tracks, matched, missing, mine, saved, playlists,
    connect, disconnect, refresh, loadPlaylists, addToPlaylist, requestScores,
  };
}

export type Music<S extends { title: string; artist: string }> = ReturnType<typeof useMusic<S>>;
