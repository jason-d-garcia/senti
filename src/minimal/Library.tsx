import { useEffect, useMemo, useRef, useState } from "react";
import { emotionAt } from "../mood";
import type { PlacedSong } from "../mood";
import { searchSongs } from "../search";
import type { Music } from "../music/useMusic";
import type { ProviderId } from "../music/types";
import { AppleMusicLogo, SpotifyLogo } from "./logos";

const SHOWN = 30;
const LOGO: Record<ProviderId, () => JSX.Element> = { spotify: SpotifyLogo, apple: AppleMusicLogo };

interface Props<S extends PlacedSong> {
  music: Music<S>;
  /** Whether every section of the catalogue has arrived (matching needs all of it). */
  ready: boolean;
  /** Play from the listener's own songs only (Play a song and Radio). */
  onlyMine: boolean;
  setOnlyMine: (on: boolean) => void;
  onPick: (song: S) => void;
  onClose: () => void;
  color: (s: PlacedSong) => string;
  /** Colour of an emotion by name. */
  nameColor: (name: string) => string;
  /** Make a playlist from the songs nearest the light. */
  spot: { name: string; songs: () => Promise<S[]> };
}

/** Side panel: link Spotify or Apple Music, see how much of the library senti has scored, and search it. */
export function Library<S extends PlacedSong>({ music, ready, onlyMine, setOnlyMine, onPick, onClose, color, nameColor, spot }: Props<S>) {
  const { provider, state, available, tracks, mine, missing } = music;
  const [query, setQuery] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [asked, setAsked] = useState(false);
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => { panel.current?.focus({ preventScroll: true }); }, []);

  const results = useMemo(() => (query.trim() ? searchSongs(mine, query, SHOWN) : mine.slice(0, SHOWN)), [mine, query]);
  /** How their scored songs spread over the 16 emotions (and Mixed), biggest first. */
  const spread = useMemo(() => {
    const n = new Map<string, number>();
    for (const s of mine) { const e = emotionAt(s.valence, s.arousal)?.name ?? "Mixed"; n.set(e, (n.get(e) ?? 0) + 1); }
    return [...n].sort((a, b) => b[1] - a[1]);
  }, [mine]);

  const run = async (f: () => Promise<string>) => {
    setBusy(true); setNote(null);
    try { setNote(await f()); } catch (e) { setNote((e as Error).message); } finally { setBusy(false); }
  };
  const makeSpotPlaylist = () => run(async () => {
    const songs = await spot.songs();
    const { added, playlist } = await music.addToPlaylist(songs, {
      name: `senti · ${spot.name}`, description: `Songs that feel ${spot.name.toLowerCase()}, picked on playsenti.com`,
    });
    return playlist ? `Made “${playlist.name}” with ${added} songs in ${provider!.name}.` : "Couldn’t find these songs in your service.";
  });
  const ask = () => run(async () => { await music.requestScores(); setAsked(true); return "Sent. The most-requested songs get scored first."; });

  return (
    <div className="library" ref={panel} tabIndex={-1} role="dialog" aria-modal="true" aria-labelledby="library-title"
      onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } }}>
      <div className="library-head">
        <h2 id="library-title">Your music</h2>
        <button type="button" className="close" onClick={onClose} aria-label="Close">×</button>
      </div>

      {!provider ? (
        <div className="library-connect">
          <p className="library-lede">Link your library to find the songs you already know on the map, play from them, and save what you find to your playlists.</p>
          {(["spotify", "apple"] as const).map((id) => {
            const Logo = LOGO[id];
            return (
              <button key={id} type="button" className="connect-btn" disabled={!available[id]} onClick={() => void music.connect(id)}>
                <Logo /> Connect {id === "spotify" ? "Spotify" : "Apple Music"}
                {!available[id] && <span className="connect-soon">not set up yet</span>}
              </button>
            );
          })}
          <p className="library-fine">Spotify sign-in is open to invited testers only for now (Spotify limits new apps to five accounts). Your library stays in this browser.</p>
          {state.kind === "error" && <p className="library-error" role="alert">{state.message}</p>}
        </div>
      ) : (
        <>
          <div className="library-status">
            <span className="library-service">{(() => { const Logo = LOGO[provider.id]; return <Logo />; })()} {provider.name}</span>
            <span className="library-actions">
              <button type="button" className="text-btn" onClick={() => void music.refresh()} disabled={state.kind === "reading"}>Refresh</button>
              <button type="button" className="text-btn" onClick={music.disconnect}>Disconnect</button>
            </span>
          </div>

          {state.kind === "reading" ? (
            <p className="library-progress" role="status">Reading your saved songs… {state.done.toLocaleString()}{state.total ? ` of ${state.total.toLocaleString()}` : ""}</p>
          ) : state.kind === "error" ? (
            <p className="library-error" role="alert">{state.message}</p>
          ) : (
            <>
              <p className="library-stat">
                <b>{ready ? mine.length.toLocaleString() : "…"}</b> of your {tracks.length.toLocaleString()} saved songs are on the map
              </p>
              {spread.length > 0 && (
                <div className="spread" aria-label={`Your library leans ${spread[0][0].toLowerCase()}`}>
                  <div className="spread-bar" aria-hidden="true">
                    {spread.map(([name, n]) => <span key={name} style={{ flex: n, background: nameColor(name) }} title={`${name}: ${n}`} />)}
                  </div>
                  <p className="spread-top">Mostly {spread.slice(0, 3).map(([name]) => name.toLowerCase()).join(", ")}</p>
                </div>
              )}
              {mine.length > 0 && (
                <label className="mine-toggle">
                  <input type="checkbox" checked={onlyMine} onChange={(e) => setOnlyMine(e.target.checked)} />
                  <span>Play only songs from my library</span>
                </label>
              )}
            </>
          )}

          {mine.length > 0 && (
            <>
              <input className="search-input library-search" type="search" placeholder="Search your songs" aria-label="Search your saved songs"
                value={query} onChange={(e) => setQuery(e.target.value)} autoComplete="off" spellCheck={false} />
              <ul className="library-list" aria-label="Your songs on the map">
                {results.map((s) => (
                  <li key={s.id}>
                    <button type="button" className="library-song" onClick={() => onPick(s)}>
                      <span className="search-title">{s.title}</span>
                      <span className="search-meta">{s.artist} · <span style={{ color: color(s) }}>{emotionAt(s.valence, s.arousal)?.name ?? "Mixed"}</span></span>
                    </button>
                  </li>
                ))}
                {!results.length && <li className="search-empty">No saved songs match.</li>}
              </ul>
            </>
          )}

          <div className="library-more">
            <button type="button" className="ghost" onClick={makeSpotPlaylist} disabled={busy}>
              Make a “senti · {spot.name}” playlist
            </button>
            {missing.length > 0 && state.kind === "idle" && (
              <p className="library-fine">
                {missing.length.toLocaleString()} of your songs aren’t scored yet.{" "}
                {!asked && <button type="button" className="text-btn" onClick={ask} disabled={busy}>Ask senti to score them</button>}
                {!asked && <> (sends only titles and artists)</>}
              </p>
            )}
            {note && <p className="library-note" role="status">{note}</p>}
          </div>
        </>
      )}
    </div>
  );
}

interface AddProps<S extends PlacedSong> { music: Music<S>; song: S; onDone: (msg: string) => void }

/** "+ Playlist" on the song card: pick one of their playlists, or start a new one with this song. */
export function AddToPlaylist<S extends PlacedSong>({ music, song, onDone }: AddProps<S>) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const wrap = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    if (!music.playlists) music.loadPlaylists().catch((e: Error) => setError(e.message));
    const away = (e: PointerEvent) => { if (!wrap.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const feeling = emotionAt(song.valence, song.arousal)?.name ?? "Mixed";
  const add = async (target: { id: string } | { name: string; description: string }) => {
    setBusy(true); setError(null);
    try {
      const { added, playlist } = await music.addToPlaylist([song], target);
      if (!added || !playlist) { setError(`Couldn’t find this song in ${music.provider?.name}.`); return; }
      setOpen(false);
      onDone(`Added to ${playlist.name || "playlist"}`);
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };

  return (
    <div className="add-wrap" ref={wrap}>
      <button type="button" className="share-btn" aria-expanded={open} aria-haspopup="menu" onClick={() => setOpen((o) => !o)}>
        <span aria-hidden="true">＋</span> Playlist
      </button>
      {open && (
        <div className="add-menu" role="menu" aria-label="Add to playlist" onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); setOpen(false); } }}>
          <button type="button" role="menuitem" className="add-item add-new" disabled={busy}
            onClick={() => void add({ name: `senti · ${feeling}`, description: `Songs that feel ${feeling.toLowerCase()}, picked on playsenti.com` })}>
            New playlist “senti · {feeling}”
          </button>
          {music.playlists === null && !error && <p className="add-note">Loading your playlists…</p>}
          {music.playlists?.map((p) => (
            <button key={p.id} type="button" role="menuitem" className="add-item" disabled={busy} onClick={() => void add({ id: p.id })}>{p.name}</button>
          ))}
          {error && <p className="add-note library-error" role="alert">{error}</p>}
        </div>
      )}
    </div>
  );
}
