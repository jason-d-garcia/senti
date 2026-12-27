import { normalize } from "../preview";

/**
 * Matching a listener's saved songs to songs senti has already scored. Spotify no longer returns ISRCs to
 * development-mode apps (February 2026), so matching is by title and artist, the same rule the preview lookup uses:
 * titles equal after normalising (brackets, "feat." credits, accents and punctuation dropped), artists share a word.
 */

const artistWords = (s: string) => new Set(normalize(s).split(" ").filter((w) => w && w !== "the" && w !== "and"));

/** Remastered / live / radio-edit suffixes that services add after a dash: "Song - 2011 Remaster" → "Song". */
export function baseTitle(title: string): string {
  return title.replace(/\s+-\s+.*\b(remaster(ed)?|live|version|edit|mix|mono|stereo|acoustic|demo|single)\b.*$/i, "");
}

export interface Match<S, T> { song: S; track: T }

export function matchLibrary<S extends { title: string; artist: string }, T extends { title: string; artist: string }>(
  catalogue: S[], tracks: T[],
): { matched: Match<S, T>[]; missing: T[] } {
  const byTitle = new Map<string, S[]>();
  for (const s of catalogue) {
    const k = normalize(s.title);
    const list = byTitle.get(k);
    if (list) list.push(s); else byTitle.set(k, [s]);
  }
  const matched: Match<S, T>[] = [], missing: T[] = [];
  const used = new Set<S>();
  for (const t of tracks) {
    const candidates = byTitle.get(normalize(baseTitle(t.title))) ?? [];
    const a = artistWords(t.artist);
    const song = candidates.find((s) => !used.has(s) && [...artistWords(s.artist)].some((w) => a.has(w)));
    if (song) { used.add(song); matched.push({ song, track: t }); } else missing.push(t);
  }
  return { matched, missing };
}
