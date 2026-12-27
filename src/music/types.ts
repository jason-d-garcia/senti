/**
 * A listener's own music service (Spotify or Apple Music), connected from the browser. Both services sit behind
 * this one interface so the library panel and the "add to playlist" button don't care which one is linked.
 */

export type ProviderId = "spotify" | "apple";

/** One saved song from the listener's library. `ref` is what the service needs to add it to a playlist. */
export interface LibraryTrack {
  title: string;
  artist: string;
  /** Spotify URI (spotify:track:…) or Apple Music catalogue song id. */
  ref: string;
  /** Page to open the song in the service, when known. */
  url?: string;
}

export interface Playlist { id: string; name: string }

export interface MusicProvider {
  id: ProviderId;
  name: string;
  /** Whether the site is set up for this service (client id or developer token available). */
  available(): Promise<boolean>;
  /** Whether a sign-in is stored and usable. */
  connected(): boolean;
  /** Start sign-in. Spotify leaves the page and comes back; Apple Music opens a popup and resolves. */
  connect(): Promise<void>;
  disconnect(): void;
  /** Every saved song, a page at a time; `onProgress` gets the running count and the total when known. */
  library(onProgress?: (done: number, total?: number) => void): Promise<LibraryTrack[]>;
  /** Playlists the listener can add songs to. */
  playlists(): Promise<Playlist[]>;
  createPlaylist(name: string, description: string): Promise<Playlist>;
  addToPlaylist(playlistId: string, refs: string[]): Promise<void>;
  /** Find a catalogue song in the service by title and artist, for songs that aren't in the library. */
  find(song: { title: string; artist: string }): Promise<LibraryTrack | null>;
}
