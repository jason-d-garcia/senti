import { describe, expect, it } from "vitest";
import { baseTitle, matchLibrary } from "./match";

describe("matchLibrary", () => {
  const catalogue = [
    { title: "Hey Ya!", artist: "OutKast" },
    { title: "Uptown Funk", artist: "Mark Ronson featuring Bruno Mars" },
    { title: "Yesterday", artist: "The Beatles" },
  ];

  it("matches across punctuation, featured credits and remaster suffixes", () => {
    const tracks = [
      { title: "Hey Ya! - Radio Mix / Club Mix", artist: "Outkast" },
      { title: "Uptown Funk (feat. Bruno Mars)", artist: "Mark Ronson" },
      { title: "Yesterday - Remastered 2009", artist: "The Beatles" },
    ];
    const { matched, missing } = matchLibrary(catalogue, tracks);
    expect(matched.map((m) => m.song.title)).toEqual(["Hey Ya!", "Uptown Funk", "Yesterday"]);
    expect(missing).toEqual([]);
  });

  it("needs the artist to agree, not just the title", () => {
    const { matched, missing } = matchLibrary(catalogue, [{ title: "Yesterday", artist: "Leona Lewis" }]);
    expect(matched).toEqual([]);
    expect(missing).toHaveLength(1);
  });

  it("matches each catalogue song once", () => {
    const { matched, missing } = matchLibrary(catalogue, [
      { title: "Hey Ya!", artist: "OutKast" }, { title: "Hey Ya!", artist: "OutKast" },
    ]);
    expect(matched).toHaveLength(1);
    expect(missing).toHaveLength(1);
  });

  it("keeps titles that only happen to contain a dash", () => {
    expect(baseTitle("Sk8er Boi")).toBe("Sk8er Boi");
    expect(baseTitle("Love - Hate")).toBe("Love - Hate");
    expect(baseTitle("Imagine - Remastered 2010")).toBe("Imagine");
  });
});
