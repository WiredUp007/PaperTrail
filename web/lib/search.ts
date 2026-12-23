import "server-only";

import { connection } from "next/server";

export type Paper = {
  id: string;
  title: string;
  abstract: string;
  authors: string[];
  year: number | null;
  venue: string | null;
  url: string | null;
  citations: number;
  open_access: boolean;
};

export type SearchOutcome =
  | { status: "ok"; papers: Paper[]; keywordsOnly: boolean }
  | { status: "not-ready" }
  | { status: "failed" };

const CACHE_SECONDS = 60 * 60;

export async function searchPapers(question: string): Promise<SearchOutcome> {
  // Search when a visitor asks, never while Next.js prepares the page ahead of time.
  await connection();

  const base = process.env.API_URL;
  if (!base) return { status: "not-ready" };

  const url = new URL("search", base.endsWith("/") ? base : `${base}/`);
  url.searchParams.set("q", question);

  try {
    let response = await request(url);
    // The API answers 502 when it cannot search by meaning, such as when the free limit is reached.
    const keywordsOnly = response.status === 502;
    if (keywordsOnly) {
      url.searchParams.set("mode", "keywords");
      response = await request(url);
    }
    if (response.status === 503) return { status: "not-ready" };
    if (!response.ok) throw new Error(`Search API returned ${response.status}`);
    const body: { results: { paper: Paper }[] } = await response.json();
    return { status: "ok", papers: body.results.map((result) => result.paper), keywordsOnly };
  } catch (error) {
    console.error(error);
    return { status: "failed" };
  }
}

function request(url: URL): Promise<Response> {
  return fetch(url, {
    signal: AbortSignal.timeout(30_000),
    // Repeated searches are answered from a cache. Failed ones are never stored.
    next: { revalidate: CACHE_SECONDS },
  });
}
