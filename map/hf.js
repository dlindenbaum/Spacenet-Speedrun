// HTTP range reads against static files (Hugging Face dataset files, or any static host), with byte accounting.
//
// A Hugging Face `resolve` URL answers with a 302 to a signed CDN URL that is valid for about an hour. The first
// request for a file follows the redirect; its final URL is remembered and every later range request goes straight
// to the CDN, so the Hub's resolver is hit once per file, not once per tile or row group.

const resolved = new Map(); // url -> { final, expires }
const MAX_INFLIGHT = 12;
let inflight = 0;
const waiting = [];

export const stats = {
  requests: 0,
  bytes: 0,
  byFormat: {}, // format -> { requests, bytes }
  byFile: {}, // file name -> bytes
  log: [], // most recent requests first
  listeners: new Set(),
};

function notify() {
  for (const f of stats.listeners) f(stats);
}

function record(format, file, start, end, bytes, ms) {
  stats.requests += 1;
  stats.bytes += bytes;
  const f = (stats.byFormat[format] ??= { requests: 0, bytes: 0 });
  f.requests += 1;
  f.bytes += bytes;
  stats.byFile[file] = (stats.byFile[file] ?? 0) + bytes;
  stats.log.unshift({ format, file, start, end, bytes, ms: Math.round(ms), t: Date.now() });
  if (stats.log.length > 60) stats.log.length = 60;
  notify();
}

/** Record a request made in a Web Worker (the workers post their stats entries to the page). */
export function ingest(e) {
  record(e.format, e.file, e.start, e.end, e.bytes, e.ms);
}

async function slot(signal) {
  while (inflight >= MAX_INFLIGHT) {
    await new Promise((res) => waiting.push(res));
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
  }
  inflight += 1;
}

function release() {
  inflight -= 1;
  const next = waiting.shift();
  if (next) next();
}

function expiryOf(url) {
  const m = /[?&]Expires=(\d+)/.exec(url);
  return m ? Number(m[1]) * 1000 - 120_000 : Date.now() + 30 * 60_000;
}

export function fileName(url) {
  return decodeURIComponent(url.split('?')[0].split('/').pop());
}

/** Fetch bytes [start, end] (inclusive) of `url`. `format` labels the request in the stats (cog, parquet, ...). */
export async function fetchRange(url, start, end, format, signal) {
  await slot(signal);
  const t0 = performance.now();
  try {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    const r = resolved.get(url);
    let target = r && r.expires > Date.now() ? r.final : url;
    const opts = { headers: { Range: `bytes=${start}-${end}` }, signal };
    let res = await fetch(target, opts);
    if (!res.ok && target !== url) {
      resolved.delete(url); // signed URL expired or revoked: resolve again
      target = url;
      res = await fetch(url, opts);
    }
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${fileName(url)}`);
    if (res.url && res.url !== url && res.url !== target) resolved.set(url, { final: res.url, expires: expiryOf(res.url) });
    let buf = await res.arrayBuffer();
    if (res.status === 200 && buf.byteLength > end - start + 1) buf = buf.slice(start, end + 1); // range ignored
    record(format, fileName(url), start, end, buf.byteLength, performance.now() - t0);
    return buf;
  } finally {
    release();
  }
}

/** Whole small file (JSON manifests, styles). Counted in the stats too. */
export async function fetchJSON(url, format = 'json') {
  const t0 = performance.now();
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  const text = await res.text();
  record(format, fileName(url), 0, text.length - 1, text.length, performance.now() - t0);
  return JSON.parse(text);
}

/** A PMTiles `Source` that reads through fetchRange (so basemap bytes show up in the stats). */
export class RangeSource {
  constructor(url) {
    this.url = url;
    this.cache = new Map(); // MapLibre can ask for the same tile twice (e.g. on style or zoom changes)
  }
  getKey() {
    return this.url;
  }
  async getBytes(offset, length) {
    const k = `${offset}:${length}`;
    let p = this.cache.get(k);
    if (!p) {
      // no abort signal: the promise is shared between callers, and basemap tiles are small
      p = fetchRange(this.url, offset, offset + length - 1, 'pmtiles');
      p.catch(() => this.cache.delete(k));
      this.cache.set(k, p);
      if (this.cache.size > 400) this.cache.delete(this.cache.keys().next().value);
    }
    return { data: await p };
  }
}
