// Web Worker: reads and decodes GeoParquet row groups off the main thread (range requests, zstd, WKB), and sends
// back flat Float64Arrays (transferred, not copied) plus attribute rows. Its byte counts are posted to the page.
import { GeoParquet } from './geoparquet.js';
import { stats } from './hf.js';

const files = new Map();
stats.listeners.add((s) => postMessage({ type: 'stat', entry: s.log[0] }));

function transferables(batch) {
  const out = new Set();
  for (const p of batch.polys ?? []) {
    out.add((p.polygon.positions ?? p.polygon).buffer);
    if (p.outer) out.add(p.outer.buffer);
  }
  for (const p of batch.paths ?? []) out.add(p.path.buffer);
  if (batch.points) { out.add(batch.points.buffer); out.add(batch.pointFeature.buffer); }
  return [...out];
}

onmessage = async ({ data: m }) => {
  try {
    let f = files.get(m.url);
    if (!f) {
      f = new GeoParquet(m.url, m.size, m.footer).open(m.tail); // tail: footer bytes another worker already read
      files.set(m.url, f);
    }
    if (m.op === 'open') {
      const pq = await f;
      postMessage({ type: 'reply', id: m.id, result: { rowGroups: pq.rowGroups, rows: pq.rows, tail: pq.tail.slice(0) } });
    } else if (m.op === 'read') {
      const batch = await (await f).read(m.i, m.cols);
      postMessage({ type: 'reply', id: m.id, result: batch }, transferables(batch));
    }
  } catch (e) {
    postMessage({ type: 'reply', id: m.id, error: String(e?.message ?? e) });
  }
};
