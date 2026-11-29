// GeoParquet 1.1 in the browser, by row group.
//
// open(): one range request for the Parquet footer (hyparquet). Each row group's bounding box comes from the
// min / max statistics of the GeoParquet `bbox` covering columns, so the client knows where every group of rows
// lies before reading any of them.
// read(i): fetches and decodes only that row group's column chunks, and turns the WKB geometry into flat Float64
// arrays ready for deck.gl (no GeoJSON objects in between).

import { parquetMetadata, parquetMetadataAsync, parquetReadObjects } from 'https://cdn.jsdelivr.net/npm/hyparquet@1.33.0/+esm';
import { compressors } from 'https://cdn.jsdelivr.net/npm/hyparquet-compressors@1.1.2/+esm';
import { fetchRange } from './hf.js';

export class GeoParquet {
  constructor(url, size, footer, format = 'parquet') {
    this.url = url;
    this.footer = footer;
    this.size = size;
    this.format = format;
    this.file = {
      byteLength: size,
      slice: (s, e) => fetchRange(url, s, (e ?? size) - 1, format),
    };
  }

  /** Parse the footer. `tail` (the last `footer` bytes of the file) can be passed in to avoid fetching it again. */
  async open(tail) {
    let md;
    if (!tail && this.footer) tail = await fetchRange(this.url, this.size - this.footer, this.size - 1, this.format);
    if (tail) {
      this.tail = tail;
      md = parquetMetadata(tail, { geoparquet: false });
    } else {
      md = await parquetMetadataAsync(this.file, { geoparquet: false });
    }
    this.metadata = md;
    const geo = JSON.parse(md.key_value_metadata.find((kv) => kv.key === 'geo').value);
    this.geomCol = geo.primary_column;
    const cov = geo.columns[this.geomCol].covering.bbox;
    const path = (p) => p.join('.');
    const want = { xmin: path(cov.xmin), ymin: path(cov.ymin), xmax: path(cov.xmax), ymax: path(cov.ymax) };
    this.columns = md.schema.slice(1).filter((s) => s.num_children === undefined || s.num_children === 0)
      .map((s) => s.name);
    let row = 0;
    this.rowGroups = md.row_groups.map((rg, i) => {
      const s = {};
      let bytes = 0;
      for (const c of rg.columns) {
        const p = c.meta_data.path_in_schema.join('.');
        bytes += Number(c.meta_data.total_compressed_size);
        for (const [k, v] of Object.entries(want)) if (p === v) s[k] = c.meta_data.statistics;
      }
      const n = Number(rg.num_rows);
      const g = {
        i, rowStart: row, rowEnd: row + n, rows: n, bytes,
        bbox: [s.xmin.min_value, s.ymin.min_value, s.xmax.max_value, s.ymax.max_value],
      };
      row += n;
      return g;
    });
    this.rows = row;
    return this;
  }

  /** Decode one row group: { n, attrs: [{...}], polys | paths | points } */
  async read(i, attrColumns) {
    const g = this.rowGroups[i];
    const rows = await parquetReadObjects({
      file: this.file, metadata: this.metadata, compressors, utf8: false, // WKB stays binary; STRING columns still decode
      columns: [this.geomCol, ...attrColumns], rowStart: g.rowStart, rowEnd: g.rowEnd,
    });
    return decodeBatch(rows, this.geomCol);
  }
}

// ------------------------------------------------------------------------------------------------ WKB
function decodeBatch(rows, geomCol) {
  const polys = [];
  const paths = [];
  const pts = [];
  const attrs = new Array(rows.length);
  for (let f = 0; f < rows.length; f++) {
    const r = rows[f];
    const wkb = r[geomCol];
    delete r[geomCol];
    attrs[f] = r;
    if (!wkb) continue;
    const dv = new DataView(wkb.buffer, wkb.byteOffset, wkb.byteLength);
    readGeom(dv, { o: 0 }, f, polys, paths, pts);
  }
  const out = { n: rows.length, attrs };
  if (polys.length) out.polys = polys;
  if (paths.length) out.paths = paths;
  if (pts.length) {
    out.points = new Float64Array(pts.length * 2);
    out.pointFeature = new Int32Array(pts.length);
    pts.forEach((p, k) => {
      out.points[2 * k] = p[0];
      out.points[2 * k + 1] = p[1];
      out.pointFeature[k] = p[2];
    });
  }
  return out;
}

function readGeom(dv, c, f, polys, paths, pts) {
  const le = dv.getUint8(c.o) === 1;
  let type = dv.getUint32(c.o + 1, le);
  c.o += 5;
  let dim = 2;
  if (type > 1000) { // ISO WKB Z / M / ZM
    const t = Math.floor(type / 1000);
    dim = t === 3 ? 4 : 3;
    type %= 1000;
  }
  const coords = (n) => {
    const a = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      a[2 * i] = dv.getFloat64(c.o, le);
      a[2 * i + 1] = dv.getFloat64(c.o + 8, le);
      c.o += 8 * dim;
    }
    return a;
  };
  switch (type) {
    case 1: {
      const p = coords(1);
      pts.push([p[0], p[1], f]);
      break;
    }
    case 2: {
      const n = dv.getUint32(c.o, le);
      c.o += 4;
      paths.push({ path: coords(n), f });
      break;
    }
    case 3: {
      const nr = dv.getUint32(c.o, le);
      c.o += 4;
      const rings = [];
      let total = 0;
      for (let r = 0; r < nr; r++) {
        const n = dv.getUint32(c.o, le);
        c.o += 4;
        const ring = coords(n);
        rings.push(ring);
        total += ring.length;
      }
      if (!rings.length) break;
      if (rings.length === 1) {
        polys.push({ polygon: rings[0], f });
      } else {
        const positions = new Float64Array(total);
        const holeIndices = [];
        let k = 0;
        rings.forEach((ring, r) => {
          if (r > 0) holeIndices.push(k);
          positions.set(ring, k);
          k += ring.length;
        });
        polys.push({ polygon: { positions, holeIndices }, f, outer: rings[0] });
      }
      break;
    }
    case 4: case 5: case 6: case 7: {
      const n = dv.getUint32(c.o, le);
      c.o += 4;
      for (let i = 0; i < n; i++) readGeom(dv, c, f, polys, paths, pts);
      break;
    }
    default:
      throw new Error(`WKB type ${type}`);
  }
}
