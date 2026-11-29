// A minimal Cloud-Optimized GeoTIFF reader for the browser.
//
// Reads the TIFF / BigTIFF header and every IFD (full resolution + overviews) from the start of the file, then
// loads the TileOffsets / TileByteCounts arrays lazily, 1024 entries at a time, only where tiles are needed. Each
// tile is then one HTTP range request. Tiles are WebP (TIFF compression 50001, as written by GDAL), which the browser
// decodes natively with createImageBitmap, alpha included. Georeferencing comes from ModelPixelScale +
// ModelTiepoint; the files here are EPSG:3857.

import { fetchRange } from './hf.js';

const TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8 };
const CHUNK = 1024;

function readValue(dv, off, type, le) {
  switch (type) {
    case 1: case 2: case 6: case 7: return dv.getUint8(off);
    case 3: return dv.getUint16(off, le);
    case 4: case 13: return dv.getUint32(off, le);
    case 8: return dv.getInt16(off, le);
    case 9: return dv.getInt32(off, le);
    case 11: return dv.getFloat32(off, le);
    case 12: return dv.getFloat64(off, le);
    case 16: case 18: return Number(dv.getBigUint64(off, le));
    case 17: return Number(dv.getBigInt64(off, le));
    default: throw new Error(`TIFF type ${type}`);
  }
}

export class COG {
  constructor(url, { format = 'cog', size } = {}) {
    this.url = url;
    this.format = format;
    this.size = size;
    this.chunks = new Map(); // `${level}:${offsets|counts}:${chunk}` -> Promise<number[]>
  }

  async open() {
    let n = 65536;
    for (;;) {
      this.head = await fetchRange(this.url, 0, n - 1, this.format);
      try {
        this._parse(new DataView(this.head));
        break;
      } catch (e) {
        if (!(e instanceof RangeError) || n >= 1 << 22) throw e;
        n *= 4; // IFDs did not fit in the first read
      }
    }
    return this;
  }

  _parse(dv) {
    const le = dv.getUint16(0) === 0x4949;
    const big = dv.getUint16(2, le) === 43;
    this.le = le;
    let ifd = big ? Number(dv.getBigUint64(8, le)) : dv.getUint32(4, le);
    const levels = [];
    while (ifd) {
      const count = big ? Number(dv.getBigUint64(ifd, le)) : dv.getUint16(ifd, le);
      const entrySize = big ? 20 : 12;
      const base = ifd + (big ? 8 : 2);
      const tags = {};
      for (let i = 0; i < count; i++) {
        const e = base + i * entrySize;
        const tag = dv.getUint16(e, le);
        const type = dv.getUint16(e + 2, le);
        const cnt = big ? Number(dv.getBigUint64(e + 4, le)) : dv.getUint32(e + 4, le);
        const valOff = e + (big ? 12 : 8);
        const bytes = TYPE_SIZE[type] * cnt;
        const inline = bytes <= (big ? 8 : 4);
        const ptr = inline ? valOff : big ? Number(dv.getBigUint64(valOff, le)) : dv.getUint32(valOff, le);
        tags[tag] = { type, count: cnt, ptr, inline };
      }
      const nextPtr = base + count * entrySize;
      ifd = big ? Number(dv.getBigUint64(nextPtr, le)) : dv.getUint32(nextPtr, le);
      const get = (tag, i = 0) => tags[tag] && readValue(dv, tags[tag].ptr + i * TYPE_SIZE[tags[tag].type], tags[tag].type, le);
      const subfile = get(254) ?? 0;
      if (subfile & 4) continue; // transparency mask IFD
      const width = get(256);
      const height = get(257);
      const tw = get(322);
      const th = get(323);
      levels.push({
        width, height, tw, th,
        across: Math.ceil(width / tw),
        down: Math.ceil(height / th),
        compression: get(259),
        offsets: tags[324],
        counts: tags[325],
      });
      if (levels.length === 1) {
        const sx = get(33550, 0);
        const sy = get(33550, 1);
        const tp = [0, 1, 2, 3, 4, 5].map((i) => get(33922, i));
        this.res = sx;
        this.originX = tp[3] - tp[0] * sx;
        this.originY = tp[4] + tp[1] * sy;
        this.resY = sy;
      }
    }
    for (const l of levels) {
      l.res = this.res * (levels[0].width / l.width);
      l.resY = this.resY * (levels[0].height / l.height);
    }
    this.levels = levels; // 0 = full resolution
    const l0 = levels[0];
    this.bounds = [this.originX, this.originY - l0.height * this.resY, this.originX + l0.width * this.res, this.originY];
  }

  async _array(level, which, idx) {
    const tag = this.levels[level][which];
    if (tag.inline) return readValue(new DataView(this.head), tag.ptr + idx * TYPE_SIZE[tag.type], tag.type, this.le);
    const c = Math.floor(idx / CHUNK);
    const key = `${level}:${which}:${c}`;
    if (!this.chunks.has(key)) {
      const sz = TYPE_SIZE[tag.type];
      const first = c * CHUNK;
      const n = Math.min(CHUNK, tag.count - first);
      const start = tag.ptr + first * sz;
      const p = (async () => {
        // inside the already-fetched header? (GDAL COGs put small arrays there)
        let dv;
        let o;
        if (start + n * sz <= this.head.byteLength) {
          dv = new DataView(this.head);
          o = start;
        } else {
          dv = new DataView(await fetchRange(this.url, start, start + n * sz - 1, this.format));
          o = 0;
        }
        const out = new Array(n);
        for (let i = 0; i < n; i++) out[i] = readValue(dv, o + i * sz, tag.type, this.le);
        return out;
      })();
      p.catch(() => this.chunks.delete(key));
      this.chunks.set(key, p);
    }
    return (await this.chunks.get(key))[idx - c * CHUNK];
  }

  /** Decoded tile (ImageBitmap) or null for an empty (sparse) tile. */
  async tile(level, col, row, signal) {
    const l = this.levels[level];
    if (col < 0 || row < 0 || col >= l.across || row >= l.down) return null;
    const idx = row * l.across + col;
    const [off, len] = await Promise.all([this._array(level, 'offsets', idx), this._array(level, 'counts', idx)]);
    if (!off || !len) return null;
    const buf = await fetchRange(this.url, off, off + len - 1, this.format, signal);
    const type = l.compression === 50001 ? 'image/webp' : l.compression === 7 ? 'image/jpeg' : null;
    if (!type) throw new Error(`unsupported COG compression ${l.compression}`);
    return createImageBitmap(new Blob([buf], { type }));
  }

  /** Mercator bounds [x0, y0, x1, y1] of one tile. */
  tileBounds(level, col, row) {
    const l = this.levels[level];
    const x0 = this.originX + col * l.tw * l.res;
    const y1 = this.originY - row * l.th * l.resY;
    return [x0, y1 - l.th * l.resY, x0 + l.tw * l.res, y1];
  }
}
