# /// script
# dependencies = []
# ///
"""HF Job (CPU): pack the SN4 tile PNGs (bytes as-is) into ~1 GB shards.

Through the bucket mount a GPU job read the 25 k individual PNGs at ~11 files/s (37 min per training job), while
single large files read at ~240 MB/s. Shards turn the per-job load into ~30 large reads.
Output: <xds>/images_packed/shard_NNN.pkl ({tile id: PNG bytes}) and index.json ({tile id: shard}).
"""
import argparse
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xds", default="/out/xds/sn4n")
    ap.add_argument("--shard", type=int, default=800)
    ap.add_argument("--threads", type=int, default=128)
    a = ap.parse_args()
    t0 = time.time()
    d = Path(a.xds)
    sp = json.loads((d / "splits.json").read_text())
    ids = sp["train"] + sp["test"]
    out = d / "images_packed"
    out.mkdir(parents=True, exist_ok=True)
    index, nb = {}, 0
    with ThreadPoolExecutor(a.threads) as ex:  # one shard at a time, so memory stays at ~1 shard
        for k, lo in enumerate(range(0, len(ids), a.shard)):
            chunk = ids[lo:lo + a.shard]
            shard = dict(zip(chunk, ex.map(lambda i: (d / "images" / f"{i}.png").read_bytes(), chunk)))
            (out / f"shard_{k:03d}.pkl").write_bytes(pickle.dumps(shard, protocol=5))
            index.update({t: k for t in chunk})
            nb += sum(map(len, shard.values()))
            el = time.time() - t0
            n = lo + len(chunk)
            print(f"shard {k} ({n}/{len(ids)}) {nb / 1e9:.1f} GB {el:.0f}s {n / el:.0f} files/s", flush=True)
    (out / "index.json").write_text(json.dumps(index))
    t = time.time()
    s = pickle.loads((out / "shard_000.pkl").read_bytes())
    print("read-back", len(s), f"{sum(map(len, s.values())) / 1e9:.2f} GB in {time.time() - t:.1f}s", flush=True)
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
