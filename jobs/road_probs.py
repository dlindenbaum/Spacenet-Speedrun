# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "scipy", "networkx", "pandas", "numpy", "pillow",
# ]
# ///
"""HF Job (GPU): dump a jobs/train_multi.py model's road probabilities at native resolution (uint8), for the tune
and test tiles of SN3 / SN5, so graph extraction can be developed on CPU (scripts/road_extract_dev.py) without
retraining. Output: <out>/<run>/road_probs_native_<ds>_<split>.npz
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

AOIS = {"sn3": ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"],
        "sn5": ["AOI_7_Moscow", "AOI_8_Mumbai"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--road_root", default="/out")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--run", required=True, help="run folder holding model.pt")
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--sets", default="sn3:road_tune,sn3:road_test")
    a = ap.parse_args()
    root, rr = Path(a.data), Path(a.road_root)
    sys.path.insert(0, str(root / "code"))
    import train_multi as TM  # noqa  (code/train_multi.py in the dataset)
    import segmentation_models_pytorch as smp

    model = smp.Unet(encoder_name=a.encoder, encoder_weights=None, classes=4)
    model.load_state_dict(torch.load(Path(a.out) / a.run / "model.pt", map_location="cpu"))
    model = model.cuda().to(memory_format=torch.channels_last).eval()
    splits = {"sn3": json.loads((root / "sn3" / "joint_split.json").read_text()),
              "sn5": json.loads((rr / "sn5" / "split.json").read_text())}
    for item in a.sets.split(","):
        ds, sp = item.split(":")
        ids = splits[ds][sp]
        shard, where = {}, {}
        for aoi in AOIS[ds]:
            d = rr / ds / "shards"
            local = Path("/tmp") / f"{ds}_{aoi}.npy"
            if not local.exists():
                os.system(f"cp {d / f'{aoi}.npy'} {local}")
            shard[aoi] = np.load(local, mmap_mode="r")
            for k, i in enumerate(json.loads((d / f"{aoi}.json").read_text())):
                where[i] = (aoi, k)
        out, t0 = {}, time.time()
        for n, i in enumerate(ids):
            aoi, k = where[i]
            img = np.ascontiguousarray(shard[aoi][k])
            p = TM.predict(model, img)[3].astype(np.float32)
            p = cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
            out[i] = (np.clip(p, 0, 1) * 255).round().astype(np.uint8)
            if (n + 1) % 100 == 0:
                print(time.strftime("%H:%M:%S"), ds, sp, n + 1, "/", len(ids), f"{time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(Path(a.out) / a.run / f"road_probs_native_{ds}_{sp}.npz", **out)
        print("saved", ds, sp, len(out), flush=True)


if __name__ == "__main__":
    main()
