"""Average saved road probabilities of several models (jobs/train_road.py probs_*.npz, jobs/road_probs.py) into one
npz in the train_road format (uint8 HxWx3: road, junction, end). The road channel is the mean over all inputs; the
junction / end channels are the mean over the inputs that have them (models trained with --kp 1), and a
main-road channel is added when every input has one (--major 1).

  python scripts/road_ensemble.py out.npz a.npz b.npz ...
"""
import sys

import numpy as np

out, paths = sys.argv[1], sys.argv[2:]
P = [np.load(p) for p in paths]
res = {}
for i in P[0].keys():
    arrs = [p[i] for p in P]
    road = np.mean([a[..., 0] if a.ndim == 3 else a for a in arrs], axis=0)
    kp = [a[..., 1:3] for a in arrs if a.ndim == 3 and a.shape[2] >= 3]
    kpm = np.mean(kp, axis=0) if kp else np.zeros(road.shape + (2,))
    main = [a[..., 3] for a in arrs if a.ndim == 3 and a.shape[2] >= 4]  # main roads (train_road.py --major)
    res[i] = np.dstack([road, kpm] + ([np.mean(main, axis=0)] if main and len(main) == len(arrs) else [])).round().astype(np.uint8)
np.savez_compressed(out, **res)
print(out, len(res), "tiles from", len(paths), "models;", sum(1 for a in [p[list(p.keys())[0]] for p in P] if a.ndim == 3 and a.shape[2] >= 3), "with keypoint channels")
