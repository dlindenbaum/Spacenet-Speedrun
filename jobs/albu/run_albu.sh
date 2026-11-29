#!/bin/bash
# Faithful rerun of albu's winning SpaceNet 3 solution (github.com/SpaceNetChallenge/RoadDetector, albu-solution),
# source UNMODIFIED, on our split: train on our non-test tiles, predict our 599 test tiles with his 4-fold
# ensemble and his graph post-processing. Only the 2018 environment is replaced:
#   * PyTorch 0.3.0 / CUDA 8 cannot drive current GPUs -> PyTorch 1.10.2 / CUDA 11.3, the newest release for his
#     Python 3.6. shim/sitecustomize.py restores 0.3's scalar semantics; `volatile=True` is a no-op in 1.10
#     (evaluation builds graphs, results unchanged).
#   * conda GDAL/geopandas of today's conda-forge for Python 3.6; osmnx replaced by shim/osmnx.py (one function);
#     his pins kept for networkx 1.11 and scipy 1.0.0; numpy 1.17 (the range both scipy 1.0.0 and PyTorch 1.10 import under), so scikit-image 0.14.5
#     (0.13.1 cannot import under numpy >= 1.16; same skeletonize / remove_small_objects algorithms)
#     and numba 0.53 instead of 1.13 / 0.36.
# Stages (HF Jobs, image python:3.11-bookworm, volumes /sn2 = dataset, /out = bucket):
#   bash /sn2/albu/run_albu.sh prep            CPU: stage data, his create_spacenet_masks.py -> /out/albu/wdata_*.tar
#   bash /sn2/albu/run_albu.sh fold N          GPU: his train_eval.py --fold=N --training -> /out/albu/weights
#   bash /sn2/albu/run_albu.sh test            GPU: his test.sh steps -> /out/albu/submission.txt
#   bash /sn2/albu/run_albu.sh smoke           GPU: all stages on a few tiles with a 1-epoch copy of his config
set -euo pipefail
STAGE=$1; FOLD=${2:-}
OUT=/out/albu; [ "$STAGE" = smoke ] && OUT=/out/albu_smoke
mkdir -p $OUT /wdata /results /data
ln -sfn /results /results/results  # his evaluator writes /results/<run>_test, his merge_preds.py and skeleton.py read /results/results/<run>_test
exec > >(tee -a $OUT/log_${STAGE}${FOLD}.txt) 2>&1
echo "== $(date) $STAGE $FOLD"

# ---- environment
cd /tmp && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
export MAMBA_ROOT_PREFIX=/opt/mamba
/tmp/bin/micromamba create -y -q -n albu -c conda-forge python=3.6 gdal geopandas numpy=1.17 rtree pip git >/dev/null
export PATH=/opt/mamba/envs/albu/bin:$PATH
export PROJ_LIB=/opt/mamba/envs/albu/share/proj GDAL_DATA=/opt/mamba/envs/albu/share/gdal
export LD_LIBRARY_PATH=/opt/mamba/envs/albu/lib:${LD_LIBRARY_PATH:-}  # as his Dockerfile (ENV LD_LIBRARY_PATH /miniconda/lib)
ls /opt/mamba/envs/albu/lib | grep -i spatialindex | head -3 || echo 'no libspatialindex in env'
pip install -q torch==1.10.2+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
apt-get update -qq && apt-get install -y -qq --no-install-recommends libglib2.0-0 libsm6 libxrender1 libxext6 >/dev/null
# OpenCV as of his run (Jan 2018): imwrite converts float arrays to 8-bit, which his merge_preds.py -> skeleton.py relies on
pip install -q scipy==1.0.0 scikit-image==0.14.5 numba==0.53.1 opencv-python==3.4.0.12 tqdm \
  tensorboardX protobuf==3.19.6 utm decorator==4.4.2
pip install -q --no-deps networkx==1.11
git clone -q https://github.com/SpaceNetChallenge/RoadDetector /tmp/rd
git -C /tmp/rd checkout -q 0a7391f546ab20c873dc6744920deef22c21ef3e
echo "albu code commit: $(git -C /tmp/rd rev-parse HEAD)"
mkdir -p /opt/app && cp -r /tmp/rd/albu-solution/src /opt/app/src
export PYTHONPATH=/sn2/albu/shim MPLBACKEND=Agg
python -c "import cv2, torch, skimage, networkx, scipy, numpy, osgeo.gdal as g, geopandas; print('cv2', cv2.__version__, 'torch', torch.__version__, torch.cuda.is_available(), 'skimage', skimage.__version__, 'nx', networkx.__version__, 'scipy', scipy.__version__, 'numpy', numpy.__version__, 'gdal', g.__version__, 'geopandas', geopandas.__version__)"
mkdir -p /root/.torch/models  # as his Dockerfile: pre-download the ImageNet ResNet34
curl -Ls https://download.pytorch.org/models/resnet34-333f7ec4.pth -o /root/.torch/models/resnet34-333f7ec4.pth
cd /opt/app/src
CFG=resnet34_512_02_02.json; NAME=2m_4fold_512_30e_d0.2_g0.2

prep() {  # $1 = tile limit (0 = all)
  python /sn2/albu/stage_data.py --root /data --limit $1
  python create_spacenet_masks.py /data/train/AOI_*_Roads_Train --training > /tmp/masks_train.log 2>&1 || { tail -30 /tmp/masks_train.log; exit 1; }
  python create_spacenet_masks.py /data/test/AOI_*_Roads_Test_Public > /tmp/masks_test.log 2>&1 || { tail -30 /tmp/masks_test.log; exit 1; }
  echo "wdata: $(ls /wdata/train/images | wc -l) train images, $(ls /wdata/train/masks2m | wc -l) masks, $(ls /wdata/test/images | wc -l) test images"
  python - <<'PY'
import cv2, glob, numpy as np
ms = sorted(glob.glob("/wdata/train/masks2m/*.png"))[:200]
print("mean road fraction of first masks: %.4f" % np.mean([(cv2.imread(m, 0) > 0).mean() for m in ms]))
PY
}
sync_weights() { mkdir -p $OUT/weights; cp -f /results/weights/$NAME/fold${1}_*.pth $OUT/weights/ 2>/dev/null || true; }

case $STAGE in
env) echo env ok ;;
prep)
  prep 0
  tar -cf $OUT/wdata_train.tar -C /wdata train && tar -cf $OUT/wdata_test.tar -C /wdata test ;;
fold)
  tar -xf $OUT/wdata_train.tar -C /wdata
  mkdir -p /results/weights/$NAME && cp -f $OUT/weights/fold${FOLD}_checkpoint.pth /results/weights/$NAME/ 2>/dev/null || true  # his resume
  ( while sleep 600; do sync_weights $FOLD; done ) &
  python train_eval.py $CFG --fold=$FOLD --training 2>&1 | tr '\r' '\n' | grep -E --line-buffered "100%|resum|Error|Traceback|error|  File|^\{" | awk 'NR%1==0' 
  sync_weights $FOLD; ls -la $OUT/weights ;;
test)
  tar -xf $OUT/wdata_test.tar -C /wdata
  mkdir -p /results/weights/$NAME && cp $OUT/weights/fold*_best.pth /results/weights/$NAME/
  python train_eval.py $CFG 2>&1 | tr '\r' '\n' | grep -E "100%|Error|Traceback|  File" || true
  python merge_preds.py
  python skeleton.py $OUT/submission
  mkdir -p $OUT/merged && cp /results/results/${NAME}_test/merged/*.tif $OUT/merged/
  wc -l $OUT/submission.txt; head -3 $OUT/submission.txt ;;
smoke)
  prep 10
  sed -e 's/"nb_epoch": 30/"nb_epoch": 1/' -e 's/"lr_steps": \[20, 25\]/"lr_steps": [1, 2]/' $CFG > /tmp/smoke.json
  for f in 0 1 2 3; do python train_eval.py /tmp/smoke.json --fold=$f --training 2>&1 | tr '\r' '\n' | grep -E "100%|Error|Traceback|  File" | tail -4; done
  python train_eval.py /tmp/smoke.json 2>&1 | tr '\r' '\n' | grep -E "100%|Error|Traceback|  File" | tail -4
  python merge_preds.py && python skeleton.py $OUT/submission
  wc -l $OUT/submission.txt; head -3 $OUT/submission.txt ;;
esac
echo "== $(date) done $STAGE $FOLD"
