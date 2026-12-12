#!/usr/bin/env bash
set -uo pipefail
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_PROGRESS_BARS=0

ok_swap=0
for attempt in 1 2 3 4 5; do
  echo ">>> [swap_blocks] Attempt $attempt: 续传前 50 条 HDF5 轨迹..."
  if /data/yxl/miniconda3/bin/hf download RoboDojo-Benchmark/RoboDojo \
      --repo-type dataset \
      --include "data/RoboDojo/swap_blocks/arx_x5/data/episode_00000[0-4][0-9].hdf5" \
      --max-workers 8 \
      --local-dir /data/yxl/datasets/RoboDojo; then
    ok_swap=1
    break
  fi
  sleep 5
done
[ "$ok_swap" -eq 1 ] || { echo "FAIL_SWAP" > /data/yxl/logs/done_robodojo.flag; exit 1; }

ok_assets=0
for attempt in 1 2 3 4 5 6 7 8; do
  echo ">>> [Assets] Attempt $attempt: 断点续传 RoboDojo Assets..."
  if /data/yxl/miniconda3/bin/hf download RoboDojo-Benchmark/RoboDojo \
      --repo-type dataset \
      --include "Assets/**" \
      --max-workers 8 \
      --local-dir /data/yxl/datasets/RoboDojo; then
    ok_assets=1
    break
  fi
  sleep 5
done
[ "$ok_assets" -eq 1 ] || { echo "FAIL_ASSETS" > /data/yxl/logs/done_robodojo.flag; exit 1; }

ln -sfn /data/yxl/datasets/RoboDojo/Assets /data/yxl/repos/RoboDojo/Assets
echo "OK" > /data/yxl/logs/done_robodojo.flag
echo ">>> [RoboDojo] swap_blocks 与 Assets 全部下载完成！"
