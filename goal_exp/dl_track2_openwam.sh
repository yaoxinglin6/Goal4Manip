#!/usr/bin/env bash
set -uo pipefail
export HF_HUB_DISABLE_PROGRESS_BARS=0

ok_wan=0
for attempt in 1 2 3 4 5; do
  echo ">>> [Wan2.2] Attempt $attempt: 收尾下载 Wan2.2-TI2V-5B..."
  if HF_ENDPOINT=https://hf-mirror.com /data/yxl/miniconda3/bin/hf download Wan-AI/Wan2.2-TI2V-5B \
      --max-workers 8 \
      --local-dir /data/yxl/checkpoints/Wan2.2-TI2V-5B; then
    ok_wan=1
    break
  fi
  sleep 5
done
[ "$ok_wan" -eq 1 ] || { echo "FAIL_WAN" > /data/yxl/logs/done_openwam.flag; exit 1; }

ok_wam=0
for ep in https://huggingface.co https://hf-mirror.com https://hf-mirror.com https://hf-mirror.com; do
  echo ">>> [OpenWAM] 使用源 $ep 下载 OpenWAM-Alpha-Pretrain-Foundation-Model..."
  if HF_ENDPOINT="$ep" /data/yxl/miniconda3/bin/hf download OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model \
      --max-workers 8 \
      --local-dir /data/yxl/checkpoints/OpenWAM-Alpha-Pretrain-Foundation-Model; then
    ok_wam=1
    break
  fi
  sleep 5
done

if [ "$ok_wam" -eq 1 ]; then
  echo "OK" > /data/yxl/logs/done_openwam.flag
  echo ">>> [OpenWAM] 权重全部下载完成！"
  exit 0
else
  echo "FAIL_WAM" > /data/yxl/logs/done_openwam.flag
  exit 1
fi
