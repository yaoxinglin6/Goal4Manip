#!/usr/bin/env bash
set -uo pipefail
export OPENPI_DATA_HOME=/data/yxl/cache/openpi
for attempt in 1 2 3 4 5; do
  echo ">>> [pi05] Attempt $attempt: 下载 PaliGemma 分词器与 pi05_base 预训练权重..."
  if /data/yxl/conda_envs/pi05_venv/bin/python -u -c "
from openpi.shared import download
p1 = download.maybe_download(\"gs://big_vision/paligemma_tokenizer.model\", gs={\"token\": \"anon\"})
print(\"Tokenizer OK:\", p1)
p2 = download.maybe_download(\"gs://openpi-assets/checkpoints/pi05_base/params\")
print(\"pi05_base OK:\", p2)
"; then
    echo "OK" > /data/yxl/logs/done_pi05.flag
    echo ">>> [pi05] 全部下载完成！"
    exit 0
  fi
  sleep 5
done
echo "FAIL" > /data/yxl/logs/done_pi05.flag
exit 1
