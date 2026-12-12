#!/usr/bin/env bash
set -e
source ~/.bashrc
[ -f /data/yxl/config/network_env.sh ] && source /data/yxl/config/network_env.sh
export HF_HUB_DISABLE_XET=1

# 1. 如果终端 pts/30 的 Wan2.2 正在下载，排队等待它先独占跑完，避免抢占代理连接池
while pgrep -u yaoxinglin -f 'Wan-AI/Wan2.2-TI2V-5B' >/dev/null 2>&1; do
    cur_sz=$(du -sh /data/yxl/checkpoints/Wan2.2-TI2V-5B 2>/dev/null | awk '{print $1}')
    echo "[$(date +%H:%M:%S)] 等待当前 Wan2.2-TI2V-5B 下载完成 (当前已下: $cur_sz)..."
    sleep 15
done

# 2. 续传补齐 swap_blocks 前 50 条轨迹（前 22 条已完成，仅补剩余部分）
echo '>>> [队列 1/3] 续传补齐 swap_blocks 前 50 条轨迹...'
/data/yxl/miniconda3/bin/python /data/yxl/repos/goal_exp/fast_hf_dl.py   --repo-id RoboDojo-Benchmark/RoboDojo   --repo-type dataset   --prefix data/RoboDojo/swap_blocks/arx_x5   --local-dir /data/yxl/datasets/RoboDojo   --limit 50

# 3. 下载 OpenWAM-Alpha-Pretrain-Foundation-Model 权重
echo '>>> [队列 2/3] 下载 OpenWAM-Alpha-Pretrain-Foundation-Model 权重...'
/data/yxl/miniconda3/bin/python /data/yxl/repos/goal_exp/fast_hf_dl.py   --repo-id OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model   --repo-type model   --local-dir /data/yxl/checkpoints/OpenWAM-Alpha-Pretrain-Foundation-Model

# 4. 下载 RoboDojo 仿真资产 Assets
echo '>>> [队列 3/3] 下载 RoboDojo 仿真资产 Assets...'
/data/yxl/miniconda3/bin/python /data/yxl/repos/goal_exp/fast_hf_dl.py   --repo-id RoboDojo-Benchmark/RoboDojo   --repo-type dataset   --prefix Assets   --local-dir /data/yxl/datasets/RoboDojo

echo '>>> 全部数据与权重队列下载完成！'
