import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm
# 1. 配置 hf-mirror 镜像与本地 /data/yxl 数据根目录
endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
repo_id = "RoboDojo-Benchmark/RoboDojo"
local_root = Path("/data/yxl/datasets/RoboDojo")
api = HfApi(endpoint=endpoint)
# 2. 获取 swap_blocks/arx_x5 下的所有文件列表，筛选非 HDF5 元文件 + 前 50 条 HDF5 轨迹
task_prefix = "data/RoboDojo/swap_blocks/arx_x5"
all_files = [
    f for f in api.list_repo_tree(repo_id, path_in_repo=task_prefix, repo_type="dataset", recursive=True)
    if getattr(f, "size", None) is not None
]
meta_files = [f for f in all_files if not f.path.endswith(".hdf5")]
hdf5_files = sorted([f for f in all_files if f.path.endswith(".hdf5")], key=lambda x: x.path)[:50]
target_files = meta_files + hdf5_files
total_gb = sum(f.size for f in target_files) / 1024**3
print(f"准备下载 {len(target_files)} 个文件 (共 {total_gb:.2f} GB) 到 {local_root} ...")
# 3. 逐个下载并实时显示总进度条与网速进度条
for f in tqdm(target_files, desc="swap_blocks 前50条轨迹下载进度", unit="ep"):
    hf_hub_download(
        repo_id=repo_id,
        filename=f.path,
        repo_type="dataset",
        endpoint=endpoint,
        local_dir=str(local_root),
    )
print("swap_blocks 前 50 条轨迹下载完成！")
