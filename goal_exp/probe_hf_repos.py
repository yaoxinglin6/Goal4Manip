import os
from huggingface_hub import HfApi
from tqdm import tqdm
# 1. 使用 hf-mirror 镜像初始化 HuggingFace API 客户端
endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
print(f"连接镜像源: {endpoint}")
api = HfApi(endpoint=endpoint)
# 2. 搜索 RoboDojo 相关数据集仓库（确认是单一大库还是按任务拆分的子库）
ds_list = list(api.list_datasets(search="RoboDojo"))
print(f"\n=== 搜索到 RoboDojo 相关数据集 ({len(ds_list)} 个) ===")
for ds in ds_list[:15]:
    print(" ", ds.id)
# 3. 扫描主数据集一级与二级目录，定位 swap_blocks 数据与仿真资产路径
target_repo = "RoboDojo-Benchmark/RoboDojo"
try:
    root_items = list(api.list_repo_tree(target_repo, repo_type="dataset", recursive=False))
    print(f"\n=== {target_repo} 一级目录结构 ===")
    dirs = []
    for item in root_items:
        is_dir = item.__class__.__name__ == "RepoFolder"
        size_str = "" if is_dir else f" ({getattr(item, 'size', 0) / 1024**2:.1f} MB)"
        print(f"  [{'DIR ' if is_dir else 'FILE'}] {item.path}{size_str}")
        if is_dir:
            dirs.append(item.path)
    print("\n=== 扫描二级目录查找 swap_blocks 与资产文件 ===")
    for d in tqdm(dirs, desc="目录扫描进度"):
        sub_items = list(api.list_repo_tree(target_repo, path_in_repo=d, repo_type="dataset", recursive=False))
        sample_names = [x.path for x in sub_items[:5]]
        print(f"  {d}/ (共 {len(sub_items)} 项, 示例: {sample_names})")
        for x in sub_items:
            if "swap" in x.path.lower() or "asset" in x.path.lower():
                sz = f" ({getattr(x, 'size', 0) / 1024**2:.1f} MB)" if getattr(x, "size", None) else ""
                print(f"    -> 命中: {x.path}{sz}")
except Exception as e:
    print(f"访问 {target_repo} 出错: {e}")
# 4. 顺便查询 OpenWAM 官方开源模型权重仓库名称
wam_models = list(api.list_models(search="OpenWAM"))
print(f"\n=== OpenWAM 相关权重仓库 ({len(wam_models)} 个) ===")
for m in wam_models[:10]:
    print(" ", m.id)
