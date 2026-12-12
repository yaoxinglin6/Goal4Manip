import os
import sys
import subprocess
import urllib.parse
from pathlib import Path
from huggingface_hub import HfApi


def sync_hf_subset(
    repo_id: str,
    repo_type: str,
    path_in_repo: str | None,
    local_base: Path,
    strip_prefix: str = "",
    filter_fn=None,
    jobs: int = 8,
) -> bool:
    # 1. 连接 hf-mirror 获取远端真实文件与精确字节大小列表
    api = HfApi(endpoint="https://hf-mirror.com")
    kwargs = {"repo_id": repo_id, "repo_type": repo_type, "recursive": True}
    if path_in_repo:
        kwargs["path_in_repo"] = path_in_repo
    print(f">>> [{repo_id}] 正在获取远端文件清单 ({path_in_repo or 'ROOT'})...", flush=True)
    remote_files = [
        f
        for f in api.list_repo_tree(**kwargs)
        if getattr(f, "size", None) is not None and (filter_fn is None or filter_fn(f.path))
    ]
    url_prefix = "datasets/" if repo_type == "dataset" else ""
    safe_repo = repo_id.replace("/", "_")
    safe_sub = path_in_repo.replace("/", "_") if path_in_repo else "root"

    # 2. 多轮断点续传 + 逐文件精确字节数校验
    for attempt in range(1, 8):
        todo = []
        todo_bytes = 0
        for f in remote_files:
            rel = (
                f.path[len(strip_prefix) :].lstrip("/")
                if (strip_prefix and f.path.startswith(strip_prefix))
                else f.path
            )
            dst = local_base / rel
            aria_ctrl = Path(str(dst) + ".aria2")
            if dst.exists() and not aria_ctrl.exists() and dst.stat().st_size == f.size:
                continue
            todo.append((f.path, f.size, dst))
            todo_bytes += f.size

        done_cnt = len(remote_files) - len(todo)
        print(
            f">>> [{repo_id}] 第 {attempt} 轮校验: 已完成 {done_cnt}/{len(remote_files)} 个文件, "
            f"待下载 {len(todo)} 个 ({todo_bytes / 1024**3:.2f} GB)",
            flush=True,
        )
        if not todo:
            return True

        manifest = Path(f"/data/yxl/logs/aria2_{safe_repo}_{safe_sub}.txt")
        lines = []
        for rpath, _, dst in todo:
            dst.parent.mkdir(parents=True, exist_ok=True)
            quoted = urllib.parse.quote(rpath, safe="/")
            url = f"https://hf-mirror.com/{url_prefix}{repo_id}/resolve/main/{quoted}"
            lines.append(f"{url}\n  dir={dst.parent}\n  out={dst.name}\n")
        manifest.write_text("".join(lines))

        # 3. 调用 aria2c 16 连接分片并发下载，实时打印进度摘要
        cmd = [
            "aria2c",
            "-c",
            "-x",
            "16",
            "-s",
            "16",
            "-j",
            str(jobs),
            "-k",
            "1M",
            "--file-allocation=none",
            "--max-tries=5",
            "--retry-wait=3",
            "--connect-timeout=15",
            "--timeout=30",
            "--console-log-level=warn",
            "--summary-interval=15",
            f"--input-file={manifest}",
        ]
        subprocess.run(cmd, check=False)

    # 4. 最终完整性校验
    missing = []
    for f in remote_files:
        rel = (
            f.path[len(strip_prefix) :].lstrip("/")
            if (strip_prefix and f.path.startswith(strip_prefix))
            else f.path
        )
        dst = local_base / rel
        if not dst.exists() or Path(str(dst) + ".aria2").exists() or dst.stat().st_size != f.size:
            missing.append(f.path)
    if missing:
        print(f"[ERROR] 仍有 {len(missing)} 个文件未完成: {missing[:5]}", flush=True)
        return False
    return True


def main():
    track = sys.argv[1]
    if track == "pi05":
        ok = sync_hf_subset(
            repo_id="robotgeneralist/openpi_checkpoint_mirrors2",
            repo_type="model",
            path_in_repo="pi05_base/params",
            local_base=Path("/data/yxl/cache/openpi/openpi-assets/checkpoints"),
            jobs=8,
        )
        Path("/data/yxl/logs/done_pi05.flag").write_text("OK" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    elif track == "openwam":
        ok1 = sync_hf_subset(
            repo_id="Wan-AI/Wan2.2-TI2V-5B",
            repo_type="model",
            path_in_repo=None,
            local_base=Path("/data/yxl/checkpoints/Wan2.2-TI2V-5B"),
            jobs=8,
        )
        ok2 = sync_hf_subset(
            repo_id="OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model",
            repo_type="model",
            path_in_repo=None,
            local_base=Path("/data/yxl/checkpoints/OpenWAM-Alpha-Pretrain-Foundation-Model"),
            jobs=4,
        )
        ok = ok1 and ok2
        Path("/data/yxl/logs/done_openwam.flag").write_text("OK" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    elif track == "robodojo":
        def is_first_50(p: str) -> bool:
            if not p.endswith(".hdf5"):
                return True
            name = Path(p).stem
            idx = int(name.split("_")[-1])
            return idx < 50

        ok1 = sync_hf_subset(
            repo_id="RoboDojo-Benchmark/RoboDojo",
            repo_type="dataset",
            path_in_repo="data/RoboDojo/swap_blocks/arx_x5",
            local_base=Path("/data/yxl/datasets/RoboDojo"),
            filter_fn=is_first_50,
            jobs=8,
        )
        ok2 = sync_hf_subset(
            repo_id="RoboDojo-Benchmark/RoboDojo",
            repo_type="dataset",
            path_in_repo="Assets",
            local_base=Path("/data/yxl/datasets/RoboDojo"),
            jobs=24,
        )
        if ok2:
            assets_link = Path("/data/yxl/repos/RoboDojo/Assets")
            if assets_link.is_symlink() or not assets_link.exists():
                assets_link.unlink(missing_ok=True)
                assets_link.symlink_to("/data/yxl/datasets/RoboDojo/Assets")
        ok = ok1 and ok2
        Path("/data/yxl/logs/done_robodojo.flag").write_text("OK" if ok else "FAIL")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
