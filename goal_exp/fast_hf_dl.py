import os
import time
import subprocess
import argparse
from pathlib import Path
from huggingface_hub import HfApi

parser = argparse.ArgumentParser()
parser.add_argument('--repo-id', required=True)
parser.add_argument('--repo-type', default='model', choices=['model', 'dataset'])
parser.add_argument('--prefix', default='')
parser.add_argument('--local-dir', required=True)
parser.add_argument('--limit', type=int, default=0)
args = parser.parse_args()

endpoint = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com').rstrip('/')
api = HfApi(endpoint=endpoint)
print(f'查询文件列表: {args.repo_id} ({args.prefix or "全库"}) ...', flush=True)
items = [
    f for f in api.list_repo_tree(
        args.repo_id, path_in_repo=args.prefix or None, repo_type=args.repo_type, recursive=True
    )
    if getattr(f, 'size', None) is not None
]
items.sort(key=lambda x: x.path)
if args.limit > 0:
    meta = [f for f in items if not f.path.endswith('.hdf5')]
    hdf5 = [f for f in items if f.path.endswith('.hdf5')][: args.limit]
    items = meta + hdf5

url_prefix = f'{endpoint}/datasets/{args.repo_id}/resolve/main' if args.repo_type == 'dataset' else f'{endpoint}/{args.repo_id}/resolve/main'
local_root = Path(args.local_dir)
list_file = Path('/data/yxl/logs') / f'aria2_{args.repo_id.replace("/", "_")}_{args.prefix.replace("/", "_")}.txt'
list_file.parent.mkdir(parents=True, exist_ok=True)

for attempt in range(1, 10):
    pending = []
    for f in items:
        dest = local_root / f.path
        aria2_ctrl = Path(str(dest) + '.aria2')
        if not dest.exists() or aria2_ctrl.exists() or dest.stat().st_size != f.size:
            pending.append(f)

    if not pending:
        print(f'校验通过：全部 {len(items)} 个文件已 100% 完整落盘！', flush=True)
        break

    rem_gb = sum(f.size for f in pending) / 1024**3
    print(f'\n[第 {attempt} 轮] 待下载/续传: {len(pending)}/{len(items)} 个文件 (关联总体积 {rem_gb:.2f} GB)...', flush=True)

    with list_file.open('w') as fp:
        for f in pending:
            dest = local_root / f.path
            fp.write(f'{url_prefix}/{f.path}\n')
            fp.write(f'  dir={dest.parent}\n')
            fp.write(f'  out={dest.name}\n')

    subprocess.run([
        'aria2c',
        '-i', str(list_file),
        '-c',
        '-j', '4',
        '-x', '8',
        '-s', '8',
        '-k', '1M',
        '--file-allocation=none',
        '--max-tries=5',
        '--retry-wait=3',
        '--console-log-level=error',
        '--summary-interval=3',
    ], check=False)
    time.sleep(2)
