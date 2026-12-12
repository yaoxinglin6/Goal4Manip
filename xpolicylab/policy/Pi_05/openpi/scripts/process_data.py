import argparse
import dataclasses
import os
from pathlib import Path
import shutil
from typing import Any, Literal

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
from XPolicyLab.utils.load_file import load_json, load_yaml

ROOT_PATH = Path(__file__).parent.parent.parent.parent.parent

CAMERA_ALIASES = {
    "cam_head": "cam_high",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = False
    tolerance_s: float = 0.0001
    image_writer_processes: int = 0
    image_writer_threads: int = 16
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def _decode_jpeg_array(ds: h5py.Dataset) -> list[np.ndarray]:
    raw_list = ds[:]
    out = []
    for raw in raw_list:
        bgr = cv2.imdecode(np.frombuffer(bytes(raw), dtype=np.uint8), cv2.IMREAD_COLOR)
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out


def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    fps: int,
    mode: Literal["video", "image"] = "image",
    *,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    robot_action_dim_info: dict = None,
) -> LeRobotDataset:
    motors = [
        *[f"left_{i}" for i in range(robot_action_dim_info["arm_dim"][0])],
        *[f"left_ee_{i}" for i in range(robot_action_dim_info["ee_dim"][0])],
        *[f"right_{i}" for i in range(robot_action_dim_info["arm_dim"][1])],
        *[f"right_ee_{i}" for i in range(robot_action_dim_info["ee_dim"][1])],
    ]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        },
    }

    for camera_name in CAMERA_ALIASES.values():
        features[f"observation.images.{camera_name}"] = {
            "dtype": mode,
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        }

    output_path = Path(os.environ.get("HF_LEROBOT_HOME", str(HF_LEROBOT_HOME))) / repo_id
    if output_path.exists():
        shutil.rmtree(output_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=output_path,
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def load_data(ep_path: Path, default_instruction: str) -> dict[str, Any]:
    with h5py.File(ep_path, "r") as ep:
        left_state = np.concatenate(
            [
                ep["state/left_arm_joint_states"][:],
                ep["state/left_ee_joint_states"][:].reshape(-1, 1),
            ],
            axis=1,
        )
        right_state = np.concatenate(
            [
                ep["state/right_arm_joint_states"][:],
                ep["state/right_ee_joint_states"][:].reshape(-1, 1),
            ],
            axis=1,
        )
        state = np.concatenate([left_state, right_state], axis=1).astype(np.float32)

        left_act = np.concatenate(
            [
                ep["action/left_arm_joint_states"][:],
                ep["action/left_ee_joint_states"][:].reshape(-1, 1),
            ],
            axis=1,
        )
        right_act = np.concatenate(
            [
                ep["action/right_arm_joint_states"][:],
                ep["action/right_ee_joint_states"][:].reshape(-1, 1),
            ],
            axis=1,
        )
        action = np.concatenate([left_act, right_act], axis=1).astype(np.float32)

        images = {}
        for source_name, output_name in CAMERA_ALIASES.items():
            if source_name in ep["vision"]:
                images[output_name] = _decode_jpeg_array(ep["vision"][source_name]["colors"])

        instr = default_instruction
        if "instruction" in ep:
            val = ep["instruction"][()]
            if isinstance(val, bytes):
                val = val.decode("utf-8")
            elif isinstance(val, np.ndarray) and val.size > 0:
                v0 = val.flat[0]
                val = v0.decode("utf-8") if isinstance(v0, bytes) else str(v0)
            instr = str(val)

    return {
        "images": images,
        "state": state,
        "action": action,
        "instruction": instr,
    }


def main():
    parser = argparse.ArgumentParser(description="Convert RoboDojo HDF5 episodes to LeRobot dataset.")
    parser.add_argument("bench_name", type=str)
    parser.add_argument("ckpt_name", type=str)
    parser.add_argument("env_cfg_type", type=str)
    parser.add_argument("action_type", type=str)
    parser.add_argument("expert_data_num", type=str, nargs="?", default=None)
    parser.add_argument("raw_task_dirs", type=str, nargs="?", default=None)
    parser.add_argument("--mode", type=str, choices=["video", "image"], default="image")
    parser.add_argument(
        "--instruction",
        type=str,
        default="Swap the two blocks using the empty mat, pressing the button after each move.",
    )
    args = parser.parse_args()

    repo_id = f"{args.bench_name}-{args.ckpt_name}-{args.env_cfg_type}-{args.action_type}"
    expert_data_num = None
    raw_task_dirs_arg = args.raw_task_dirs
    if args.expert_data_num is not None:
        try:
            expert_data_num = int(args.expert_data_num)
        except ValueError:
            raw_task_dirs_arg = args.expert_data_num
    raw_task_dirs = [item.strip() for item in (raw_task_dirs_arg or args.ckpt_name).split(",") if item.strip()]

    env_cfg = load_yaml(os.path.join(ROOT_PATH, "./env_cfg", f"{args.env_cfg_type}.yml"))
    robot_type = env_cfg["config"]["robot"]
    robot_action_dim_info = load_json(os.path.join(ROOT_PATH, "env_cfg/robot", "_robot_info.json"))[robot_type]

    dataset = create_empty_dataset(
        repo_id=repo_id,
        robot_type=robot_type,
        fps=50,
        mode=args.mode,
        dataset_config=DEFAULT_DATASET_CONFIG,
        robot_action_dim_info=robot_action_dim_info,
    )

    episode_files = []
    for raw_task_dir in raw_task_dirs:
        load_data_dir = Path(ROOT_PATH) / "data" / str(args.bench_name) / raw_task_dir / str(args.env_cfg_type)
        task_episode_files = sorted(load_data_dir.glob("data/episode_*.hdf5"))
        if not task_episode_files:
            task_episode_files = sorted(load_data_dir.glob("*.hdf5"))
        episode_files.extend(task_episode_files)
    if expert_data_num is not None:
        episode_files = episode_files[:expert_data_num]

    for ep_file in tqdm(episode_files, desc="Converting HDF5 -> LeRobot", unit="ep"):
        data = load_data(ep_file, args.instruction)
        num_frames = data["state"].shape[0]
        for i in range(num_frames):
            frame = {
                "observation.state": data["state"][i],
                "action": data["action"][i],
                "task": data["instruction"],
            }
            for camera_name, images in data["images"].items():
                frame[f"observation.images.{camera_name}"] = images[i]
            dataset.add_frame(frame)
        dataset.save_episode()
        tqdm.write(f"Converted {ep_file.name} ({num_frames} frames)")

    if hasattr(dataset, "finalize"):
        dataset.finalize()
    print(f"Successfully finalized LeRobot dataset: {repo_id} ({len(episode_files)} episodes)")


if __name__ == "__main__":
    main()
