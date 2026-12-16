#!/usr/bin/env python3
# Apply idempotent PPU compatibility patches to the generated RoboTwin tree.

from __future__ import annotations

import argparse
from pathlib import Path


def replace_original_or_verify(path: Path, original: str, patched: str, label: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if patched in text:
        return False
    if original not in text:
        raise RuntimeError(f"{label}: neither original nor patched block found in {path}")
    path.write_text(text.replace(original, patched, 1), encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("robotwin_root", type=Path)
    args = parser.parse_args()
    robotwin_root = args.robotwin_root.resolve()

    changed = []
    base_task = robotwin_root / "envs/_base_task.py"
    if replace_original_or_verify(
        base_task,
        '''        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser("oidn")
''',
        '''        if os.environ.get("ROBOTWIN_DISABLE_RAY_TRACING", "0") == "1":
            sapien.render.set_camera_shader_dir("default")
            sapien.render.set_ray_tracing_samples_per_pixel(1)
            sapien.render.set_ray_tracing_path_depth(1)
            sapien.render.set_ray_tracing_denoiser("none")
        else:
            sapien.render.set_camera_shader_dir("rt")
            sapien.render.set_ray_tracing_samples_per_pixel(32)
            sapien.render.set_ray_tracing_path_depth(8)
            sapien.render.set_ray_tracing_denoiser("oidn")
''',
        "ray-tracing switch",
    ):
        changed.append(base_task)

    save_file = robotwin_root / "envs/utils/save_file.py"
    if replace_original_or_verify(
        save_file,
        "import open3d as o3d\n",
        "o3d = None\n",
        "save_file optional open3d",
    ):
        changed.append(save_file)
    if replace_original_or_verify(
        save_file,
        "def save_pcd(save_path, pcd_arr, color=False):\n    ensure_dir(save_path)\n",
        "def save_pcd(save_path, pcd_arr, color=False):\n    global o3d\n    if o3d is None:\n        import open3d as o3d\n    ensure_dir(save_path)\n",
        "save_pcd lazy open3d",
    ):
        changed.append(save_file)

    camera = robotwin_root / "envs/camera/camera.py"
    if replace_original_or_verify(
        camera,
        "import open3d as o3d\n",
        "o3d = None\n",
        "camera unused open3d",
    ):
        changed.append(camera)

    if changed:
        print("Applied PPU RoboTwin runtime patches:")
        for path in dict.fromkeys(changed):
            print(f"  {path}")
    else:
        print(f"PPU RoboTwin runtime patches already present: {robotwin_root}")


if __name__ == "__main__":
    main()
