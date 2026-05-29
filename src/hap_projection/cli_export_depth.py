from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import typer

from hap_projection.bag_reader import iter_synced_frames
from hap_projection.config import load_config, select_extrinsic
from hap_projection.projector import custom_msg_to_xyz, draw_projection

app = typer.Typer(add_completion=False)


def parse_source(value: str) -> tuple[str, str, str]:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise typer.BadParameter("Source must be name:topic:extrinsic")
    return parts[0], parts[1], parts[2]


def collect_source_groups(
    bag: Path,
    image_topic: str,
    lidar_topic: str,
    max_time_diff_sec: float,
    accumulate_frames: int,
    max_frames: int,
):
    group = []
    groups = []
    for frame in iter_synced_frames(bag, image_topic, lidar_topic, max_time_diff_sec):
        group.append(frame)
        if len(group) < accumulate_frames:
            continue
        groups.append(group)
        group = []
        if len(groups) >= max_frames:
            break
    return groups


def project_to_depth(
    xyz_lidar: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    min_depth: float,
    max_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz_cam = (R @ xyz_lidar.T + T.reshape(3, 1)).T
    z = xyz_cam[:, 2]
    valid = (z > min_depth) & (z < max_depth)
    xyz_cam = xyz_cam[valid]
    z = z[valid]
    uv = (xyz_cam[:, :2] / z[:, None]) @ K[:2, :2].T + K[:2, 2]
    uv = np.round(uv).astype(np.int32)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv[inside], z[inside], xyz_cam[inside]


def rasterize_depth(
    uv: np.ndarray,
    depth: np.ndarray,
    height: int,
    width: int,
    strategy: str,
) -> tuple[np.ndarray, np.ndarray]:
    buckets: dict[tuple[int, int], list[float]] = {}
    for (u, v), z in zip(uv, depth):
        buckets.setdefault((int(v), int(u)), []).append(float(z))

    depth_map = np.zeros((height, width), dtype=np.float32)
    count_map = np.zeros((height, width), dtype=np.uint16)
    for (v, u), values in buckets.items():
        count_map[v, u] = len(values)
        if strategy == "nearest":
            depth_map[v, u] = min(values)
        elif strategy == "median":
            depth_map[v, u] = float(np.median(values))
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    return depth_map, count_map


@app.command()
def export(
    bag: Path = typer.Option(..., exists=True, readable=True),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True, readable=True),
    output: Path = typer.Option(Path("outputs/depth_gt")),
    source: list[str] = typer.Option(
        None,
        help="Depth source as name:topic:extrinsic. Repeat to fuse sources.",
    ),
    max_frames: int = typer.Option(50, min=1),
    accumulate_frames: int = typer.Option(1, min=1),
    strategy: str = typer.Option("nearest", help="Depth conflict strategy: nearest or median."),
    save_images: bool = typer.Option(True, help="Save synchronized RGB images too."),
) -> None:
    cfg = load_config(config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "depth_png_mm").mkdir(exist_ok=True)
    (output / "depth_npy_m").mkdir(exist_ok=True)
    (output / "overlay").mkdir(exist_ok=True)
    if save_images:
        (output / "image").mkdir(exist_ok=True)

    if source:
        sources = source
        image_topic = cfg.bag.image_topic
    elif cfg.depth_gt is not None:
        sources = [f"{item.name}:{item.topic}:{item.extrinsic}" for item in cfg.depth_gt.sources]
        image_topic = cfg.depth_gt.image_topic
        accumulate_frames = cfg.depth_gt.accumulate_frames
        strategy = cfg.depth_gt.strategy
    else:
        sources = [f"hap:{cfg.bag.lidar_topic}:{cfg.projection.default_extrinsic}"]
        image_topic = cfg.bag.image_topic
    parsed_sources = [parse_source(item) for item in sources]
    source_groups = {
        name: collect_source_groups(
            bag,
            image_topic,
            topic,
            cfg.bag.max_time_diff_sec,
            accumulate_frames,
            max_frames,
        )
        for name, topic, _ in parsed_sources
    }
    frame_count = min(len(groups) for groups in source_groups.values())
    metadata = []

    for frame_idx in range(frame_count):
        anchor = next(iter(source_groups.values()))[frame_idx][0]
        all_uv = []
        all_depth = []
        source_stats = []

        for name, topic, extrinsic_name in parsed_sources:
            ext = select_extrinsic(cfg, extrinsic_name)
            group = source_groups[name][frame_idx]
            xyz = np.concatenate(
                [custom_msg_to_xyz(item.lidar_msg, stride=cfg.projection.point_stride) for item in group],
                axis=0,
            )
            uv, depth, _ = project_to_depth(
                xyz,
                ext.R_lidar_to_cam,
                ext.T_lidar_to_cam,
                cfg.camera.K,
                cfg.camera.width,
                cfg.camera.height,
                cfg.projection.min_depth_m,
                cfg.projection.max_depth_m,
            )
            all_uv.append(uv)
            all_depth.append(depth)
            source_stats.append(
                {
                    "name": name,
                    "topic": topic,
                    "extrinsic": extrinsic_name,
                    "raw_points": int(len(xyz)),
                    "projected_points": int(len(depth)),
                }
            )

        uv = np.concatenate(all_uv, axis=0)
        depth = np.concatenate(all_depth, axis=0)
        depth_map, count_map = rasterize_depth(uv, depth, cfg.camera.height, cfg.camera.width, strategy)
        depth_png = np.clip(depth_map * 1000.0, 0, np.iinfo(np.uint16).max).astype(np.uint16)

        stem = f"{frame_idx:06d}"
        cv2.imwrite(str(output / "depth_png_mm" / f"{stem}.png"), depth_png)
        np.save(output / "depth_npy_m" / f"{stem}.npy", depth_map)
        np.save(output / "depth_npy_m" / f"{stem}_counts.npy", count_map)
        overlay = draw_projection(anchor.image_bgr, uv, depth, radius=1)
        cv2.imwrite(str(output / "overlay" / f"{stem}.png"), overlay)
        if save_images:
            cv2.imwrite(str(output / "image" / f"{stem}.png"), anchor.image_bgr)

        valid_pixels = depth_map > 0
        metadata.append(
            {
                "frame": frame_idx,
                "image_time": anchor.image_time,
                "accumulate_frames": accumulate_frames,
                "strategy": strategy,
                "valid_depth_pixels": int(np.count_nonzero(valid_pixels)),
                "valid_depth_ratio": float(np.mean(valid_pixels)),
                "depth_png_mm": str(output / "depth_png_mm" / f"{stem}.png"),
                "depth_npy_m": str(output / "depth_npy_m" / f"{stem}.npy"),
                "image": str(output / "image" / f"{stem}.png") if save_images else None,
                "overlay": str(output / "overlay" / f"{stem}.png"),
                "sources": source_stats,
            }
        )

    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    typer.echo(f"Wrote {frame_count} depth frame(s) to {output}")


if __name__ == "__main__":
    app()
