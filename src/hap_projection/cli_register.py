from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from hap_projection.bag_reader import iter_synced_frames
from hap_projection.config import load_config, select_extrinsic
from hap_projection.projector import custom_msg_to_xyz
from hap_projection.registration import apply_transform, point_to_point_icp, voxel_downsample

app = typer.Typer(add_completion=False)


def rotation_angle_deg(R: np.ndarray) -> float:
    value = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(value, -1.0, 1.0))))


def implied_source_to_target(source_ext, target_ext) -> tuple[np.ndarray, np.ndarray]:
    R = target_ext.R_lidar_to_cam.T @ source_ext.R_lidar_to_cam
    t = target_ext.R_lidar_to_cam.T @ (source_ext.T_lidar_to_cam - target_ext.T_lidar_to_cam)
    return R, t


def collect_points(
    bag: Path,
    config,
    topic: str,
    max_groups: int,
    accumulate_frames: int,
    point_stride: int,
) -> np.ndarray:
    group = []
    clouds = []
    for frame in iter_synced_frames(
        bag_path=bag,
        image_topic=config.bag.image_topic,
        lidar_topic=topic,
        max_time_diff_sec=config.bag.max_time_diff_sec,
    ):
        group.append(frame)
        if len(group) < accumulate_frames:
            continue
        for item in group:
            xyz = custom_msg_to_xyz(item.lidar_msg, stride=point_stride)
            distance = np.linalg.norm(xyz, axis=1)
            keep = (distance > 1.0) & (distance < 60.0) & (xyz[:, 2] > -3.0) & (xyz[:, 2] < 5.0)
            clouds.append(xyz[keep])
        group = []
        if len(clouds) >= max_groups * accumulate_frames:
            break
    if not clouds:
        raise ValueError(f"No points collected from {topic}")
    return np.concatenate(clouds, axis=0)


@app.command()
def register(
    bag: Path = typer.Option(..., exists=True, readable=True),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True, readable=True),
    output: Path = typer.Option(Path("outputs/lidar_registration")),
    source_topic: str = typer.Option(...),
    target_topic: str = typer.Option(...),
    source_extrinsic: str = typer.Option(...),
    target_extrinsic: str = typer.Option(...),
    max_groups: int = typer.Option(10, min=1),
    accumulate_frames: int = typer.Option(5, min=1),
    point_stride: int = typer.Option(2, min=1),
    voxel_size: float = typer.Option(0.25, min=0.01),
    max_correspondence_distance: float = typer.Option(2.0, min=0.01),
) -> None:
    cfg = load_config(config)
    output.mkdir(parents=True, exist_ok=True)

    source_ext = select_extrinsic(cfg, source_extrinsic)
    target_ext = select_extrinsic(cfg, target_extrinsic)
    init_R, init_t = implied_source_to_target(source_ext, target_ext)

    source = collect_points(bag, cfg, source_topic, max_groups, accumulate_frames, point_stride)
    target = collect_points(bag, cfg, target_topic, max_groups, accumulate_frames, point_stride)
    source_ds = voxel_downsample(source, voxel_size)
    target_ds = voxel_downsample(target, voxel_size)

    result = point_to_point_icp(
        source_ds,
        target_ds,
        init_R=init_R,
        init_t=init_t,
        max_correspondence_distance=max_correspondence_distance,
    )

    delta_R = result.R @ init_R.T
    delta_t = result.t - delta_R @ init_t
    source_in_target = apply_transform(source_ds, result.R, result.t)
    np.save(output / "source_points_downsampled.npy", source_ds)
    np.save(output / "target_points_downsampled.npy", target_ds)
    np.save(output / "source_registered_to_target.npy", source_in_target)

    report = {
        "source_topic": source_topic,
        "target_topic": target_topic,
        "source_extrinsic": source_extrinsic,
        "target_extrinsic": target_extrinsic,
        "source_points": int(len(source)),
        "target_points": int(len(target)),
        "source_downsampled": int(len(source_ds)),
        "target_downsampled": int(len(target_ds)),
        "voxel_size": voxel_size,
        "max_correspondence_distance": max_correspondence_distance,
        "camera_implied_source_to_target": {
            "R": init_R.tolist(),
            "t": init_t.reshape(3).tolist(),
        },
        "icp_source_to_target": {
            "R": result.R.tolist(),
            "t": result.t.reshape(3).tolist(),
            "mean_error_m": result.mean_error,
            "median_error_m": result.median_error,
            "rmse_m": result.rmse,
            "fitness": result.fitness,
            "correspondences": result.correspondences,
            "iterations": result.iterations,
        },
        "icp_minus_camera_implied": {
            "rotation_delta_deg": rotation_angle_deg(delta_R),
            "translation_delta_m": delta_t.reshape(3).tolist(),
            "translation_delta_norm_m": float(np.linalg.norm(delta_t)),
        },
    }
    (output / "registration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report["icp_source_to_target"], indent=2))
    typer.echo(json.dumps(report["icp_minus_camera_implied"], indent=2))
    typer.echo(f"Wrote report to {output / 'registration_report.json'}")


if __name__ == "__main__":
    app()
