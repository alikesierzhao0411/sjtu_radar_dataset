from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import typer
from tqdm import tqdm

from hap_projection.bag_reader import deserialize_ros1
from hap_projection.config import load_config
from hap_projection.pointcloud2_reader import pointcloud2_to_xyz
from hap_projection.projector import draw_projection

app = typer.Typer(add_completion=False)


def euler_xyz_to_R(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def rotation_from_values(values: list[float], mode: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(3, 1)
    if mode == "rodrigues":
        R, _ = cv2.Rodrigues(vector)
        return R
    if mode == "euler_xyz":
        return euler_xyz_to_R(*values)
    raise ValueError(f"Unknown rotation mode: {mode}")


def radar_extrinsic_from_config(cfg, name: str) -> tuple[np.ndarray, np.ndarray, str]:
    raw = cfg.extrinsics[name]
    rotation_mode = str(raw.get("rotation_mode", "matrix"))
    if "R_radar_to_cam" in raw:
        R = np.asarray(raw["R_radar_to_cam"], dtype=np.float64).reshape(3, 3)
    elif "rotation_vector" in raw:
        R = rotation_from_values(raw["rotation_vector"], rotation_mode)
    else:
        R = np.asarray(raw["R_lidar_to_cam"], dtype=np.float64).reshape(3, 3)
    T_values = raw.get("T_radar_to_cam", raw.get("T_lidar_to_cam"))
    T = np.asarray(T_values, dtype=np.float64).reshape(3, 1)
    return R, T, rotation_mode


def project_xyz(xyz_lidar: np.ndarray, R: np.ndarray, T: np.ndarray, cfg):
    xyz_cam = (R @ xyz_lidar.T + T.reshape(3, 1)).T
    z = xyz_cam[:, 2]
    valid = (z > cfg.projection.min_depth_m) & (z < cfg.projection.max_depth_m)
    xyz_cam = xyz_cam[valid]
    z = z[valid]
    if len(z) == 0:
        return np.empty((0, 2), dtype=np.int32), z
    uv = (xyz_cam[:, :2] / z[:, None]) @ cfg.camera.K[:2, :2].T + cfg.camera.K[:2, 2]
    uv = np.round(uv).astype(np.int32)
    inside = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < cfg.camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < cfg.camera.height)
    )
    return uv[inside], z[inside]


@app.command()
def project(
    bag: Path = typer.Option(..., exists=True, readable=True),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True, readable=True),
    output: Path = typer.Option(Path("outputs/pc2_projection")),
    pc2_topic: str | None = typer.Option(None),
    image_topic: str | None = typer.Option(None),
    extrinsic: str | None = typer.Option(None, help="Extrinsic name in config, e.g. radar_to_camera2."),
    translation: list[float] | None = typer.Option(None, help="tx ty tz, repeat this option 3 times."),
    rotation: list[float] | None = typer.Option(None, help="r1 r2 r3, repeat this option 3 times."),
    rotation_mode: str = typer.Option("rodrigues", help="rodrigues or euler_xyz."),
    max_frames: int = typer.Option(20, min=1),
    point_radius_px: int = typer.Option(2, min=1),
) -> None:
    cfg = load_config(config)
    radar_cfg = cfg.radar
    pc2_topic = pc2_topic or (radar_cfg.topic if radar_cfg is not None else "/radar_v_points")
    img_topic = image_topic or (radar_cfg.image_topic if radar_cfg is not None else cfg.bag.image_topic)
    extrinsic_name = extrinsic or (radar_cfg.extrinsic if radar_cfg is not None else None)
    if extrinsic_name is not None and not translation and not rotation:
        R, T, rotation_mode = radar_extrinsic_from_config(cfg, extrinsic_name)
        rotation = cfg.extrinsics[extrinsic_name].get("rotation_vector", [])
        translation = cfg.extrinsics[extrinsic_name].get("T_radar_to_cam", cfg.extrinsics[extrinsic_name].get("T_lidar_to_cam", []))
    else:
        if translation is None or rotation is None or len(translation) != 3 or len(rotation) != 3:
            raise typer.BadParameter("--translation and --rotation must each be provided exactly 3 times unless --extrinsic/config radar is used.")
        R = rotation_from_values(rotation, rotation_mode)
        T = np.asarray(translation, dtype=np.float64).reshape(3, 1)
    output.mkdir(parents=True, exist_ok=True)

    latest_image = None
    latest_image_time = None
    metadata = []
    written = 0

    from rosbags.rosbag1 import Reader
    from hap_projection.livox_types import make_typestore
    from hap_projection.images import image_msg_to_bgr, stamp_to_sec

    typestore = make_typestore()
    with Reader(bag) as reader:
        topics = {connection.topic: connection for connection in reader.connections}
        missing = [topic for topic in (img_topic, pc2_topic) if topic not in topics]
        if missing:
            available = "\n".join(sorted(topics))
            raise typer.BadParameter(f"Missing topic(s): {missing}\nAvailable topics:\n{available}")
        connections = [topics[img_topic], topics[pc2_topic]]
        with tqdm(total=max_frames, desc="projecting", unit="frame") as pbar:
            for connection, timestamp, rawdata in reader.messages(connections=connections):
                msg = deserialize_ros1(rawdata, connection.msgtype, typestore)
                bag_time = timestamp * 1e-9
                if connection.topic == img_topic:
                    latest_image = image_msg_to_bgr(msg)
                    try:
                        latest_image_time = stamp_to_sec(msg.header.stamp)
                    except AttributeError:
                        latest_image_time = bag_time
                    continue
                if latest_image is None:
                    continue
                xyz = pointcloud2_to_xyz(msg)
                uv, depth = project_xyz(xyz, R, T, cfg)
                overlay = draw_projection(latest_image, uv, depth, radius=point_radius_px)
                out_path = output / f"frame_{written:06d}.png"
                cv2.imwrite(str(out_path), overlay)
                metadata.append(
                    {
                        "frame": written,
                        "path": str(out_path),
                        "image_time": latest_image_time,
                        "pc2_time": bag_time,
                        "raw_points": int(len(xyz)),
                        "projected_points": int(len(uv)),
                        "pc2_topic": pc2_topic,
                        "rotation_mode": rotation_mode,
                        "rotation": rotation,
                        "translation": translation,
                    }
                )
                written += 1
                pbar.update(1)
                if written >= max_frames:
                    break

    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    typer.echo(f"Wrote {written} projection frame(s) to {output}")


if __name__ == "__main__":
    app()
