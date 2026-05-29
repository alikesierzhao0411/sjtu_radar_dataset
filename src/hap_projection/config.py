from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class BagConfig:
    image_topic: str
    lidar_topic: str
    max_time_diff_sec: float
    radar_topic: str | None = None
    candidate_lidar_topics: list[str] | None = None


@dataclass(frozen=True)
class CameraConfig:
    width: int
    height: int
    K: np.ndarray
    distortion: np.ndarray | None


@dataclass(frozen=True)
class ProjectionConfig:
    min_depth_m: float
    max_depth_m: float
    point_stride: int
    point_radius_px: int
    default_extrinsic: str = "hap100_to_camera2"


@dataclass(frozen=True)
class ExtrinsicConfig:
    name: str
    R_lidar_to_cam: np.ndarray
    T_lidar_to_cam: np.ndarray


@dataclass(frozen=True)
class DepthSourceConfig:
    name: str
    topic: str
    extrinsic: str


@dataclass(frozen=True)
class DepthGTConfig:
    image_topic: str
    accumulate_frames: int
    strategy: str
    sources: list[DepthSourceConfig]


@dataclass(frozen=True)
class RadarConfig:
    topic: str
    image_topic: str
    extrinsic: str


@dataclass(frozen=True)
class AppConfig:
    bag: BagConfig
    camera: CameraConfig
    projection: ProjectionConfig
    extrinsics: dict[str, Any]
    depth_gt: DepthGTConfig | None = None
    radar: RadarConfig | None = None


def load_config(path: Path) -> AppConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    camera = raw["camera"]
    distortion = camera.get("distortion")
    depth_gt = raw.get("depth_gt")
    radar = raw.get("radar")
    return AppConfig(
        bag=BagConfig(**raw["bag"]),
        camera=CameraConfig(
            width=int(camera["width"]),
            height=int(camera["height"]),
            K=np.asarray(camera["K"], dtype=np.float64),
            distortion=None if distortion is None else np.asarray(distortion, dtype=np.float64),
        ),
        projection=ProjectionConfig(**raw["projection"]),
        extrinsics=raw["extrinsics"],
        depth_gt=None
        if depth_gt is None
        else DepthGTConfig(
            image_topic=depth_gt.get("image_topic", raw["bag"]["image_topic"]),
            accumulate_frames=int(depth_gt.get("accumulate_frames", 1)),
            strategy=str(depth_gt.get("strategy", "nearest")),
            sources=[DepthSourceConfig(**source) for source in depth_gt["sources"]],
        ),
        radar=None if radar is None else RadarConfig(**radar),
    )


def select_extrinsic(config: AppConfig, name: str) -> ExtrinsicConfig:
    if name not in config.extrinsics:
        choices = ", ".join(sorted(config.extrinsics))
        raise KeyError(f"Unknown extrinsic '{name}'. Choices: {choices}")

    raw = config.extrinsics[name]
    return ExtrinsicConfig(
        name=name,
        R_lidar_to_cam=np.asarray(raw["R_lidar_to_cam"], dtype=np.float64).reshape(3, 3),
        T_lidar_to_cam=np.asarray(raw["T_lidar_to_cam"], dtype=np.float64).reshape(3, 1),
    )
