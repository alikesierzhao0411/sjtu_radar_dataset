from __future__ import annotations

import cv2
import numpy as np

from hap_projection.config import CameraConfig, ExtrinsicConfig, ProjectionConfig


def custom_msg_to_xyz(msg, stride: int = 1) -> np.ndarray:
    points = msg.points[:: max(1, stride)]
    if not points:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray([[p.x, p.y, p.z] for p in points], dtype=np.float64)


def project_points(
    xyz_lidar: np.ndarray,
    camera: CameraConfig,
    extrinsic: ExtrinsicConfig,
    projection: ProjectionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if xyz_lidar.size == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float64)

    xyz_cam = (extrinsic.R_lidar_to_cam @ xyz_lidar.T + extrinsic.T_lidar_to_cam).T
    z = xyz_cam[:, 2]
    valid_depth = (z > projection.min_depth_m) & (z < projection.max_depth_m)
    xyz_cam = xyz_cam[valid_depth]
    z = z[valid_depth]

    if xyz_cam.size == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float64)

    normalized = xyz_cam[:, :2] / z[:, None]
    uv = (normalized @ camera.K[:2, :2].T) + camera.K[:2, 2]
    inside = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    return np.round(uv[inside]).astype(np.int32), z[inside]


def draw_projection(
    image_bgr: np.ndarray,
    uv: np.ndarray,
    depth: np.ndarray,
    radius: int = 1,
) -> np.ndarray:
    overlay = image_bgr.copy()
    if uv.size == 0:
        return overlay

    depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colors = cv2.applyColorMap(255 - depth_norm, cv2.COLORMAP_TURBO).reshape(-1, 3)

    for (u, v), color in zip(uv, colors):
        cv2.circle(overlay, (int(u), int(v)), radius, color.tolist(), thickness=-1, lineType=cv2.LINE_AA)
    return overlay
