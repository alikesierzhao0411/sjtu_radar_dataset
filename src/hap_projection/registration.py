from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class IcpResult:
    R: np.ndarray
    t: np.ndarray
    mean_error: float
    median_error: float
    rmse: float
    fitness: float
    correspondences: int
    iterations: int


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if len(points) == 0 or voxel_size <= 0:
        return points
    voxels = np.floor(points / voxel_size).astype(np.int64)
    _, unique_indices = np.unique(voxels, axis=0, return_index=True)
    return points[np.sort(unique_indices)]


def rigid_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)
    source_centered = source - source_centroid
    target_centered = target - target_centroid
    H = source_centered.T @ target_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = target_centroid - R @ source_centroid
    return R, t.reshape(3, 1)


def apply_transform(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (R @ points.T + t.reshape(3, 1)).T


def point_to_point_icp(
    source: np.ndarray,
    target: np.ndarray,
    init_R: np.ndarray | None = None,
    init_t: np.ndarray | None = None,
    max_iterations: int = 40,
    max_correspondence_distance: float = 2.0,
    trim_quantile: float = 0.8,
    tolerance: float = 1e-4,
) -> IcpResult:
    if len(source) < 3 or len(target) < 3:
        raise ValueError("Need at least three source and target points for ICP.")

    R_total = np.eye(3) if init_R is None else init_R.copy()
    t_total = np.zeros((3, 1)) if init_t is None else init_t.reshape(3, 1).copy()
    tree = cKDTree(target)
    previous_error = np.inf
    last_distances = np.empty((0,), dtype=np.float64)
    last_count = 0

    for iteration in range(1, max_iterations + 1):
        transformed = apply_transform(source, R_total, t_total)
        distances, indices = tree.query(transformed, k=1, workers=-1)
        valid = distances < max_correspondence_distance
        if np.count_nonzero(valid) < 3:
            break

        valid_distances = distances[valid]
        cutoff = np.quantile(valid_distances, trim_quantile)
        keep = valid & (distances <= cutoff)
        if np.count_nonzero(keep) < 3:
            keep = valid

        matched_source = transformed[keep]
        matched_target = target[indices[keep]]
        R_delta, t_delta = rigid_transform(matched_source, matched_target)
        R_total = R_delta @ R_total
        t_total = R_delta @ t_total + t_delta

        last_distances = distances[keep]
        last_count = int(np.count_nonzero(keep))
        mean_error = float(np.mean(last_distances))
        if abs(previous_error - mean_error) < tolerance:
            break
        previous_error = mean_error

    final_transformed = apply_transform(source, R_total, t_total)
    distances, _ = tree.query(final_transformed, k=1, workers=-1)
    valid = distances < max_correspondence_distance
    valid_distances = distances[valid]
    if len(valid_distances) == 0:
        valid_distances = last_distances
    return IcpResult(
        R=R_total,
        t=t_total,
        mean_error=float(np.mean(valid_distances)),
        median_error=float(np.median(valid_distances)),
        rmse=float(np.sqrt(np.mean(valid_distances**2))),
        fitness=float(np.mean(valid)),
        correspondences=int(np.count_nonzero(valid)) if len(valid_distances) else last_count,
        iterations=iteration if "iteration" in locals() else 0,
    )
