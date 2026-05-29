from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import typer
from tqdm import tqdm

from hap_projection.bag_reader import iter_synced_frames
from hap_projection.config import load_config, select_extrinsic
from hap_projection.projector import custom_msg_to_xyz, draw_projection, project_points

app = typer.Typer(add_completion=False)


@app.command()
def project(
    bag: Path = typer.Option(..., exists=True, readable=True, help="ROS1 bag path."),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True, readable=True),
    output: Path = typer.Option(Path("outputs/projection")),
    extrinsic: str | None = typer.Option(None, help="Name under config extrinsics."),
    image_topic: str | None = typer.Option(None, help="Override image topic from config."),
    lidar_topic: str | None = typer.Option(None, help="Override LiDAR topic from config."),
    max_frames: int = typer.Option(20, min=1),
    start_index: int = typer.Option(0, min=0, help="Skip this many synchronized frames."),
    accumulate_frames: int = typer.Option(
        1,
        min=1,
        help="Project this many consecutive LiDAR frames onto the first image in each group.",
    ),
) -> None:
    cfg = load_config(config)
    ext = select_extrinsic(cfg, extrinsic or cfg.projection.default_extrinsic)
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "metadata.jsonl"

    written = 0
    seen = 0
    with metadata_path.open("w", encoding="utf-8") as meta:
        with tqdm(total=max_frames, desc="projecting", unit="frame") as pbar:
            frames = iter_synced_frames(
                bag_path=bag,
                image_topic=image_topic or cfg.bag.image_topic,
                lidar_topic=lidar_topic or cfg.bag.lidar_topic,
                max_time_diff_sec=cfg.bag.max_time_diff_sec,
            )
            group = []
            for frame in frames:
                if seen < start_index:
                    seen += 1
                    continue
                group.append(frame)
                seen += 1
                if len(group) < accumulate_frames:
                    continue

                anchor = group[0]
                xyz_parts = [
                    custom_msg_to_xyz(item.lidar_msg, stride=cfg.projection.point_stride)
                    for item in group
                ]
                xyz = np.concatenate(xyz_parts, axis=0) if xyz_parts else np.empty((0, 3), dtype=np.float64)
                uv, depth = project_points(xyz, cfg.camera, ext, cfg.projection)
                overlay = draw_projection(anchor.image_bgr, uv, depth, radius=cfg.projection.point_radius_px)

                out_path = output / f"frame_{written:06d}.png"
                cv2.imwrite(str(out_path), overlay)
                meta.write(
                    json.dumps(
                        {
                            "frame": written,
                            "path": str(out_path),
                            "image_time": anchor.image_time,
                            "lidar_time": anchor.lidar_time,
                            "last_lidar_time": group[-1].lidar_time,
                            "time_diff": anchor.time_diff,
                            "accumulate_frames": len(group),
                            "raw_points": int(sum(len(item.lidar_msg.points) for item in group)),
                            "projected_points": int(len(uv)),
                            "extrinsic": ext.name,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                written += 1
                pbar.update(1)
                group = []
                if written >= max_frames:
                    break

    typer.echo(f"Wrote {written} overlay image(s) to {output}")


if __name__ == "__main__":
    app()
