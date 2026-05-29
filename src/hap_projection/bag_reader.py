from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from rosbags.rosbag1 import Reader

from hap_projection.images import image_msg_to_bgr, stamp_to_sec
from hap_projection.livox_types import make_typestore


@dataclass(frozen=True)
class SyncedFrame:
    image_msg: object
    lidar_msg: object
    image_bgr: object
    image_time: float
    lidar_time: float
    time_diff: float


def normalize_msgtype(msgtype: str) -> str:
    if "/msg/" in msgtype:
        return msgtype
    parts = msgtype.split("/")
    if len(parts) == 2:
        return f"{parts[0]}/msg/{parts[1]}"
    return msgtype


def deserialize_ros1(rawdata: bytes, msgtype: str, typestore):
    return typestore.deserialize_ros1(rawdata, normalize_msgtype(msgtype))


def iter_synced_frames(
    bag_path: Path,
    image_topic: str,
    lidar_topic: str,
    max_time_diff_sec: float,
) -> Iterator[SyncedFrame]:
    typestore = make_typestore()
    image_queue: deque[tuple[float, object, object]] = deque(maxlen=50)

    with Reader(bag_path) as reader:
        topics = {c.topic: c for c in reader.connections}
        missing = [topic for topic in (image_topic, lidar_topic) if topic not in topics]
        if missing:
            available = "\n".join(sorted(topics))
            raise KeyError(f"Missing topic(s): {missing}\nAvailable topics:\n{available}")

        connections = [topics[image_topic], topics[lidar_topic]]
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            msg = deserialize_ros1(rawdata, connection.msgtype, typestore)
            bag_time = timestamp * 1e-9

            if connection.topic == image_topic:
                try:
                    msg_time = stamp_to_sec(msg.header.stamp)
                except AttributeError:
                    msg_time = bag_time
                image_queue.append((msg_time, msg, image_msg_to_bgr(msg)))
                continue

            try:
                lidar_time = stamp_to_sec(msg.header.stamp)
            except AttributeError:
                lidar_time = bag_time

            if not image_queue:
                continue

            image_time, image_msg, image_bgr = min(
                image_queue,
                key=lambda item: abs(item[0] - lidar_time),
            )
            time_diff = abs(image_time - lidar_time)
            if time_diff <= max_time_diff_sec:
                yield SyncedFrame(
                    image_msg=image_msg,
                    lidar_msg=msg,
                    image_bgr=image_bgr,
                    image_time=image_time,
                    lidar_time=lidar_time,
                    time_diff=time_diff,
                )
