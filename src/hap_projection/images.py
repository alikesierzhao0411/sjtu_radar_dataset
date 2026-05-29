from __future__ import annotations

import cv2
import numpy as np


def image_msg_to_bgr(msg) -> np.ndarray:
    height = int(msg.height)
    width = int(msg.width)
    encoding = str(msg.encoding).lower()
    data = np.frombuffer(msg.data, dtype=np.uint8)

    if encoding in {"bgr8", "rgb8"}:
        image = data.reshape(height, int(msg.step))[:, : width * 3].reshape(height, width, 3)
        if encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(image)

    if encoding in {"mono8", "8uc1"}:
        image = data.reshape(height, int(msg.step))[:, :width]
        return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_GRAY2BGR)

    if encoding in {"bgra8", "rgba8"}:
        image = data.reshape(height, int(msg.step))[:, : width * 4].reshape(height, width, 4)
        code = cv2.COLOR_BGRA2BGR if encoding == "bgra8" else cv2.COLOR_RGBA2BGR
        return cv2.cvtColor(np.ascontiguousarray(image), code)

    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9
