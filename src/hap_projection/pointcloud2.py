from __future__ import annotations

import numpy as np


def custom_msg_to_pointcloud2(msg, typestore):
    PointCloud2 = typestore.types["sensor_msgs/msg/PointCloud2"]
    PointField = typestore.types["sensor_msgs/msg/PointField"]

    count = len(msg.points)
    cloud = np.zeros(
        count,
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("reflectivity", "u1"),
            ("tag", "u1"),
            ("line", "u1"),
            ("_pad", "u1"),
        ],
    )

    if count:
        cloud["x"] = [point.x for point in msg.points]
        cloud["y"] = [point.y for point in msg.points]
        cloud["z"] = [point.z for point in msg.points]
        cloud["reflectivity"] = [point.reflectivity for point in msg.points]
        cloud["tag"] = [point.tag for point in msg.points]
        cloud["line"] = [point.line for point in msg.points]

    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="reflectivity", offset=12, datatype=PointField.UINT8, count=1),
        PointField(name="tag", offset=13, datatype=PointField.UINT8, count=1),
        PointField(name="line", offset=14, datatype=PointField.UINT8, count=1),
    ]

    xyz = np.column_stack((cloud["x"], cloud["y"], cloud["z"])) if count else np.empty((0, 3))
    return PointCloud2(
        header=msg.header,
        height=1,
        width=count,
        fields=fields,
        is_bigendian=False,
        point_step=16,
        row_step=16 * count,
        data=cloud.view(np.uint8).reshape(-1),
        is_dense=bool(np.isfinite(xyz).all()),
    )
