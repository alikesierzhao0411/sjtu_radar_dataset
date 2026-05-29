from __future__ import annotations

import numpy as np


POINT_FIELD_DTYPES = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


def pointcloud2_to_xyz(msg) -> np.ndarray:
    fields = {field.name: field for field in msg.fields}
    missing = [name for name in ("x", "y", "z") if name not in fields]
    if missing:
        raise ValueError(f"PointCloud2 missing fields: {missing}")

    endian = ">" if msg.is_bigendian else "<"
    dtype_fields = []
    current_offset = 0
    for field in sorted(msg.fields, key=lambda item: item.offset):
        if field.offset > current_offset:
            dtype_fields.append((f"_pad_{current_offset}", f"V{field.offset - current_offset}"))
            current_offset = field.offset
        base = POINT_FIELD_DTYPES[field.datatype]
        dtype = np.dtype(base).newbyteorder(endian)
        if field.count == 1:
            dtype_fields.append((field.name, dtype))
        else:
            dtype_fields.append((field.name, dtype, (field.count,)))
        current_offset = field.offset + dtype.itemsize * field.count
    if int(msg.point_step) > current_offset:
        dtype_fields.append((f"_pad_{current_offset}", f"V{int(msg.point_step) - current_offset}"))

    dtype = np.dtype(dtype_fields)
    points = np.frombuffer(msg.data, dtype=dtype, count=int(msg.width) * int(msg.height))
    xyz = np.column_stack((points["x"], points["y"], points["z"])).astype(np.float64, copy=False)
    return xyz[np.isfinite(xyz).all(axis=1)]
