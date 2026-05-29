from __future__ import annotations

from rosbags.typesys import Stores, get_typestore, get_types_from_msg


CUSTOM_POINT_MSG = """
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""

CUSTOM_MSG = """
std_msgs/Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
livox_ros_driver2/CustomPoint[] points
"""


def make_typestore():
    typestore = get_typestore(Stores.ROS1_NOETIC)
    typestore.register(get_types_from_msg(CUSTOM_POINT_MSG, "livox_ros_driver2/msg/CustomPoint"))
    typestore.register(get_types_from_msg(CUSTOM_MSG, "livox_ros_driver2/msg/CustomMsg"))
    return typestore
