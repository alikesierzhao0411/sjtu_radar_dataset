from __future__ import annotations

from pathlib import Path

import typer
from rosbags.rosbag1 import Reader, Writer
from tqdm import tqdm

from hap_projection.bag_reader import deserialize_ros1, normalize_msgtype
from hap_projection.livox_types import make_typestore
from hap_projection.pointcloud2 import custom_msg_to_pointcloud2

app = typer.Typer(add_completion=False)


def add_raw_connection(writer: Writer, connection):
    return writer.add_connection(
        connection.topic,
        connection.msgtype,
        msgdef=connection.msgdef.data,
        md5sum=connection.digest,
        callerid=connection.ext.callerid,
        latching=connection.ext.latching,
    )


@app.command()
def convert(
    bag: Path = typer.Option(..., exists=True, readable=True, help="Input ROS1 bag."),
    output: Path = typer.Option(..., help="Output ROS1 bag."),
    input_topic: list[str] | None = typer.Option(
        None,
        help="CustomMsg topic to convert. Repeat to convert several. Omit to convert all CustomMsg topics.",
    ),
    output_suffix: str = typer.Option("/points", help="Suffix appended to each converted PointCloud2 topic."),
    include_other_topics: bool = typer.Option(True, help="Copy all non-converted topics to output."),
    keep_input_topic: bool = typer.Option(False, help="Also keep original CustomMsg messages."),
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    typestore = make_typestore()
    pc2_type = "sensor_msgs/msg/PointCloud2"

    with Reader(bag) as reader:
        topics = {connection.topic: connection for connection in reader.connections}
        requested_topics = set(input_topic or [])
        missing = sorted(requested_topics - set(topics))
        if missing:
            available = "\n".join(sorted(topics))
            raise typer.BadParameter(f"Missing input topic(s) {missing}. Available topics:\n{available}")

        custom_connections = [
            connection
            for connection in reader.connections
            if normalize_msgtype(connection.msgtype) == "livox_ros_driver2/msg/CustomMsg"
            and (not requested_topics or connection.topic in requested_topics)
        ]
        if not custom_connections:
            available = "\n".join(f"{c.topic} ({c.msgtype})" for c in reader.connections)
            raise typer.BadParameter(f"No livox_ros_driver2/CustomMsg topics found to convert.\n{available}")

        converted_topics = {connection.topic: f"{connection.topic}{output_suffix}" for connection in custom_connections}
        duplicate_outputs = sorted(set(converted_topics.values()) & set(topics))
        if duplicate_outputs:
            raise typer.BadParameter(f"Converted output topic(s) already exist in input bag: {duplicate_outputs}")

        with Writer(output) as writer:
            raw_mapping = {}
            if include_other_topics or keep_input_topic:
                for connection in reader.connections:
                    is_converted_input = connection.topic in converted_topics
                    if is_converted_input and not keep_input_topic:
                        continue
                    if not is_converted_input and not include_other_topics:
                        continue
                    raw_mapping[connection.id] = add_raw_connection(writer, connection)

            converted_mapping = {
                connection.id: writer.add_connection(converted_topics[connection.topic], pc2_type, typestore=typestore)
                for connection in custom_connections
            }
            converted_counts = {topic: 0 for topic in converted_topics.values()}
            copied = 0
            for connection, timestamp, rawdata in tqdm(reader.messages(), desc="converting", unit="msg"):
                converted_connection = converted_mapping.get(connection.id)
                if converted_connection is not None:
                    msg = deserialize_ros1(rawdata, connection.msgtype, typestore)
                    pc2 = custom_msg_to_pointcloud2(msg, typestore)
                    writer.write(converted_connection, timestamp, typestore.serialize_ros1(pc2, pc2_type))
                    converted_counts[converted_topics[connection.topic]] += 1

                mapped = raw_mapping.get(connection.id)
                if mapped is not None:
                    writer.write(mapped, timestamp, rawdata)
                    copied += 1

    total_converted = sum(converted_counts.values())
    typer.echo(f"Converted {total_converted} CustomMsg message(s)")
    for topic, count in sorted(converted_counts.items()):
        typer.echo(f"  {topic}: {count}")
    typer.echo(f"Copied {copied} original message(s) to {output}")


if __name__ == "__main__":
    app()
