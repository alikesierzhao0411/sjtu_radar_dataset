from __future__ import annotations

from collections import defaultdict
from io import BytesIO
import os
from pathlib import Path
import re

import typer
from rosbags.rosbag1 import Reader, Writer
from rosbags.rosbag1.reader import Header, RecordType, read_bytes, read_uint32
from tqdm import tqdm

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


def read_index_metadata(reader: Reader, bag: Path):
    reader.bio = bag.open("rb")
    magic = reader.bio.readline().decode()
    if not re.match(r"#ROSBAG V2.0\n", magic):
        raise RuntimeError(f"Unsupported ROS bag magic: {magic!r}")

    header = Header.read(reader.bio, RecordType.BAGHEADER)
    index_pos = header.get_uint64("index_pos")
    conn_count = header.get_uint32("conn_count")
    chunk_count = header.get_uint32("chunk_count")
    if index_pos == 0:
        raise RuntimeError("Bag is not indexed. Reindex it before splitting.")

    reader.bio.seek(index_pos)
    connections = [reader.read_connection() for _ in range(conn_count)]
    chunk_infos = [reader.read_chunk_info() for _ in range(chunk_count)]
    return connections, chunk_infos


@app.command()
def split(
    bag: Path = typer.Option(..., exists=True, readable=True, help="Input ROS1 bag."),
    output: Path = typer.Option(..., help="Output small ROS1 bag."),
    start_sec: float = typer.Option(0.0, min=0.0, help="Start offset from first message, in seconds."),
    duration_sec: float = typer.Option(30.0, min=0.001, help="Duration to keep, in seconds."),
    topics: list[str] | None = typer.Option(None, help="Topic filter. Repeat option to keep several topics."),
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    topic_filter = set(topics or [])

    reader = Reader(bag)
    try:
        connections, chunk_infos = read_index_metadata(reader, bag)
        first_time = min(chunk.start_time for chunk in chunk_infos if chunk.end_time > chunk.start_time)
        start_ns = first_time + int(start_sec * 1e9)
        end_ns = start_ns + int(duration_sec * 1e9)
        connections = [
            connection
            for connection in connections
            if not topic_filter or connection.topic in topic_filter
        ]
        connection_ids = {connection.id for connection in connections}
        connection_by_id = {connection.id: connection for connection in connections}
        selected_chunks = [
            chunk
            for chunk in chunk_infos
            if chunk.end_time > start_ns
            and chunk.start_time < end_ns
            and (not connection_ids.isdisjoint(chunk.connection_counts))
        ]

        with Writer(output) as writer:
            mapping = {connection.id: add_raw_connection(writer, connection) for connection in connections}
            written = 0
            per_topic: dict[str, int] = defaultdict(int)

            for chunk_info in tqdm(selected_chunks, desc="splitting", unit="chunk"):
                assert reader.bio is not None
                reader.bio.seek(chunk_info.pos)
                chunk = reader.read_chunk()
                reader.bio.seek(chunk.datapos)
                rawbytes = chunk.decompressor(read_bytes(reader.bio, chunk.datasize))
                chunk_bio = BytesIO(rawbytes)

                while chunk_bio.tell() < len(rawbytes):
                    try:
                        record_header = Header.read(chunk_bio)
                    except Exception:
                        break
                    op = record_header.get_uint8("op")
                    data_len = read_uint32(chunk_bio)
                    if op == RecordType.CONNECTION:
                        chunk_bio.seek(data_len, os.SEEK_CUR)
                        continue
                    if op != RecordType.MSGDATA:
                        chunk_bio.seek(data_len, os.SEEK_CUR)
                        continue

                    conn_id = record_header.get_uint32("conn")
                    timestamp = record_header.get_time("time")
                    data = read_bytes(chunk_bio, data_len)
                    if timestamp < start_ns or timestamp >= end_ns or conn_id not in connection_ids:
                        continue
                    writer.write(mapping[conn_id], timestamp, data)
                    written += 1
                    per_topic[connection_by_id[conn_id].topic] += 1

        typer.echo(f"Wrote {written} message(s) to {output}")
        for topic, count in sorted(per_topic.items()):
            typer.echo(f"  {topic}: {count}")
    finally:
        reader.close()


if __name__ == "__main__":
    app()
