"""Atomically publish an immutable episode outcome before acknowledging receipt."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def store_event(directory, event, suffix):
    if not isinstance(event, dict) or set(event) != {"event_id", "episode_id", "step", "outcome", "image"}:
        raise ValueError("Invalid terminal event fields")
    key = event["event_id"]
    if not isinstance(key, str) or UUID(hex=key).hex != key:
        raise ValueError("Invalid event ID")
    if (type(event["episode_id"]) is not int or event["episode_id"] < 1 or
            type(event["step"]) is not int or event["step"] < 0 or
            event["outcome"] not in ("timeout", "terminated", "success") or not isinstance(event["image"], str)):
        raise ValueError("Invalid terminal outcome")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (key + suffix)
    with NamedTemporaryFile(dir=directory, mode="w") as stream:
        json.dump(event, stream)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, target)
        except FileExistsError:
            if json.loads(target.read_text()) != event:
                raise ValueError("Conflicting terminal event")
    sync_directory(directory)
    return target
