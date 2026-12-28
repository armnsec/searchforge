"""Write-ahead log: every change is on disk before it counts, so a crash cannot lose or half-apply it.

Record = 4 bytes payload length, 4 bytes CRC32 of the payload, payload.
Payload = 4 bytes JSON length, JSON, raw float32 vector.
"""
import json
import os
import struct
import zlib

import numpy as np

try:
    import fcntl
except ImportError:  # Windows
    import msvcrt

HEAD = struct.Struct("<II")
SIZE = struct.Struct("<I")


class InUse(Exception):
    """Another process has this database open. Two writers would mix up their records."""


class CorruptLog(Exception):
    """A damaged record with more data after it. That is disk damage, not a crash, so we refuse to guess."""


def pack(record, vector=None):
    body = json.dumps(record, ensure_ascii=False).encode()
    payload = SIZE.pack(len(body)) + body + (b"" if vector is None else np.asarray(vector, np.float32).tobytes())
    return HEAD.pack(len(payload), zlib.crc32(payload)) + payload


def _payload(data, at):
    """The payload of the record that starts here, or None if it is cut off or damaged."""
    start = at + HEAD.size
    if start > len(data):
        return None
    size, crc = HEAD.unpack_from(data, at)
    payload = data[start:start + size]
    return payload if SIZE.size <= size == len(payload) and zlib.crc32(payload) == crc else None


def read(path):
    """Return (records, number of valid bytes).

    After a power cut the last record can be cut off or filled with zeros. It was never confirmed, so it is dropped.
    But if an intact record follows the unreadable one, the disk has lost something that was confirmed.
    """
    data = memoryview(path.read_bytes() if path.exists() else b"")
    records, at = [], 0
    while at < len(data):
        payload = _payload(data, at)
        if payload is None:
            if any(_payload(data, later) for later in range(at + 1, len(data))):
                raise CorruptLog(f"the record at byte {at} of {path} is damaged")
            break
        text = SIZE.size + SIZE.unpack_from(payload)[0]
        vector = np.frombuffer(payload[text:], np.float32) if len(payload) > text else None
        records.append((json.loads(bytes(payload[SIZE.size:text])), vector))
        at += HEAD.size + len(payload)
    return records, at


def sync_folder(folder):
    """A new or renamed file is only safe when its folder is on disk too. Windows has no such call and does not need it."""
    if os.name != "nt":
        fd = os.open(folder, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)


def only_user(path):
    """Hold this file for as long as the process lives. The system releases it even after a crash."""
    f = open(path, "ab")
    try:
        if os.name == "nt":
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise InUse(f"{path.parent} is open in another program") from None
    return f


class Log:
    def __init__(self, path):
        self.path, self.lock = path, only_user(path.with_suffix(".lock"))
        try:
            self.records, valid = read(path)
            self.file = open(path, "ab", buffering=0)
            if self.file.tell() > valid:
                self.file.truncate(valid)
            sync_folder(path.parent)
        except BaseException:
            self.lock.close()
            raise

    def size(self):
        return self.file.seek(0, os.SEEK_END)

    def append(self, blob):
        end = self.size()
        try:
            if self.file.write(blob) != len(blob):
                raise OSError("the disk is full, the record was not saved")
            os.fsync(self.file.fileno())
        except OSError:
            self.file.truncate(end)  # half a record with more records behind it would make the log unreadable
            raise

    def replace(self, blobs):
        """Swap in a new log atomically: readers see the old file or the new one, never a mix."""
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for blob in blobs:
                f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        self.file.close()
        try:
            os.replace(tmp, self.path)
        finally:
            self.file = open(self.path, "ab", buffering=0)
        sync_folder(self.path.parent)

    def close(self):
        self.file.close()
        self.lock.close()
