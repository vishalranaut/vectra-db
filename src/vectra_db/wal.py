"""CRC32-protected Write-Ahead Log (WAL) for crash-safe persistence."""
from __future__ import annotations

import json
import os
import zlib
from pathlib import Path
from typing import Any, Iterator


class WriteAheadLog:
    """Append-only JSONL WAL with per-line CRC32 integrity framing."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()

    def append(self, op: str, payload: dict[str, Any]) -> None:
        body = json.dumps({"op": op, "payload": payload}, separators=(",", ":"), sort_keys=True)
        crc = zlib.crc32(body.encode("utf-8")) & 0xFFFFFFFF
        line = f"{crc:08x}|{body}\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    def iter_valid_records(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield valid records and stop cleanly if a partial/corrupt tail is encountered."""
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                sep = line.find("|")
                if sep != 8:
                    break
                crc_hex = line[:8]
                body = line[9:]
                try:
                    expected_crc = int(crc_hex, 16)
                except ValueError:
                    break
                actual_crc = zlib.crc32(body.encode("utf-8")) & 0xFFFFFFFF
                if actual_crc != expected_crc:
                    break
                try:
                    rec = json.loads(body)
                except json.JSONDecodeError:
                    break
                yield rec["op"], rec["payload"]

    def rewrite(self, records: list[tuple[str, dict[str, Any]]]) -> None:
        """Atomically compact the WAL via temp file + os.replace."""
        tmp = self.path.with_suffix(".wal.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for op, payload in records:
                body = json.dumps({"op": op, "payload": payload}, separators=(",", ":"), sort_keys=True)
                crc = zlib.crc32(body.encode("utf-8")) & 0xFFFFFFFF
                fh.write(f"{crc:08x}|{body}\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)
