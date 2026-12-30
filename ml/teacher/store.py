"""Saves pairs in tar files that training can stream, plus one list of them all."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import threading
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

LIST = "manifest.jsonl"
PER_SHARD = 200


class Store:
    """Everything added so far survives if the run stops, except the open shard."""

    def __init__(self, out: Path, earlier: Path | None = None) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.out = out
        self.rows: list[dict] = []
        self._lock = threading.Lock()
        self._files: list[tuple[str, bytes]] = []
        self._pending: list[dict] = []
        if earlier and earlier != out:
            for path in (*earlier.glob("pairs-*.tar"), earlier / LIST):
                shutil.copy(path, out / path.name)
        if (out / LIST).exists():
            lines = (out / LIST).read_text(encoding="utf-8").splitlines()
            self.rows = [json.loads(line) for line in lines]

    def add(self, row: dict, files: dict[str, bytes]) -> None:
        """`files` maps an ending such as `before.jpg` to its contents."""
        with self._lock:
            self._pending.append(row)
            self._files += [(f"{row['id']}.{name}", data) for name, data in files.items()]
            self.rows.append(row)
            if len(self._pending) >= PER_SHARD:
                self._flush()

    def close(self) -> None:
        with self._lock:
            self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        shard = f"pairs-{len(list(self.out.glob('pairs-*.tar'))):03}.tar"
        with_files = {name.split(".", 1)[0] for name, _ in self._files}
        for row in self._pending:
            row["shard"] = shard if row["id"] in with_files else None
        if self._files:
            part = self.out / f"{shard}.part"
            with tarfile.open(part, "w") as tar:
                for name, data in self._files:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            part.replace(self.out / shard)
        with (self.out / LIST).open("a", encoding="utf-8") as file:
            file.writelines(json.dumps(row) + "\n" for row in self._pending)
        self._files, self._pending = [], []

    @property
    def done(self) -> set[str]:
        return {row["id"] for row in self.rows}

    def kept(self, *splits: str) -> int:
        with self._lock:
            return sum(row["problem"] is None and row["split"] in splits for row in self.rows)

    def count(self, field: str) -> dict[str, int]:
        return dict(Counter(str(row[field]) for row in self.rows if row["problem"] is None))

    def load(self, rows: list[dict]) -> Iterator[tuple[dict, dict[str, bytes]]]:
        """Reads the saved files of the given rows."""
        for shard in sorted({row["shard"] for row in rows if row["shard"]}):
            wanted = {row["id"]: row for row in rows if row["shard"] == shard}
            found: dict[str, dict[str, bytes]] = {name: {} for name in wanted}
            with tarfile.open(self.out / shard) as tar:
                for member in tar:
                    who, _, name = member.name.partition(".")
                    if who in wanted:
                        found[who][name] = tar.extractfile(member).read()  # type: ignore[union-attr]
            for who, files in found.items():
                yield wanted[who], files
