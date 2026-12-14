#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_atomic_io.py — PID-unique atomic file writers (text/json/parquet/pickle) & fcntl.flock lock."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator


def _pid_tmp_path(target: Path, suffix: str = ".tmp") -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.{os.getpid()}.",
        suffix=suffix,
    )
    os.close(fd)
    return Path(name)


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(p.parent), prefix=f".{p.name}.{os.getpid()}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path | str, payload: Any, indent: int | None = 2) -> None:
    atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8"
    )


def atomic_write_parquet(df: Any, path: Path | str, index: bool = False) -> None:
    p = Path(path)
    tmp = _pid_tmp_path(p, suffix=".parquet.tmp")
    try:
        df.to_parquet(tmp, index=index)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_pickle(df: Any, path: Path | str) -> None:
    p = Path(path)
    tmp = _pid_tmp_path(p, suffix=".pkl.tmp")
    try:
        df.to_pickle(tmp)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextmanager
def process_flock(lock_path: Path | str, blocking: bool = False) -> Iterator[int]:
    """Exclusive advisory fcntl.flock context manager. Raises BlockingIOError if busy when blocking=False."""
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o644)
    flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
    try:
        fcntl.flock(fd, flags)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield fd
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)
