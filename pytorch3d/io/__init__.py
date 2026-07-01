from __future__ import annotations

from pathlib import Path
from typing import Any


def _unsupported(name: str) -> RuntimeError:
    return RuntimeError(f"pytorch3d.io.{name} is not available in the Micap runtime shim.")


def save_obj(f: str | Path, verts: Any, faces: Any, *args: Any, **kwargs: Any) -> None:
    raise _unsupported("save_obj")


def load_obj(*args: Any, **kwargs: Any) -> Any:
    raise _unsupported("load_obj")


def load_ply(*args: Any, **kwargs: Any) -> Any:
    raise _unsupported("load_ply")

