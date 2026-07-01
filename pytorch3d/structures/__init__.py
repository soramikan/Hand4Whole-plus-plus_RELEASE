from __future__ import annotations

from typing import Any


class Meshes:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("PyTorch3D Meshes are not available in the Micap runtime shim.")

