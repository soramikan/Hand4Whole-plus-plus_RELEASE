from __future__ import annotations

from typing import Any


class _UnsupportedRenderer:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("PyTorch3D rendering is not available in the Micap runtime shim.")


PointLights = _UnsupportedRenderer
PerspectiveCameras = _UnsupportedRenderer
Materials = _UnsupportedRenderer
SoftPhongShader = _UnsupportedRenderer
RasterizationSettings = _UnsupportedRenderer
MeshRendererWithFragments = _UnsupportedRenderer
MeshRasterizer = _UnsupportedRenderer
TexturesVertex = _UnsupportedRenderer

