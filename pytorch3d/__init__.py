"""Small PyTorch3D compatibility surface for Micap's Hand4Whole++ runtime.

This fork does not depend on the real PyTorch3D package because Windows source
builds are fragile and slow. Only the APIs used by the remote keypoint runtime
are implemented here.
"""

