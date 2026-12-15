"""The SDK version, exposed as `gdsfactory.__version__`.

This lives in its own module rather than `__init__.py`, so a version bump
rewrites one small file and never touches anything else that happens to
contain the version string. The version is mirrored in `pyproject.toml`
(`10.0.0rc3`, PEP 440) and `Cargo.toml` (`10.0.0-rc.3`, the same version in
SemVer form).
"""

__version__ = "10.0.0rc3"
