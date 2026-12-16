# gdsfactory

A Python SDK for chip layout design (GDSII), with a Rust core.
Requires Python 3.12 or newer.

## Install version 10

For a published v10 prerelease, explicitly request version 10; plain
`pip install gdsfactory` can select stable v9 instead:

```sh
python -m pip install --upgrade "gdsfactory>=10.0.0rc2,<11"
```

If the prerelease is not yet available on your package index, build from this
repository with [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/):

```sh
uv build --wheel
```

Then, from the repository root with your target Python environment activated:

```sh
python -m pip install --upgrade dist/gdsfactory-*.whl
```

```python
import gdsfactory as gf

print(gf.__version__)
```

**Experimental.** MIT-licensed; its pre-releases are early and change
without notice.
