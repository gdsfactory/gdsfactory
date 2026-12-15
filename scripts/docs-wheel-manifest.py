#!/usr/bin/env python3
"""Write the docs site's wasm manifest naming the bundled gdsfactory wheel.

The browser runtime (`docs/javascripts/gdsf-exec.js`) cannot list a static
directory, so `just docs-wheel` drops the Pyodide-built `gdsfactory` wheel under
`docs/assets/wasm/` and this script records its filename in `manifest.json`.
"""

from __future__ import annotations

import json
import pathlib
import sys


def main() -> int:
    directory = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/assets/wasm")
    wheels = sorted(directory.glob("gdsfactory-*.whl"))
    if not wheels:
        print(f"no gdsfactory wheel under {directory}", file=sys.stderr)
        return 1
    # Newest first: a rebuild may leave an older wheel behind if the copy step
    # was skipped, and the freshest one is what the site should serve.
    wheel = max(wheels, key=lambda path: path.stat().st_mtime)
    (directory / "manifest.json").write_text(
        json.dumps({"wheel": wheel.name}, indent=2) + "\n"
    )
    print(f"manifest: {wheel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
