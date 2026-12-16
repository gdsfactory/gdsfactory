// Run from an isolated directory with the same Pyodide runtime as the guide.
import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { loadPyodide } from "pyodide";

const [path, version, ...extra] = process.argv.slice(2);
if (!path || !version || extra.length) {
    throw new Error("Expected exactly one wheel path and one release version");
}
const filename = basename(path);
if (filename !== `gdsfactory-${version}-cp312-abi3-pyemscripten_2026_0_wasm32.whl`) {
    throw new Error(`Unexpected PyEmscripten wheel: ${filename}`);
}

const pyodide = await loadPyodide();
await pyodide.loadPackage(["numpy", "pyyaml", "micropip"]);
pyodide.FS.writeFile("/tmp/" + filename, readFileSync(path));
pyodide.globals.set("wheel", "emfs:/tmp/" + filename);
pyodide.globals.set("expected", version);
await pyodide.runPythonAsync(`
from importlib.metadata import version
from pathlib import Path
import micropip

await micropip.install(wheel)
import gdsfactory as gf

assert version("gdsfactory") == gf.__version__ == expected
component = gf.components.straight()
assert len(component.ports) == 2
path = Path("/tmp/straight.gds")
gf.write_gds([component], str(path))
assert path.read_bytes()[:4] == bytes([0, 6, 0, 2])
print(f"Pyodide: gdsfactory {expected} exported {path.stat().st_size} bytes")
`);
