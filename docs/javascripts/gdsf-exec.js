// Execute `gdsf` code blocks in the browser with Pyodide + the gdsf wasm wheel.
//
// Every fenced block written as ```gdsf (or ```gdsf-exec) is rendered by the
// `gdsf-exec` custom fence into a `<pre class="gdsf-exec">`. This script swaps
// that `<pre>` for a CodeMirror editor (syntax-highlighted and editable), boots
// CPython in wasm once, loads numpy and PyYAML from the Pyodide distribution,
// installs the `gdsfactory` Pyodide wheel bundled under `assets/wasm/`, and then runs
// each block in one shared namespace, exactly as a notebook would. Text output,
// return values and the PNGs `gdsfactory.plot` draws are shown beneath the block.
//
// The wheel is built with `just python-wasm` and copied by `just docs-wheel`;
// both are pulled in by `just docs-build`/`just docs`.

const PYODIDE_VERSION = "314.0.7";
const WHEEL_MANIFEST = new URL("../assets/wasm/manifest.json", import.meta.url);
const NOTEBOOK_ASSETS = new URL("../assets/notebooks/", import.meta.url);
const USES_MATPLOTLIB_RE = /\b(?:import\s+matplotlib|from\s+matplotlib)\b/;

// CodeMirror 6 gives each block syntax highlighting and an editor to change it
// in. It is vendored as one ESM bundle under `docs/javascripts/vendor/` (built
// by `scripts/build-codemirror.sh`), so every CodeMirror package shares one
// `@codemirror/state` instance; loading the packages separately makes
// CodeMirror reject every extension. It sits beside Pyodide and is loaded
// lazily, so a page with no `gdsf` block pays nothing.
const CODEMIRROR = new URL("./vendor/codemirror.mjs", import.meta.url).href;

// The Python half of the runtime. It is injected into the interpreter once and
// exposes `_gdsf_run(source, filename)`, returning a JSON string.
const RUNTIME = String.raw`
import ast, base64, io, json, sys, traceback, types

_captured = []


class _Image:
    """Stand-in for IPython.display.Image, carrying raw bytes."""

    def __init__(self, data=None, format="png", **kwargs):
        self.data = bytes(data) if data is not None else b""
        self.format = format


def _display(obj=None, *args, **kwargs):
    _captured.append(obj)


def _install_ipython_shim():
    # gdsfactory.plot shows its picture through IPython.display when IPython is
    # importable. There is no IPython in the browser, so provide the two names
    # it needs and collect the images ourselves.
    ipython = types.ModuleType("IPython")
    display = types.ModuleType("IPython.display")
    display.Image = _Image
    display.display = _display
    ipython.display = display
    # matplotlib checks sys.modules["IPython"].get_ipython() and
    # version_info when initializing figures/backends.
    ipython.get_ipython = lambda: None
    ipython.version_info = (8, 24, 0, "")
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display


def _install_matplotlib_shim():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _gdsf_plt_show(*args, **kwargs):
        for num in list(plt.get_fignums()):
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
            _captured.append(_Image(data=buf.getvalue()))
            plt.close(fig)

    plt.show = _gdsf_plt_show


_install_ipython_shim()

# Keep definitions importable by qualified name, as in docs-check-exec.py.
_page = types.ModuleType("_gdsf_page")
sys.modules[_page.__name__] = _page
_namespace = vars(_page)


def _gdsf_run(source, filename):
    global _captured
    _captured = []
    stdout, stderr = io.StringIO(), io.StringIO()
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout, stderr
    error = None
    result = None
    try:
        tree = ast.parse(source, filename, "exec")
        body = tree.body
        if body and isinstance(body[-1], ast.Expr):
            head, last = body[:-1], body[-1]
            if head:
                exec(compile(ast.Module(head, []), filename, "exec"), _namespace)
            value = eval(compile(ast.Expression(last.value), filename, "eval"), _namespace)
            if value is not None:
                # gdsfactory.plot returns a rich _Png; the notebook protocol is
                # _repr_png_, so collect it like a display() call. Older
                # display(Image(...)) calls still land in _captured.
                png = getattr(value, "_repr_png_", None)
                image = png() if callable(png) else None
                if isinstance(image, (bytes, bytearray)):
                    _captured.append(_Image(data=image))
                elif not isinstance(value, _Image):
                    result = repr(value)
        else:
            exec(compile(tree, filename, "exec"), _namespace)
    except BaseException:
        error = traceback.format_exc()
    finally:
        sys.stdout, sys.stderr = saved
    images = []
    for obj in _captured:
        data = getattr(obj, "data", None)
        if isinstance(data, (bytes, bytearray)):
            images.append("data:image/png;base64," + base64.b64encode(bytes(data)).decode("ascii"))
    return json.dumps(
        {"stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
         "error": error, "result": result, "images": images}
    )
`;

// The loaded CodeMirror modules, or null when the CDN could not be reached.
let editorModules = null;
let editorPromise = null;
let themeCompartment = null;
let paletteWatched = false;

async function loadEditors() {
    if (editorPromise) return editorPromise;
    editorPromise = (async () => {
        const core = await import(CODEMIRROR);
        themeCompartment = new core.Compartment();
        editorModules = {
            EditorView: core.EditorView,
            basicSetup: core.basicSetup,
            python: core.python,
            oneDark: core.oneDark,
        };
        return editorModules;
    })();
    return editorPromise;
}

function isDark() {
    return document.body.getAttribute("data-md-color-scheme") === "slate";
}

function themeFor() {
    // `basicSetup` already enables `defaultHighlightStyle` for the light
    // palette; `oneDark` supplies the dark one.
    return isDark() ? editorModules.oneDark : [];
}

// A palette toggle rewrites `data-md-color-scheme` on `<body>`; re-theme every
// open editor when it does.
function watchPalette() {
    if (paletteWatched || typeof MutationObserver === "undefined") return;
    paletteWatched = true;
    let dark = isDark();
    new MutationObserver(() => {
        const next = isDark();
        if (next === dark) return;
        dark = next;
        document.querySelectorAll(".gdsf-block").forEach((block) => {
            block._gdsfView?.dispatch({
                effects: themeCompartment.reconfigure(themeFor()),
            });
        });
    }).observe(document.body, {
        attributes: true,
        attributeFilter: ["data-md-color-scheme"],
    });
}

let bootPromise = null;
let matplotlibPromise = null;

async function ensureMatplotlib(pyodide) {
    if (matplotlibPromise) return matplotlibPromise;
    matplotlibPromise = (async () => {
        await pyodide.loadPackage(["matplotlib"]);
        await pyodide.runPythonAsync("_install_matplotlib_shim()");
    })();
    return matplotlibPromise;
}

async function preloadPageFiles(pyodide) {
    const names = new Set();
    document.querySelectorAll(".gdsf-files[data-files]").forEach((node) => {
        const raw = node.getAttribute("data-files") || "";
        for (const entry of raw.split(",")) {
            const trimmed = entry.trim();
            if (trimmed) names.add(trimmed);
        }
    });
    for (const name of names) {
        const url = new URL(name, NOTEBOOK_ASSETS).href;
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`Could not fetch notebook data file ${name} (${response.status})`);
        }
        const bytes = new Uint8Array(await response.arrayBuffer());
        const slash = name.lastIndexOf("/");
        if (slash > 0) {
            pyodide.FS.mkdirTree(name.slice(0, slash));
        }
        pyodide.FS.writeFile(name, bytes);
    }
}

async function boot({ needsMatplotlib = false } = {}) {
    const out = (message) => {
        document.querySelectorAll(".gdsf-status").forEach((node) => {
            node.textContent = message;
        });
    };
    if (!bootPromise) {
        bootPromise = (async () => {
            out("Loading Pyodide…");
            const { loadPyodide } = await import(
                `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/pyodide.mjs`
            );
            const pyodide = await loadPyodide({
                stdout: () => {},
                stderr: () => {},
            });
            const packages = needsMatplotlib
                ? ["numpy", "pyyaml", "micropip", "matplotlib"]
                : ["numpy", "pyyaml", "micropip"];
            out(needsMatplotlib ? "Loading numpy, PyYAML and matplotlib…" : "Loading numpy and PyYAML…");
            // All are in Pyodide's own distribution; `gdsfactory10` needs numpy/PyYAML at import.
            await pyodide.loadPackage(packages);
            out("Installing the gdsfactory wheel…");
            const manifest = await (await fetch(WHEEL_MANIFEST)).json();
            const wheel = new URL("../assets/wasm/" + manifest.wheel, import.meta.url).href;
            // `deps=False`: numpy and PyYAML are already loaded, and `typer` (the
            // CLI, which the guide never touches) has no Pyodide build.
            await pyodide.runPythonAsync(
                `import micropip\nawait micropip.install(${JSON.stringify(wheel)}, deps=False)\n`
            );
            await pyodide.runPythonAsync(RUNTIME);
            if (needsMatplotlib) {
                matplotlibPromise = pyodide.runPythonAsync("_install_matplotlib_shim()");
                await matplotlibPromise;
            }
            out("Ready.");
            return pyodide;
        })();
    }
    const instance = await bootPromise;
    if (needsMatplotlib) {
        out("Loading matplotlib…");
        await ensureMatplotlib(instance);
        out("Ready.");
    }
    return instance;
}

function renderResult(block, data) {
    const output = block.querySelector(".gdsf-output");
    output.innerHTML = "";
    if (data.stdout) {
        const pre = document.createElement("pre");
        pre.className = "gdsf-stdout";
        pre.textContent = data.stdout;
        output.append(pre);
    }
    if (data.result) {
        const pre = document.createElement("pre");
        pre.className = "gdsf-result";
        pre.textContent = data.result;
        output.append(pre);
    }
    for (const image of data.images) {
        const img = document.createElement("img");
        img.className = "gdsf-image";
        img.src = image;
        img.alt = "Rendered layout";
        output.append(img);
    }
    if (data.error) {
        const pre = document.createElement("pre");
        pre.className = "gdsf-error";
        pre.textContent = data.error;
        output.append(pre);
    }
    block.classList.toggle("gdsf-failed", Boolean(data.error));
}

async function runBlock(pyodide, block, index) {
    const view = block._gdsfView;
    const code = view ? view.state.doc.toString() : block.querySelector("code").textContent;
    const button = block.querySelector(".gdsf-run");
    button.disabled = true;
    button.textContent = "Running…";
    try {
        if (USES_MATPLOTLIB_RE.test(code)) {
            await ensureMatplotlib(pyodide);
        }
        const filename = `/tmp/gdsf_docs/block_${index}.py`;
        pyodide.FS.mkdirTree("/tmp/gdsf_docs");
        pyodide.FS.writeFile(filename, code);
        const result = await pyodide.runPythonAsync(
            `_gdsf_run(${JSON.stringify(code)}, ${JSON.stringify(filename)})`
        );
        renderResult(block, JSON.parse(result));
    } catch (error) {
        renderResult(block, { stdout: "", stderr: "", result: null, images: [], error: String(error) });
    } finally {
        button.disabled = false;
        button.textContent = "Run";
        block.classList.add("gdsf-done");
    }
}

let pyodide = null;

async function run() {
    // Skip blocks already wrapped: with instant navigation `document$` can
    // fire again, and a block must not get a second toolbar or a second run.
    const blocks = [...document.querySelectorAll(".gdsf-exec")].filter(
        (pre) => !pre.closest(".gdsf-block"),
    );
    if (blocks.length === 0) return;

    // Swap each `<pre>` for an editable, highlighted CodeMirror view. If the
    // vendored bundle cannot load, keep the `<pre>` and run it as it is.
    try {
        await loadEditors();
    } catch {
        editorModules = null;
    }
    if (editorModules) watchPalette();

    // `blocks[i]` is the `<pre class="gdsf-exec">`; wrap it in a `.gdsf-block`
    // so the toolbar and output are siblings, not children, of the editor.
    const wrappers = [];
    for (const [index, pre] of blocks.entries()) {
        const code = pre.querySelector("code")?.textContent ?? pre.textContent;
        const block = document.createElement("div");
        block.className = "gdsf-block";
        pre.replaceWith(block);

        if (editorModules) {
            const host = document.createElement("div");
            host.className = "gdsf-editor";
            block.append(host);
            block._gdsfView = new editorModules.EditorView({
                doc: code,
                extensions: [
                    editorModules.basicSetup,
                    editorModules.python(),
                    themeCompartment.of(themeFor()),
                ],
                parent: host,
            });
        } else {
            block.append(pre);
        }

        const toolbar = document.createElement("div");
        toolbar.className = "gdsf-toolbar";
        const button = document.createElement("button");
        button.type = "button";
        button.className = "gdsf-run";
        button.textContent = "Run";
        // Disabled until the interpreter is up, so a click during boot does not
        // race the runtime; `runBlock` re-enables it after every run.
        button.disabled = true;
        const status = document.createElement("span");
        status.className = "gdsf-status";
        toolbar.append(button, status);
        block.prepend(toolbar);
        const output = document.createElement("div");
        output.className = "gdsf-output";
        block.append(output);
        button.addEventListener("click", () => runBlock(pyodide, block, index));
        wrappers.push(block);
    }

    const needsMatplotlib = wrappers.some((block) => {
        const view = block._gdsfView;
        const code = view ? view.state.doc.toString() : block.querySelector("code").textContent;
        return USES_MATPLOTLIB_RE.test(code);
    });

    try {
        pyodide = await boot({ needsMatplotlib });
        await preloadPageFiles(pyodide);
    } catch (error) {
        document.querySelectorAll(".gdsf-status").forEach((node) => {
            node.textContent = `Could not load the browser runtime: ${error}`;
        });
        return;
    }

    for (const [index, block] of wrappers.entries()) {
        block.querySelector(".gdsf-run").disabled = false;
        await runBlock(pyodide, block, index);
    }
}

// `navigation.instant` swaps the page in place, so a load listener only fires
// once; Material's `document$` observable fires on every page, initial one
// included. Without it, fall back to the ordinary load event.
if (typeof document$ !== "undefined" && typeof document$.subscribe === "function") {
    document$.subscribe(() => {
        run();
    });
} else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
} else {
    run();
}
