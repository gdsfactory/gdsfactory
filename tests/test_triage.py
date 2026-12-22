"""Tests for scripts/divergences.py (TOML writer) and scripts/triage.py (collector & HTTP API)."""

from __future__ import annotations

import json
import sys
import threading
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import divergences as divmod
import triage


def _seed_workspace(tmp_path: Path) -> Path:
    """Create a minimal repository layout for triage tests."""
    (tmp_path / "divergences.toml").write_text(
        divmod.dump(
            {
                "ring_single_pn": {
                    "kind": "model",
                    "checks": ["gds"],
                    "reason": "slab drawn exact",
                    "page": "ring-single-pn",
                },
                "stale_cell": {
                    "kind": "rounding",
                    "checks": ["gds"],
                    "reason": "old rounding sliver",
                },
                "array_polar": {
                    "kind": "netlist",
                    "checks": ["netlist"],
                    "reason": "12 promoted ports vs 4",
                },
            }
        ),
        encoding="utf-8",
    )

    docs_div = tmp_path / "docs/migration/divergences"
    docs_div.mkdir(parents=True)
    (docs_div / "ring-single-pn.md").write_text(
        "# `ring_single_pn` draws exact\n", encoding="utf-8"
    )
    (docs_div / "index.md").write_text(
        "# Divergences\n\n"
        "| divergence | in one line |\n"
        "| --- | --- |\n"
        "| [Existing](existing.md) | summary |\n\n"
        "## Per-cell divergences\n",
        encoding="utf-8",
    )
    (docs_div / "existing.md").write_text(
        "# Existing model divergence\n", encoding="utf-8"
    )

    # Minimal test files with generated regions.
    comp_dir = tmp_path / "tests/components"
    comp_dir.mkdir(parents=True)
    (comp_dir / "test_components.py").write_text(
        "# gen:divergences:gds:start\nSLIVER_DIVERGENCE = frozenset()\n# gen:divergences:gds:end\n",
        encoding="utf-8",
    )
    (comp_dir / "test_netlists.py").write_text(
        "# gen:divergences:netlist:start\nACCEPTED_DIVERGENCES = frozenset()\n# gen:divergences:netlist:end\n",
        encoding="utf-8",
    )
    ported_comp_dir = tmp_path / "ported/tests/components"
    ported_comp_dir.mkdir(parents=True)
    (ported_comp_dir / "test_upstream_parity.py").write_text(
        "# gen:divergences:parity:start\n_TIME_DEPENDENT = frozenset()\n# gen:divergences:parity:end\n",
        encoding="utf-8",
    )

    # Ported test ledger with a cell GDS failure, parity failure, and a non-cell failure.
    (tmp_path / "ported/tests/LEDGER.md").write_text(
        "# Ledger\n\n"
        "| Date | Commit | Passed | Failed | Errors | Import errors | Skipped (decided/accepted/open) | Xfail |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| 2026-12-08 | `abc1234` | 1500 | 3 | 0 | 0 | 480 (410/69/1) | 0 |\n\n"
        "| Test | Status | Disposition | Reason |\n"
        "| --- | --- | --- | --- |\n"
        "| `tests/components/test_components.py::test_gds[coupler_adiabatic]` | failed | gap | GeometryDifference |\n"
        "| `tests/components/test_components.py::test_gds[stale_cell]` | failed | gap | stale entry: now matches |\n"
        "| `tests/components/test_upstream_parity.py::test_parity_divergences` | failed | gap | assert not {'mzi_lattice_mmi': \"{'mzi': 'mzi'}: different\"} |\n"
        "| `tests/test_pdk.py::test_get_cross_section` | failed | gap | AssertionError |\n",
        encoding="utf-8",
    )

    # Mirror ledger with 1 review and 1 fully-ported entry.
    (tmp_path / "mirror.toml").write_text(
        '[names."gdsfactory.components.pack_doe"]\n'
        'kind = "function"\n'
        'status = "review"\n'
        'note = "needs a porting decision"\n\n'
        '[names."gdsfactory.components.straight"]\n'
        'kind = "function"\n'
        'status = "fully-ported"\n'
        'note = "Straight waveguide."\n',
        encoding="utf-8",
    )

    return tmp_path


def test_divergences_dump_roundtrip_repo_file() -> None:
    cells = divmod.load()
    dumped = divmod.dump(cells)
    reparsed = tomllib.loads(dumped)["cells"]
    assert reparsed == cells


def test_divergences_validate_rejects_bad_entry() -> None:
    divmod.validate(
        {
            "component_sequence": {
                "kind": "labels",
                "checks": ["gds"],
                "reason": "LABEL_INSTANCE differs",
            }
        }
    )
    assert "Labels" in divmod.page(
        {
            "component_sequence": {
                "kind": "labels",
                "checks": ["gds"],
                "reason": "LABEL_INSTANCE differs",
            }
        }
    )
    with pytest.raises(ValueError, match="unknown kind"):
        divmod.validate({"foo": {"kind": "bogus", "checks": ["gds"], "reason": "x"}})
    with pytest.raises(ValueError, match="checks"):
        divmod.validate({"foo": {"kind": "rounding", "checks": [], "reason": "x"}})
    with pytest.raises(ValueError, match="no reason"):
        divmod.validate(
            {"foo": {"kind": "rounding", "checks": ["gds"], "reason": "   "}}
        )


def test_triage_collect_buckets_and_links(tmp_path: Path) -> None:
    ws = _seed_workspace(tmp_path)
    report = triage.collect(root=ws)

    by_name = {c["name"]: c for c in report["cells"]}
    assert by_name["coupler_adiabatic"]["bucket"] == "needs_decision"
    assert by_name["coupler_adiabatic"]["checks"]["gds"]["status"] == "differs"
    assert by_name["mzi_lattice_mmi"]["bucket"] == "needs_decision"
    assert by_name["mzi_lattice_mmi"]["checks"]["parity"]["status"] == "differs"

    assert by_name["stale_cell"]["bucket"] == "stale"
    assert by_name["stale_cell"]["checks"]["gds"]["status"] == "stale"

    assert by_name["ring_single_pn"]["bucket"] == "accepted"
    assert by_name["array_polar"]["bucket"] == "accepted"
    assert "test_netlists" in by_name["array_polar"]["repro"]["netlist"]

    assert report["summary"] == {
        "needs_decision": 2,
        "stale": 1,
        "accepted": 2,
        "decomp": 0,
        "no_ref": 0,
        "ok": 0,
        "total_cells": 5,
        "other_failures": 1,
        "api_review": 1,
        "mirrors_total": 0,
        "mirrors_review": 0,
        "mirrors_type_divergence": 0,
        "mirrors_pending": 0,
        "mirrors_diverged": 0,
        "mirrors_clean": 0,
        "mirrors_with_example": 0,
    }
    assert (
        report["other_failures"][0]["test"]
        == "tests/test_pdk.py::test_get_cross_section"
    )
    assert report["api_review"][0]["name"] == "gdsfactory.components.pack_doe"


def test_triage_reads_default_parity_source(tmp_path: Path) -> None:
    # Without --parity-log, target/parity.log is read when present (as CI
    # passes it), and `sources` names it so the dashboard can show what fed
    # the parity check.
    ws = _seed_workspace(tmp_path)
    (ws / "target").mkdir()
    (ws / "target/parity.log").write_text(
        "parity seed: 0\n"
        "E   AssertionError: parity divergences:\n"
        "E       coupler_adiabatic: {'length': 12.0}: different\n"
        "E   assert not {'coupler_adiabatic': \"{'length': 12.0}: different\"}\n",
        encoding="utf-8",
    )

    report = triage.collect(root=ws, include_all_cells=False, include_recorded=False)
    sources = report["sources"]
    assert sources["include_recorded"] is False
    assert "benchmark" not in sources
    assert sources["parity_checked"] is True
    assert sources["parity_log_path"] == "target/parity.log"
    assert sources["parity_seed"] == "0"
    assert sources["ledger"] is None

    by_name = {c["name"]: c for c in report["cells"]}
    assert by_name["coupler_adiabatic"]["checks"]["parity"]["status"] == "differs"

    # An explicit missing source reads nothing, and `sources` says so.
    bare = triage.collect(
        root=ws,
        parity_log=ws / "missing.log",
        include_all_cells=False,
        include_recorded=False,
    )
    assert bare["sources"]["parity_checked"] is False
    assert bare["sources"]["parity_log_path"] is None


def _http_json(
    url: str, method: str = "GET", payload: dict | None = None
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_triage_server_interactive_mutations(tmp_path: Path) -> None:
    ws = _seed_workspace(tmp_path)
    app = triage.TriageApp(root=ws)
    server = triage.start_server(app, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # HTML index serves cleanly.
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            assert b"Parity Triage" in resp.read()

        # GET /api/state
        code, state = _http_json(f"{base}/api/state")
        assert code == 200
        assert state["summary"]["needs_decision"] == 2

        # Accept `coupler_adiabatic` -> writes divergences.toml + ported tests + cells.md.
        code, res = _http_json(
            f"{base}/api/divergences/coupler_adiabatic",
            method="POST",
            payload={
                "kind": "model",
                "checks": ["gds"],
                "reason": "test acceptance reason",
            },
        )
        assert code == 200
        assert "divergences.toml" in res["changed"]
        assert "tests/components/test_components.py" in res["changed"]
        assert "docs/migration/divergences/cells.md" in res["changed"]
        assert res["state"]["summary"]["needs_decision"] == 1
        assert (
            '"coupler_adiabatic"'
            in (ws / "tests/components/test_components.py").read_text()
        )

        # Delete `stale_cell` -> removes from divergences.toml.
        code, res = _http_json(f"{base}/api/divergences/stale_cell", method="DELETE")
        assert code == 200
        assert res["state"]["summary"]["stale"] == 0
        assert (
            "stale_cell"
            not in tomllib.loads((ws / "divergences.toml").read_text())["cells"]
        )

        # Create a new model divergence page -> creates file & adds index row.
        code, res = _http_json(
            f"{base}/api/model-pages",
            method="POST",
            payload={
                "slug": "test-divergence",
                "title": "Test divergence title",
                "summary": "One line summary",
            },
        )
        assert code == 200
        assert (ws / "docs/migration/divergences/test-divergence.md").exists()
        assert (
            "test-divergence.md"
            in (ws / "docs/migration/divergences/index.md").read_text()
        )

        # Validation error returns 400.
        code, err = _http_json(
            f"{base}/api/divergences/coupler_adiabatic",
            method="POST",
            payload={"kind": "invalid", "checks": ["gds"], "reason": "x"},
        )
        assert code == 400
        assert "unknown kind" in err["error"]

        for endpoint in (
            "cell/not_a_real_cell/visual",
            "cell/not_a_real_cell/netlist",
            "cache/ref/not_a_real_cell/ours.png",
        ):
            code, err = _http_json(f"{base}/api/{endpoint}")
            assert code == 404
            assert err["error"] == "unknown cell"

        # GET /api/cell/<name>/netlist returns structured JSON.
        code, nl = _http_json(f"{base}/api/cell/array_polar/netlist")
        assert code == 200
        assert nl["status"] == "no_ref"
    finally:
        server.shutdown()
        server.server_close()


def _symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows did not grant symlink creation privileges")
        raise


def test_model_page_is_created_only_as_a_new_file(tmp_path: Path) -> None:
    docs = tmp_path / "docs/migration/divergences"
    docs.mkdir(parents=True)
    page = docs / "existing.md"
    page.write_text("original")
    payload = {"title": "Title", "summary": "Summary"}
    with pytest.raises(ValueError, match="already exists"):
        triage.create_model_page({**payload, "slug": "existing"}, root=tmp_path)
    assert page.read_text() == "original"
    with pytest.raises(ValueError, match="invalid slug"):
        triage.create_model_page({**payload, "slug": "../other"}, root=tmp_path)


def test_model_page_rejects_a_dangling_symlink(tmp_path: Path) -> None:
    docs = tmp_path / "docs/migration/divergences"
    docs.mkdir(parents=True)
    outside = tmp_path / "outside.md"
    _symlink(docs / "linked.md", outside)
    payload = {"title": "Title", "summary": "Summary", "slug": "linked"}
    with pytest.raises(ValueError, match="already exists"):
        triage.create_model_page(payload, root=tmp_path)
    assert not outside.exists()


def test_triage_netlist_comparison_and_live_check(tmp_path: Path) -> None:
    # Real cell matching its recorded netlist in this repository.
    nl = triage.compare_netlist("edge_coupler_array_with_loopback")
    assert nl["status"] == "same"
    assert nl["instances_match"] is True
    assert nl["ports_match"] is True
    assert nl["nets_match"] is True
    assert nl["summary"]["ours_instances"] == nl["summary"]["ref_instances"] == 7
    assert nl["summary"]["ours_nets"] == nl["summary"]["ref_nets"] == 8

    # Seed a temp workspace where `edge_coupler_array_with_loopback` is accepted
    # under `netlist` and matches its recorded netlist (stale), while `straight`
    # differs from a recorded netlist with extra nets (stays accepted with a live reason).
    reg_dir = tmp_path / "tests/test-data-regression"
    reg_dir.mkdir(parents=True)
    (reg_dir / "test_netlists_edge_coupler_array_with_loopback_.yml").write_text(
        (
            ROOT
            / "tests/test-data-regression/test_netlists_edge_coupler_array_with_loopback_.yml"
        ).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (reg_dir / "test_netlists_straight_.yml").write_text(
        "instances: {}\nnets:\n  - p1: a,o1\n    p2: b,o2\nports: {}\n",
        encoding="utf-8",
    )
    (tmp_path / "divergences.toml").write_text(
        divmod.dump(
            {
                "edge_coupler_array_with_loopback": {
                    "kind": "netlist",
                    "checks": ["netlist"],
                    "reason": "old netlist diff",
                },
                "straight": {
                    "kind": "netlist",
                    "checks": ["netlist"],
                    "reason": "synthetic net diff",
                },
            }
        ),
        encoding="utf-8",
    )

    report = triage.collect(root=tmp_path, live_gds=False, live_netlist=True)
    assert report["sources"]["live_netlist_checked"] is True
    by_name = {c["name"]: c for c in report["cells"]}

    assert by_name["edge_coupler_array_with_loopback"]["bucket"] == "stale"
    assert (
        by_name["edge_coupler_array_with_loopback"]["checks"]["netlist"]["status"]
        == "stale"
    )
    assert (
        by_name["edge_coupler_array_with_loopback"]["checks"]["netlist"]["reason"]
        == "now matches recorded netlist"
    )

    assert by_name["straight"]["bucket"] == "accepted"
    assert by_name["straight"]["checks"]["netlist"]["status"] == "accepted"
    assert (
        "nets: gdsfactory10 0 vs ref 1"
        in by_name["straight"]["checks"]["netlist"]["reason"]
    )


def test_triage_all_cells_no_blindspots(tmp_path: Path) -> None:
    # Real repository: all gf.components cells are enumerated, skip_test sets are parsed,
    # and missing refs are surfaced rather than hidden.
    skips = triage.load_skip_tests(ROOT)
    assert "die_frame_phix" in skips["gds"]
    assert "coupler_bend" in skips["netlist"]

    # No parity log, whatever a local parity sweep has left in the checkout:
    # that check did not run.
    report = triage.collect(
        root=ROOT,
        parity_log=tmp_path / "no-parity.log",
        live_gds=False,
        include_all_cells=True,
    )
    lib_cells = triage.list_library_cells()
    by_name = {c["name"]: c for c in report["cells"]}
    assert report["sources"]["include_recorded"] is False
    assert report["summary"]["total_cells"] >= len(lib_cells)
    for name in lib_cells:
        assert name in by_name
    assert by_name["straight"]["bucket"] == "ok"
    assert by_name["straight"]["checks"]["parity"]["status"] == "not_run"
    assert by_name["mzi_lattice_mmi"]["checks"]["parity"]["status"] == "not_run"
    assert by_name["die_frame_phix"]["test_skipped"]["gds"] is True
    assert by_name["coupler_bend"]["test_skipped"]["netlist"] is True
    # component_sequence has no committed reference GDS, but its labels-only
    # gds divergence is recorded in divergences.toml, so the check is accepted.
    assert by_name["component_sequence"]["checks"]["gds"]["status"] == "accepted"

    # Cached live projection distinguishes connectivity diffs (`needs_decision`)
    # from component decomposition diffs (`decomp`).
    cached_report = triage.collect(
        root=tmp_path,
        include_all_cells=False,
        cached_live=(
            {
                "loop_mirror": {
                    "status": "same",
                    "reason": "identical to reference GDS",
                },
                "mmi1x2": {"status": "same", "reason": "identical to reference GDS"},
            },
            {
                "loop_mirror": {
                    "status": "differs",
                    "instances_match": True,
                    "reason": "instances match (7), ports match (1), nets: gdsfactory10 0 vs ref 7",
                },
                "mmi1x2": {
                    "status": "differs",
                    "instances_match": False,
                    "reason": "instances: gdsfactory10 3 vs ref 0, ports match (3), nets: gdsfactory10 2 vs ref 0",
                },
            },
        ),
    )
    c_by = {c["name"]: c for c in cached_report["cells"]}
    assert c_by["loop_mirror"]["bucket"] == "needs_decision"
    assert c_by["loop_mirror"]["checks"]["netlist"]["status"] == "differs"
    assert c_by["mmi1x2"]["bucket"] == "decomp"
    assert c_by["mmi1x2"]["checks"]["netlist"]["status"] == "decomp"


def test_triage_parse_cell_parity_output_and_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Output parser cases.
    ok_res = triage.parse_cell_parity_output(
        "straight", 0, "2 passed in 1.2s", examples=50, seed=42, elapsed_s=1.2
    )
    assert ok_res["status"] == "same"
    assert "50 examples passed" in ok_res["reason"]
    assert ok_res["repro"] == "just parity-cell straight 50 --hypothesis-seed=42"

    sliver_res = triage.parse_cell_parity_output(
        "coupler_bend",
        0,
        "UserWarning: sliver-scale geometry divergence (tolerated) in 1 cell(s): coupler_bend",
        examples=50,
        seed=7,
        elapsed_s=2.0,
    )
    assert sliver_res["status"] == "same"
    assert "tolerated sliver" in sliver_res["reason"]

    diff_res = triage.parse_cell_parity_output(
        "array_polar",
        1,
        "E   AssertionError: parity divergences:\nE     array_polar: {'n_items': 6}: port-difference\n",
        examples=100,
        seed=99,
        elapsed_s=3.4,
    )
    assert diff_res["status"] == "differs"
    assert diff_res["reason"] == "{'n_items': 6}: port-difference"

    excl_res = triage.parse_cell_parity_output(
        "version_stamp",
        2,
        "ValueError: GDSF_PARITY_CELLS names unknown cells: ['version_stamp']",
        examples=50,
        seed=1,
        elapsed_s=0.3,
    )
    assert excl_res["status"] == "no_ref"

    # 2. Server endpoint POST /api/cell/<cell>/parity updates state & persists across mutations.
    ws = _seed_workspace(tmp_path)
    app = triage.TriageApp(root=ws)
    server = triage.start_server(app, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Invalid examples -> 400.
        code, err = _http_json(
            f"{base}/api/cell/straight/parity",
            method="POST",
            payload={"examples": 0},
        )
        assert code == 400
        assert "examples" in err["error"]

        def fake_run(
            cell_name: str,
            *,
            examples: int = 100,
            seed: int | None = None,
            root: Path = ROOT,
            timeout_s: int = 600,
        ) -> dict:
            assert cell_name == "straight"
            assert examples == 50
            return {
                "cell": cell_name,
                "status": "differs",
                "reason": "{'length': 12.3}: port-difference",
                "examples": examples,
                "seed": 12345,
                "elapsed_s": 0.5,
                "repro": "just parity-cell straight 50 --hypothesis-seed=12345",
                "output": "parity divergences:\n  straight: {'length': 12.3}: port-difference",
            }

        monkeypatch.setattr(triage, "run_cell_parity", fake_run)
        code, res = _http_json(
            f"{base}/api/cell/straight/parity",
            method="POST",
            payload={"examples": 50},
        )
        assert code == 200
        assert res["result"]["status"] == "differs"
        by_name = {c["name"]: c for c in res["state"]["cells"]}
        assert by_name["straight"]["bucket"] == "needs_decision"
        assert by_name["straight"]["checks"]["parity"]["status"] == "differs"
        assert by_name["straight"]["parity_run"]["seed"] == 12345

        # Accept straight under parity -> parity_run stays cached and bucket becomes accepted.
        code, res2 = _http_json(
            f"{base}/api/divergences/straight",
            method="POST",
            payload={
                "kind": "model",
                "checks": ["parity"],
                "reason": "accepted parity diff",
            },
        )
        assert code == 200
        by_name2 = {c["name"]: c for c in res2["state"]["cells"]}
        assert by_name2["straight"]["bucket"] == "accepted"
        assert by_name2["straight"]["checks"]["parity"]["status"] == "accepted"
        assert by_name2["straight"]["parity_run"]["seed"] == 12345
    finally:
        server.shutdown()
        server.server_close()


def test_comparison_worker_does_not_inherit_parent_store(tmp_path: Path) -> None:
    import gdsfactory as gf

    gf.open_store(str(tmp_path / "parent.gdsf"))
    parent = gf.store_path()
    with triage._comparison_pool() as pool:
        assert pool.submit(gf.store_path).result(timeout=60) != parent


def test_triage_export_static(tmp_path: Path) -> None:
    out_dir = tmp_path / "status-site"
    state = triage.export_static(
        out_dir,
        # Five jobs exercise the process pool rather than the serial path.
        cell_names=[
            "straight",
            "ring_single_pn",
            "edge_coupler_array_with_loopback",
            "mmi1x2",
            "bend_euler",
        ],
    )

    assert state["sources"]["static_export"] is True
    assert state["summary"]["total_cells"] == 5
    for name in ("mmi1x2", "bend_euler"):
        meta = json.loads((out_dir / f"data/cells/{name}.json").read_text())
        assert "error" not in meta, meta.get("error")

    index_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "window.TRIAGE_STATIC = true;" in index_html
    assert "/issues/new?" in index_html
    status_url = state["sources"]["status_url"]
    assert isinstance(status_url, str) and status_url.endswith("/status/")

    saved_state = json.loads((out_dir / "data/state.json").read_text(encoding="utf-8"))
    assert saved_state["summary"] == state["summary"]

    # Identical cell reuses ours.png for ref and has no xor.png.
    straight_meta = json.loads(
        (out_dir / "data/cells/straight.json").read_text(encoding="utf-8")
    )
    assert straight_meta["has_differences"] is False
    assert straight_meta["images"]["ours"] == "data/img/straight/ours.png"
    assert straight_meta["images"]["ref"] == "data/img/straight/ours.png"
    assert straight_meta["images"]["xor"] is None
    assert (out_dir / "data/img/straight/ours.png").exists()
    assert not (out_dir / "data/img/straight/ref.png").exists()

    # Differing cell writes distinct ours.png, ref.png, and xor.png. It is a
    # recorded model divergence (`ring_single_pn` draws the undoped slab exact),
    # so it keeps differing from its reference while the geometry stays put.
    pn_meta = json.loads(
        (out_dir / "data/cells/ring_single_pn.json").read_text(encoding="utf-8")
    )
    assert pn_meta["has_differences"] is True
    assert pn_meta["images"]["ref"] == "data/img/ring_single_pn/ref.png"
    assert pn_meta["images"]["xor"] == "data/img/ring_single_pn/xor.png"
    assert (out_dir / "data/img/ring_single_pn/ours.png").exists()
    assert (out_dir / "data/img/ring_single_pn/ref.png").exists()
    assert (out_dir / "data/img/ring_single_pn/xor.png").exists()

    # Explicit --parity-log populates parity check statuses without pulling in LEDGER.md.
    parity_log = tmp_path / "parity.log"
    parity_log.write_text(
        "parity seed: 0\n"
        "UserWarning: sliver-scale geometry divergence (tolerated) in 1 cell(s): edge_coupler_array_with_loopback\n"
        "E   AssertionError: parity divergences:\n"
        "E       coupler_straight: {'length': 12.0}: different\n"
        "E   assert not {'coupler_straight': \"{'length': 12.0}: different\"}\n",
        encoding="utf-8",
    )
    state_p = triage.export_static(
        tmp_path / "status-with-parity",
        parity_log=parity_log,
        cell_names=[
            "straight",
            "coupler_adiabatic",
            "coupler_straight",
            "edge_coupler_array_with_loopback",
        ],
    )
    assert state_p["sources"]["parity_checked"] is True
    assert state_p["sources"]["parity_seed"] == "0"
    assert state_p["sources"]["include_recorded"] is False
    by_p = {c["name"]: c for c in state_p["cells"]}
    assert by_p["straight"]["checks"]["parity"]["status"] == "ok"
    assert "seed 0" in by_p["straight"]["checks"]["parity"]["reason"]
    assert (
        by_p["edge_coupler_array_with_loopback"]["checks"]["parity"]["status"] == "ok"
    )
    assert (
        "tolerated"
        in by_p["edge_coupler_array_with_loopback"]["checks"]["parity"]["reason"]
    )
    # The corrected adiabatic taper is an accepted difference from v9.51.
    assert by_p["coupler_adiabatic"]["checks"]["parity"]["status"] == "accepted"
    assert by_p["coupler_straight"]["checks"]["parity"]["status"] == "differs"
    assert (
        "{'length': 12.0}: different"
        in by_p["coupler_straight"]["checks"]["parity"]["reason"]
    )


def test_triage_scan_and_update_mirrors(tmp_path: Path) -> None:
    # Real repository scan discovers @mirrors decorators and classifies buckets.
    real_mirrors = triage.scan_mirrors(ROOT)
    assert len(real_mirrors) > 100
    assert {m["bucket"] for m in real_mirrors} <= {
        "review",
        "type_divergence",
        "pending",
        "diverged",
        "clean",
    }
    assert any(m["bucket"] == "clean" for m in real_mirrors)
    assert any(m["path"] == "gdsfactory.routing.route_single" for m in real_mirrors)

    # Interactive mutation via POST /api/mirrors in an isolated workspace.
    ws = _seed_workspace(tmp_path)
    mod_path = ws / "python/gdsfactory/sample_mod.py"
    mod_path.parent.mkdir(parents=True)
    mod_path.write_text(
        "from gdsfactory._migration import mirrors\n\n"
        "@mirrors(\n"
        '    "gdsfactory.sample_mod.foo",\n'
        '    review=("old_arg", "other_arg"),\n'
        ")\n"
        "def foo(x=1):\n"
        "    return x\n",
        encoding="utf-8",
    )

    app = triage.TriageApp(root=ws)
    server = triage.start_server(app, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, state = _http_json(f"{base}/api/state")
        assert code == 200
        assert state["summary"]["mirrors_total"] == 1
        assert state["summary"]["mirrors_review"] == 1
        assert state["mirrors"][0]["params"] == ["x"]

        # A client must identify the scanned source, not supply a filesystem path.
        code, err = _http_json(
            f"{base}/api/mirrors",
            method="POST",
            payload={
                "file": str(mod_path.resolve()),
                "name": "foo",
                "path": "gdsfactory.sample_mod.foo",
            },
        )
        assert code == 400
        assert "invalid target file" in err["error"]

        # Reclassify old_arg -> removed, other_arg -> alternative.
        code, res = _http_json(
            f"{base}/api/mirrors",
            method="POST",
            payload={
                "file": "python/gdsfactory/sample_mod.py",
                "name": "foo",
                "path": "gdsfactory.sample_mod.foo",
                "alternative": {"other_arg": "x"},
                "pending": [],
                "removed": {"old_arg": "not supported in gdsfactory10"},
                "review": [],
                "adds": [],
            },
        )
        assert code == 200
        assert res["changed"] == ["python/gdsfactory/sample_mod.py"]
        assert res["state"]["summary"]["mirrors_review"] == 0
        assert res["state"]["summary"]["mirrors_diverged"] == 1

        updated_src = mod_path.read_text(encoding="utf-8")
        assert "not supported in gdsfactory10" in updated_src
        assert "alternative=" in updated_src
        assert "def foo(x=1):" in updated_src

        # POST /api/run-example executes a snippet and returns stdout/result/PNGs.
        code, run_res = _http_json(
            f"{base}/api/run-example",
            method="POST",
            payload={
                "source": "import gdsfactory as gf\nprint('hi')\ngf.snap.snap_to_grid2x(1.0014)"
            },
        )
        assert code == 200
        assert run_res["ok"] is True
        assert "hi" in run_res["stdout"]
        assert "1.002" in str(run_res["result"])
    finally:
        server.shutdown()
        server.server_close()


def test_triage_mirrors_upstream_v951_resolution_and_signatures(tmp_path: Path) -> None:
    """scan_mirrors extracts full local signatures and resolves gdsfactory9 v9.51.0 metadata."""
    ws = _seed_workspace(tmp_path)

    # Local mirrored module with multiline typed signature, re-export, and class method.
    local_mod = ws / "python/gdsfactory/sample_mod.py"
    local_mod.parent.mkdir(parents=True)
    local_mod.write_text(
        "from gdsfactory._migration import mirrors\n\n"
        '@mirrors("gdsfactory.sample_mod.foo", review=("legacy",))\n'
        "def foo(\n"
        "    x: int = 1,\n"
        '    label: str = "WG",\n'
        ") -> int:\n"
        '    """Local foo docstring."""\n'
        "    return x\n\n"
        "class Widget:\n"
        '    @mirrors("gdsfactory.sample_mod.Widget.activate")\n'
        "    def activate(self, force: bool = False) -> None:\n"
        '        """Local activate."""\n\n'
        '@mirrors("gdsfactory.pkg.reexported")\n'
        "def reexported(a=0):\n"
        "    return a\n\n"
        '@mirrors("gdsfactory.sample_mod.only_local")\n'
        "def only_local():\n"
        "    return None\n",
        encoding="utf-8",
    )

    # Seed an offline cached gdsfactory9 v9.51.0 tree inside the temp workspace.
    up_pkg = ws / "target/triage/upstream-v9.51.0/gdsfactory"
    (up_pkg / "pkg").mkdir(parents=True)
    (up_pkg / "sample_mod.py").write_text(
        "def foo(\n"
        "    x: int = 1,\n"
        '    label: str = "WG",\n'
        "    legacy: bool = False,\n"
        ") -> int:\n"
        '    """gdsfactory9 foo docstring.\n\n'
        "    Args:\n"
        "        legacy: old flag.\n"
        '    """\n'
        "    return x\n\n"
        "class Widget:\n"
        "    def activate(self, force: bool = False) -> None:\n"
        '        """gdsfactory9 activate docstring."""\n',
        encoding="utf-8",
    )
    (up_pkg / "pkg/__init__.py").write_text(
        "from .impl import reexported\n",
        encoding="utf-8",
    )
    (up_pkg / "pkg/impl.py").write_text(
        "def reexported(a: float = 0.0) -> float:\n"
        '    """gdsfactory9 re-exported helper."""\n'
        "    return a\n",
        encoding="utf-8",
    )

    mirrors = triage.scan_mirrors(ws)
    by_path = {m["path"]: m for m in mirrors}

    # Local signature is extracted verbatim without trailing colon or extra indentation.
    assert by_path["gdsfactory.sample_mod.foo"]["signature"] == (
        'def foo(\n    x: int = 1,\n    label: str = "WG",\n) -> int'
    )
    assert by_path["gdsfactory.sample_mod.Widget.activate"]["signature"] == (
        "def activate(self, force: bool = False) -> None"
    )

    # gdsfactory9 v9.51.0 link, signature, and docstring resolved for direct, method, and re-export.
    up_foo = by_path["gdsfactory.sample_mod.foo"]["upstream"]
    assert up_foo is not None
    assert up_foo["tag"] == "v9.51.0"
    assert up_foo["file"] == "gdsfactory/sample_mod.py"
    assert up_foo["line"] == 1
    assert (
        up_foo["url"]
        == "https://github.com/gdsfactory/gdsfactory/blob/v9.51.0/gdsfactory/sample_mod.py#L1"
    )
    assert "legacy: bool = False" in up_foo["signature"]
    assert "gdsfactory9 foo docstring." in up_foo["doc"]

    up_act = by_path["gdsfactory.sample_mod.Widget.activate"]["upstream"]
    assert up_act is not None
    assert up_act["file"] == "gdsfactory/sample_mod.py"
    assert up_act["line"] == 14
    assert up_act["signature"] == "def activate(self, force: bool = False) -> None"
    assert up_act["doc"] == "gdsfactory9 activate docstring."

    up_re = by_path["gdsfactory.pkg.reexported"]["upstream"]
    assert up_re is not None
    assert up_re["file"] == "gdsfactory/pkg/impl.py"
    assert up_re["line"] == 1
    assert (
        up_re["url"]
        == "https://github.com/gdsfactory/gdsfactory/blob/v9.51.0/gdsfactory/pkg/impl.py#L1"
    )
    assert up_re["signature"] == "def reexported(a: float = 0.0) -> float"
    assert up_re["doc"] == "gdsfactory9 re-exported helper."

    # Local-only helper cleanly returns upstream = None.
    assert by_path["gdsfactory.sample_mod.only_local"]["upstream"] is None


def test_triage_mirrors_validation_and_overload_resolution(tmp_path: Path) -> None:
    """POST /api/mirrors rejects nonsensical labels and resolves past @overload stubs."""
    ws = _seed_workspace(tmp_path)

    local_mod = ws / "python/gdsfactory/sample_mod.py"
    local_mod.parent.mkdir(parents=True)
    local_mod.write_text(
        "from gdsfactory._migration import mirrors\n\n"
        '@mirrors("gdsfactory.sample_mod.diff_like", review=("sliver_tolerance",))\n'
        "def diff_like(ref_file, run_file, sliver_tolerance=1, local_only=False):\n"
        '    """Local diff_like."""\n'
        "    return (ref_file, run_file)\n",
        encoding="utf-8",
    )

    up_pkg = ws / "target/triage/upstream-v9.51.0/gdsfactory"
    up_pkg.mkdir(parents=True)
    (up_pkg / "sample_mod.py").write_text(
        "from typing import overload\n\n"
        "@overload\n"
        "def diff_like(ref_file: str, run_file: str) -> bool: ...\n\n"
        "def diff_like(\n"
        "    ref_file: str,\n"
        "    run_file: str,\n"
        "    sliver_tolerance: int = 1,\n"
        "    upstream_only: bool = False,\n"
        ") -> bool:\n"
        '    """Real implementation docstring."""\n'
        "    return False\n",
        encoding="utf-8",
    )

    mirrors = triage.scan_mirrors(ws)
    assert len(mirrors) == 1
    up = mirrors[0]["upstream"]
    assert up is not None
    # Resolved past the @overload stub to the real def with its docstring and params.
    assert up["line"] == 6
    assert up["doc"] == "Real implementation docstring."
    assert up["params"] == ["ref_file", "run_file", "sliver_tolerance", "upstream_only"]
    assert up["has_var_kw"] is False

    base_payload = {
        "file": "python/gdsfactory/sample_mod.py",
        "name": "diff_like",
        "path": "gdsfactory.sample_mod.diff_like",
        "alternative": {},
        "pending": [],
        "removed": {},
        "review": [],
        "adds": [],
    }

    # Applying `adds` to an argument that exists in gdsfactory9 is rejected.
    with pytest.raises(ValueError, match="already exists in gdsfactory9"):
        triage.update_mirrors_decorator(
            {**base_payload, "adds": ["sliver_tolerance"]}, root=ws
        )

    # Applying `adds` to an argument not in the local signature is rejected.
    with pytest.raises(ValueError, match="not a parameter"):
        triage.update_mirrors_decorator(
            {**base_payload, "adds": ["upstream_only"]}, root=ws
        )

    # Applying `removed` / `review` to a local-only parameter is rejected.
    with pytest.raises(ValueError, match="gdsfactory10-only parameter"):
        triage.update_mirrors_decorator(
            {**base_payload, "removed": {"local_only": "not needed"}}, root=ws
        )

    # `alternative` target must be an actual local parameter.
    with pytest.raises(ValueError, match="target 'bogus' is not a parameter"):
        triage.update_mirrors_decorator(
            {**base_payload, "alternative": {"upstream_only": "bogus"}}, root=ws
        )

    # Duplicate argument across buckets is rejected.
    with pytest.raises(ValueError, match="listed in both"):
        triage.update_mirrors_decorator(
            {
                **base_payload,
                "review": ["sliver_tolerance"],
                "pending": ["sliver_tolerance"],
            },
            root=ws,
        )

    # Applying `removed` to a gdsfactory9 arg still in local signature + `adds` to local-only arg
    # + `type_divergence` on shared param & return + `review` dict with recommendation succeeds!
    changed = triage.update_mirrors_decorator(
        {
            **base_payload,
            "removed": {"sliver_tolerance": "not supported in gdsfactory10"},
            "review": {"upstream_only": "removed: unused gdsfactory9 flag"},
            "type_divergence": {
                "ref_file": "PathType vs kdb.Layout",
                "return": "DiffResult vs bool",
            },
            "adds": ["local_only"],
        },
        root=ws,
    )
    assert changed == ["python/gdsfactory/sample_mod.py"]
    src = local_mod.read_text(encoding="utf-8")
    assert '"sliver_tolerance": "not supported in gdsfactory10"' in src
    assert '"upstream_only": "removed: unused gdsfactory9 flag"' in src
    assert "type_divergence={" in src
    assert '"return": "DiffResult vs bool"' in src
    assert 'adds=("local_only",)' in src

    # Rescan picks up review recommendations and type_divergence cleanly.
    rescanned = triage.scan_mirrors(ws)[0]
    assert rescanned["review"] == {"upstream_only": "removed: unused gdsfactory9 flag"}
    assert rescanned["type_divergence"] == {
        "ref_file": "PathType vs kdb.Layout",
        "return": "DiffResult vs bool",
    }

    # Stale type_divergence on non-local parameter is rejected.
    with pytest.raises(
        ValueError, match="type_divergence\\['upstream_only'\\] is not a parameter"
    ):
        triage.update_mirrors_decorator(
            {**base_payload, "type_divergence": {"upstream_only": "not local"}},
            root=ws,
        )


def test_triage_source_tag_matches_the_upstream_pin() -> None:
    """The API view links the same gdsfactory release the oracle runs."""
    lock = tomllib.loads((ROOT / "upstream/uv.lock").read_text(encoding="utf-8"))
    (pinned,) = [p["version"] for p in lock["package"] if p["name"] == "gdsfactory"]
    assert triage.UPSTREAM_GF9_TAG == f"v{pinned}"


def test_triage_args_resolve_component_markers_at_any_depth() -> None:
    """`{__gdsf_component__ = name}` becomes a component, even inside lists and dicts."""
    params = triage.resolve_components(
        {
            "a": {"__gdsf_component__": "x"},
            "b": [[{"__gdsf_component__": "y"}, "o1"]],
            "c": 1,
        },
        lambda name: f"<{name}>",
    )
    assert params == {"a": "<x>", "b": [["<y>", "o1"]], "c": 1}


def test_triage_args_feed_both_sides() -> None:
    """Every cell in `triage_args.toml` builds with its arguments, and gdsfactory9 gets the same."""
    import gdsfactory as gf

    table = triage.load_triage_args()
    assert "component_sequence" in table
    assert (
        triage.upstream_default_params("component_sequence")
        == table["component_sequence"]
    )
    assert triage.upstream_default_params("no_such_cell") == {}
    for name in table:
        if hasattr(gf.components, name):
            assert triage.build_cell(name) is not None, name


def test_triage_label_only_diff_reason_and_export(tmp_path: Path) -> None:
    """A label-only GDS diff reports labels clearly instead of `XOR 0 µm² on `."""
    import gdsfactory as gf
    from gdsfactory.difftest import read_top_cell

    ref_comp = gf.Component("label_ref")
    ref_comp.add_polygon([(0, 0), (10, 0), (10, 1), (0, 1)], layer=(1, 0))
    ref_gds = tmp_path / "ref.gds"
    gf.write_gds([ref_comp], str(ref_gds))

    ours_comp = gf.Component("label_ours")
    ours_comp.add_polygon([(0, 0), (10, 0), (10, 1), (0, 1)], layer=(1, 0))
    ours_comp.add_label(text="D1", position=(5.0, 0.5), layer=(206, 0))
    ours_comp.add_label(text="-1", position=(1.0, 0.5), layer=(206, 0))
    ours_gds = tmp_path / "ours.gds"
    gf.write_gds([ours_comp], str(ours_gds))

    _, res = triage._diff_gds_worker(("demo", str(ref_gds), str(ours_gds)))
    assert res["status"] == "differs"
    assert res["xor_area"] == 0.0
    assert (
        res["reason"]
        == "labels only (geometry identical): 2 only in gdsfactory10 on 206/0"
    )

    label_diff = triage._compare_labels(
        read_top_cell(str(ref_gds)), read_top_cell(str(ours_gds))
    )
    assert label_diff["differs"] is True
    assert label_diff["only_ours_total"] == 2
    assert label_diff["only_ref_total"] == 0
    assert label_diff["layers"] == ["206/0"]
    assert [row["text"] for row in label_diff["items"]] == ["-1", "D1"]

    cell_json = tmp_path / "demo.json"
    _, exp = triage._export_cell_worker(
        {
            "name": "demo",
            "ours_gds": str(ours_gds),
            "ref_gds": str(ref_gds),
            "ref_label": "Reference GDS",
            "source": "ref",
            "available_sources": ["ref"],
            "netlist": {"status": "no_ref"},
            "ports": [],
            "img_dir": str(tmp_path / "img"),
            "cell_json": str(cell_json),
        }
    )
    assert exp["status"] == "differs"
    assert (
        exp["reason"]
        == "labels only (geometry identical): 2 only in gdsfactory10 on 206/0"
    )

    payload = json.loads(cell_json.read_text(encoding="utf-8"))
    assert payload["has_differences"] is True
    assert payload["layers"] == []
    assert payload["images"]["xor"] is None
    assert payload["labels"]["differs"] is True
    assert payload["labels"]["only_ours_total"] == 2


def test_triage_mkdir_p_repairs_dangling_symlink(tmp_path: Path) -> None:
    """`_mkdir_p` recreates the missing target of a dangling symlink (e.g. `mbx gc`)."""
    real_target = tmp_path / "cache" / "target"
    link = tmp_path / "target"
    _symlink(link, real_target, directory=True)
    assert link.is_symlink() and not link.exists()

    leaf = link / "triage" / "cache"
    triage._mkdir_p(leaf)
    assert real_target.is_dir()
    assert leaf.is_dir()
