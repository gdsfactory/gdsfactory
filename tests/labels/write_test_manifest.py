import json
from pathlib import Path

import pandas as pd
import pytest

import gdsfactory as gf
from gdsfactory.samples.sample_reticle import sample_reticle


def test_write_test_manifest() -> None:
    c = sample_reticle()
    gdspath = c.write_gds()
    csvpath = gdspath.with_suffix(".csv")
    gf.labels.write_test_manifest(component=c, csvpath=csvpath)
    df = pd.read_csv(csvpath)
    assert len(df) == 27


def test_write_test_manifest_ports_in_um(tmp_path: Path) -> None:
    """Port centers and widths use µm, like the cell x and y."""
    c = sample_reticle()
    csvpath = tmp_path / "manifest.csv"
    gf.labels.write_test_manifest(component=c, csvpath=csvpath, warn_if_missing=False)
    df = pd.read_csv(csvpath)

    # Every placement of each DoE cell: port name -> (x, y, width) in µm.
    expected: dict[str, list[dict[str, tuple[float, float, float]]]] = {}
    for inst in c.kdb_cell.begin_instances_rec().each():
        cell = c.kcl.dkcells[inst.inst_cell().cell_index()]
        if cell.info.get("doe"):
            trans = inst.dtrans() * inst.inst_dtrans()
            placement = {}
            for port in cell.ports:
                center = (trans * port.dcplx_trans).disp
                placement[port.name] = (center.x, center.y, port.width)
            expected.setdefault(cell.name, []).append(placement)

    for _, row in df.iterrows():
        ports = json.loads(row["ports"])
        assert any(
            all(
                port["center"] == pytest.approx(placement[name][:2])
                and port["width"] == pytest.approx(placement[name][2])
                for name, port in ports.items()
            )
            for placement in expected[row["cell"]]
        ), row["cell"]
