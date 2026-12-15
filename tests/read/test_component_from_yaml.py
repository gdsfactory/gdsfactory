from __future__ import annotations

from collections.abc import Callable

import pytest
from gdsfactory.difftest import difftest
from gdsfactory.read.from_yaml import from_yaml, sample_all_angle, sample_mmis
from pytest_regressions.data_regression import DataRegressionFixture

sample_connections = """
name: sample_connections

instances:
    wgw:
      component: straight
      settings:
        length: 1
    wgn:
      component: straight
      settings:
        length: 0.5

connections:
    wgw,o1: wgn,o2

"""


sample_mirror_simple = """
name: sample_mirror_simple

instances:
    s:
        component: straight

    b:
        component: bend_circular

placements:
    b:
        mirror: True
        port: o1

connections:
    b,o1: s,o2

"""


sample_docstring = """
name: sample_docstring

instances:
    mmi_bot:
      component: mmi1x2
      settings:
        width_mmi: 5
        length_mmi: 11
    mmi_top:
      component: mmi1x2
      settings:
        width_mmi: 6
        length_mmi: 22

placements:
    mmi_top:
        port: o1
        x: 0
        y: 0
    mmi_bot:
        port: o1
        x: mmi_top,o2
        y: mmi_top,o2
        dx: 40
        dy: -40
routes:
    optical:
        settings:
            cross_section: strip
        links:
            mmi_top,o3: mmi_bot,o1
"""


yaml_anchor = """
name: yaml_anchor
instances:
    mmi_long:
      component: mmi1x2
      settings:
        width_mmi: 4.5
        length_mmi: 10
    mmi_short:
      component: mmi1x2
      settings:
        width_mmi: 4.5
        length_mmi: 5

placements:
    mmi_short:
        port: o3
        x: 0
        y: 0
    mmi_long:
        port: o1
        x: mmi_short,east
        y: mmi_short,north
        dx : 10
        dy: 10
"""


sample_rotation = """
name: sample_rotation

instances:
  r1:
    component: rectangle
    settings:
        size: [4, 2]
  r2:
    component: rectangle
    settings:
        size: [2, 4]

placements:
    r1:
        xmin: 0
        ymin: 0
    r2:
        rotation: -90
        xmin: r1,east
        ymin: 0

"""


sample_array = """
name: sample_array

instances:
  sa1:
    component: straight
    array:
      columns: 5
      column_pitch: 50
      rows: 4
      row_pitch: 10
  s2:
    component: straight

connections:
    s2,o2: sa1<2.3>,o1

routes:
    b1:
        settings:
            cross_section: strip
        links:
            sa1<3.0>,o2: sa1<4.0>,o1
            sa1<3.1>,o2: sa1<4.1>,o1

ports:
    o1: s2,o1
    o2: sa1<0.0>,o1
"""


sample_array_connect = """
name: sample_array_connect

instances:
  sa:
    component: straight
    array:
      columns: 1
      column_pitch: 20
      rows: 3
      row_pitch: 20

  b1:
    component: bend_euler
  b2:
    component: bend_euler
  b3:
    component: bend_euler

connections:
    b1,o1: sa<0.0>,o2
    b2,o1: sa<0.1>,o2
    b3,o1: sa<0.2>,o2

"""


sample_array_connect_reverse = """
name: sample_array_connect_reverse

instances:
  b1:
    component: bend_euler
    settings:
      radius: 20
  s1:
    component: straight
    settings:
      length: 10
    array:
      columns: 3
      rows: 1
      column_pitch: 100.0
      row_pitch: 0.0
connections:
  s1<2.0>,o2: b1,o1
"""


def test_sample() -> None:
    c = from_yaml(sample_mmis)
    assert len(c.insts) == 6, len(c.insts)
    assert len(c.ports) == 3, len(c.ports)
    c.delete()


def test_connections() -> None:
    c = from_yaml(sample_connections)
    assert len(c.insts) == 2
    assert len(c.ports) == 0
    c.delete()


def test_all_angle_instance_is_virtual_and_connected() -> None:
    c = from_yaml(sample_all_angle)

    assert len(c.insts) == 2
    assert len(c.vinsts) == 1
    assert c.vinsts[0].name == "b1"

    netlist = c.get_netlist()
    assert netlist["instances"]["b1"]["virtual"] is True
    assert netlist["nets"] == (
        {"p1": "b1,o1", "p2": "s0,o2"},
        {"p1": "b1,o2", "p2": "s1,o1"},
    )


yaml_strings = dict(
    yaml_anchor=yaml_anchor,
    sample_docstring=sample_docstring,
    sample_mirror_simple=sample_mirror_simple,
    sample_connections=sample_connections,
    sample_mmis=sample_mmis,
    sample_rotation=sample_rotation,
    sample_array=sample_array,
    sample_array_connect=sample_array_connect,
    sample_array_connect_reverse=sample_array_connect_reverse,
)


@pytest.mark.parametrize("yaml_key", yaml_strings.keys())
def test_gds_and_settings(
    yaml_key: str,
    data_regression: DataRegressionFixture,
    gds_ref: Callable[..., None],
    check: bool = True,
) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    yaml_string = yaml_strings[yaml_key]
    c = from_yaml(yaml_string)
    difftest(c, dirpath=gds_ref)

    if check:
        data_regression.check(c.to_dict())
