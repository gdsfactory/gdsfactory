# API

## Geometry Construction

Classes and functions for construction and manipulation of geometric objects.

### Component definition

::: gdsfactory.Component

::: gdsfactory.ComponentAllAngle

::: gdsfactory.ComponentReference

::: gdsfactory.read.import_gds

::: gdsfactory.read.from_yaml

::: gdsfactory.read.from_np

### Cell decorators

::: gdsfactory.cell

::: gdsfactory.vcell

### Paths

::: gdsfactory.path.Path

::: gdsfactory.path.straight

::: gdsfactory.path.euler

::: gdsfactory.path.arc

::: gdsfactory.path.spiral_archimedean

::: gdsfactory.path.smooth

### Cross-section functions

`CrossSection` is the union of the two kfactory types below. See the
[migration guide](cross_section_migration.md) for profile construction and
extrusion options.

`gf.cross_section.SymmetricCrossSection` aliases `kfactory.DCrossSection`:

::: kfactory.cross_section.DCrossSection

`gf.cross_section.AsymmetricCrossSection` aliases `kfactory.DAsymmetricCrossSection`:

::: kfactory.cross_section.DAsymmetricCrossSection

::: gdsfactory.cross_section.Transition


::: gdsfactory.cross_section.cross_section

::: gdsfactory.cross_section.strip


::: gdsfactory.cross_section.slot

::: gdsfactory.cross_section.rib

::: gdsfactory.cross_section.rib_bbox

::: gdsfactory.cross_section.rib2

::: gdsfactory.cross_section.rib_with_trenches

::: gdsfactory.cross_section.nitride

::: gdsfactory.cross_section.strip_rib_tip

::: gdsfactory.cross_section.strip_nitride_tip

::: gdsfactory.cross_section.l_with_trenches

::: gdsfactory.cross_section.metal1

::: gdsfactory.cross_section.metal2

::: gdsfactory.cross_section.metal3

::: gdsfactory.cross_section.metal_routing

::: gdsfactory.cross_section.gs

::: gdsfactory.cross_section.gsg

::: gdsfactory.cross_section.heater_metal

::: gdsfactory.cross_section.npp

::: gdsfactory.cross_section.pin

::: gdsfactory.cross_section.pn

::: gdsfactory.cross_section.pn_with_trenches

::: gdsfactory.cross_section.pn_with_trenches_asymmetric

::: gdsfactory.cross_section.l_wg_doped_with_trenches

::: gdsfactory.cross_section.strip_heater_metal_undercut

::: gdsfactory.cross_section.strip_heater_metal

::: gdsfactory.cross_section.strip_heater_doped

::: gdsfactory.cross_section.rib_heater_doped

::: gdsfactory.cross_section.rib_heater_doped_via_stack

::: gdsfactory.cross_section.pn_ge_detector_si_contacts

::: gdsfactory.cross_section.CrossSectionFactory

::: gdsfactory.cross_section.CrossSectionSpec

### Transitions

::: gdsfactory.path.transition

### Boolean

::: gdsfactory.boolean

### Decorators

::: gdsfactory.cell

### Typings

::: gdsfactory.typings.Anchor

::: gdsfactory.typings.ComponentSpec

::: gdsfactory.typings.Layer

::: gdsfactory.typings.LayerSpec

::: gdsfactory.typings.LayerSpecs

::: gdsfactory.typings.MaterialSpec

::: gdsfactory.typings.PathType

::: gdsfactory.typings.Step

::: gdsfactory.typings.MultiCrossSectionAngleSpec

### Technology

::: gdsfactory.technology.AbstractLayer

::: gdsfactory.technology.DerivedLayer

::: gdsfactory.technology.LayerLevel

::: gdsfactory.technology.LayerMap

::: gdsfactory.technology.LayerStack

::: gdsfactory.technology.LayerView

::: gdsfactory.technology.LayerViews

::: gdsfactory.technology.LogicalLayer

::: gdsfactory.technology.NormalVariation

::: gdsfactory.technology.UniformVariation

::: gdsfactory.technology.AsymmetricVariation

::: gdsfactory.technology.lyp_to_dataclass

## Pack

::: gdsfactory.pack

::: gdsfactory.grid

::: gdsfactory.grid_with_text

## Netlist

::: gdsfactory.get_netlist.get_netlist

## Checks

::: gdsfactory.non_manhattan.find_non_manhattan_instances

::: gdsfactory.non_manhattan.check_non_manhattan_instances

## Diffing

::: gdsfactory.difftest

## Material cards

The generic PDK supplies typed optical models and compatibility aliases. See [Generic PDK materials](materials.md).
