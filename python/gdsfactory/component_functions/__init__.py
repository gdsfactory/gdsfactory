"""gdsfactory10's component functions: the undecorated implementations.

Each function returns a new `Component` and is not cached. The
cells in `gdsfactory.components` wrap them with `@gdsfactory.cell`, as does a project
(the demo). Mirrors `gdsfactory.component_functions`: each category
re-exports its functions and the package re-exports every category.
The re-exports are **lazy** (PEP 562): importing this package or a
category binds no leaf module, and accessing a name imports only the leaf
module that defines it. `__all__` and `dir()` still name every export."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr

if TYPE_CHECKING:
    from . import analog as analog
    from . import bends as bends
    from . import containers as containers
    from . import couplers as couplers
    from . import detectors as detectors
    from . import dies as dies
    from . import edge_couplers as edge_couplers
    from . import filters as filters
    from . import grating_couplers as grating_couplers
    from . import layers as layers
    from . import mems as mems
    from . import microfluidics as microfluidics
    from . import mmis as mmis
    from . import mzis as mzis
    from . import pads as pads
    from . import pcms as pcms
    from . import quantum as quantum
    from . import rings as rings
    from . import shapes as shapes
    from . import spirals as spirals
    from . import superconductors as superconductors
    from . import tapers as tapers
    from . import texts as texts
    from . import vias as vias
    from . import waveguides as waveguides
    from . import xsections as xsections
    from .analog import inductor as inductor
    from .analog import interdigital_capacitor as interdigital_capacitor
    from .analog import interdigitated_electrodes as interdigitated_electrodes
    from .analog import stacked_transformer as stacked_transformer
    from .analog import symmetric_transformer as symmetric_transformer
    from .analog import (
        transformer_concentric_secondary as transformer_concentric_secondary,
    )
    from .analog import via3 as via3
    from .bends import bend_circular as bend_circular
    from .bends import bend_circular180 as bend_circular180
    from .bends import bend_circular_all_angle as bend_circular_all_angle
    from .bends import bend_circular_heater as bend_circular_heater
    from .bends import bend_euler as bend_euler
    from .bends import bend_euler180 as bend_euler180
    from .bends import bend_euler_all_angle as bend_euler_all_angle
    from .bends import bend_euler_s as bend_euler_s
    from .bends import bend_modified_hermite as bend_modified_hermite
    from .bends import bend_modified_hermite180 as bend_modified_hermite180
    from .bends import (
        bend_modified_hermite_all_angle as bend_modified_hermite_all_angle,
    )
    from .bends import bend_modified_hermite_s as bend_modified_hermite_s
    from .bends import bend_s as bend_s
    from .bends import bend_s_mode_converter as bend_s_mode_converter
    from .bends import bend_s_offset as bend_s_offset
    from .bends import bend_topic as bend_topic
    from .bends import bend_topic180 as bend_topic180
    from .bends import bend_topic_all_angle as bend_topic_all_angle
    from .bends import bend_topic_s as bend_topic_s
    from .bends import bezier as bezier
    from .containers import (
        add_fiber_array_optical_south_electrical_north as add_fiber_array_optical_south_electrical_north,
    )
    from .containers import add_termination as add_termination
    from .containers import add_trenches as add_trenches
    from .containers import add_trenches90 as add_trenches90
    from .containers import array as array
    from .containers import array_hexagonal as array_hexagonal
    from .containers import array_polar as array_polar
    from .containers import copy_layers as copy_layers
    from .containers import extend_ports as extend_ports
    from .containers import extend_ports_list as extend_ports_list
    from .containers import line as line
    from .containers import move_polar_rad_copy as move_polar_rad_copy
    from .containers import pack_doe_grid as pack_doe_grid
    from .containers import splitter_chain as splitter_chain
    from .containers import splitter_tree as splitter_tree
    from .containers import switch_tree as switch_tree
    from .couplers import coupler as coupler
    from .couplers import coupler90 as coupler90
    from .couplers import coupler90bend as coupler90bend
    from .couplers import coupler90circular as coupler90circular
    from .couplers import coupler_adiabatic as coupler_adiabatic
    from .couplers import coupler_asymmetric as coupler_asymmetric
    from .couplers import coupler_bent as coupler_bent
    from .couplers import coupler_bent_half as coupler_bent_half
    from .couplers import coupler_broadband as coupler_broadband
    from .couplers import coupler_full as coupler_full
    from .couplers import coupler_pulley as coupler_pulley
    from .couplers import coupler_ring as coupler_ring
    from .couplers import coupler_straight as coupler_straight
    from .couplers import coupler_straight_asymmetric as coupler_straight_asymmetric
    from .couplers import coupler_symmetric as coupler_symmetric
    from .detectors import (
        ge_detector_straight_si_contacts as ge_detector_straight_si_contacts,
    )
    from .dies import add_frame as add_frame
    from .dies import align_wafer as align_wafer
    from .dies import die as die
    from .dies import die_frame as die_frame
    from .dies import die_frame_phix as die_frame_phix
    from .dies import die_frame_phix_dc as die_frame_phix_dc
    from .dies import die_frame_phix_rf as die_frame_phix_rf
    from .dies import die_frame_rf as die_frame_rf
    from .dies import die_frame_with_pads as die_frame_with_pads
    from .dies import die_with_pads as die_with_pads
    from .dies import seal_ring as seal_ring
    from .dies import seal_ring_segmented as seal_ring_segmented
    from .dies import wafer as wafer
    from .edge_couplers import edge_coupler_array as edge_coupler_array
    from .edge_couplers import (
        edge_coupler_array_with_loopback as edge_coupler_array_with_loopback,
    )
    from .edge_couplers import edge_coupler_silicon as edge_coupler_silicon
    from .filters import awg as awg
    from .filters import dbr as dbr
    from .filters import dbr_cell as dbr_cell
    from .filters import dbr_tapered as dbr_tapered
    from .filters import fiber as fiber
    from .filters import fiber_array as fiber_array
    from .filters import free_propagation_region as free_propagation_region
    from .filters import free_propagation_region_input as free_propagation_region_input
    from .filters import (
        free_propagation_region_output as free_propagation_region_output,
    )
    from .filters import loop_mirror as loop_mirror
    from .filters import mode_converter as mode_converter
    from .filters import polarization_splitter_rotator as polarization_splitter_rotator
    from .filters import (
        polarization_splitter_rotator_bend as polarization_splitter_rotator_bend,
    )
    from .filters import terminator as terminator
    from .filters import terminator_spiral as terminator_spiral
    from .grating_couplers import grating_coupler_array as grating_coupler_array
    from .grating_couplers import grating_coupler_dual_pol as grating_coupler_dual_pol
    from .grating_couplers import (
        grating_coupler_elliptical as grating_coupler_elliptical,
    )
    from .grating_couplers import (
        grating_coupler_elliptical_arbitrary as grating_coupler_elliptical_arbitrary,
    )
    from .grating_couplers import (
        grating_coupler_elliptical_lumerical as grating_coupler_elliptical_lumerical,
    )
    from .grating_couplers import (
        grating_coupler_elliptical_lumerical_etch70 as grating_coupler_elliptical_lumerical_etch70,
    )
    from .grating_couplers import (
        grating_coupler_elliptical_te as grating_coupler_elliptical_te,
    )
    from .grating_couplers import (
        grating_coupler_elliptical_tm as grating_coupler_elliptical_tm,
    )
    from .grating_couplers import (
        grating_coupler_elliptical_trenches as grating_coupler_elliptical_trenches,
    )
    from .grating_couplers import (
        grating_coupler_elliptical_uniform as grating_coupler_elliptical_uniform,
    )
    from .grating_couplers import grating_coupler_loss as grating_coupler_loss
    from .grating_couplers import (
        grating_coupler_rectangular as grating_coupler_rectangular,
    )
    from .grating_couplers import (
        grating_coupler_rectangular_arbitrary as grating_coupler_rectangular_arbitrary,
    )
    from .grating_couplers import grating_coupler_te as grating_coupler_te
    from .grating_couplers import grating_coupler_tm as grating_coupler_tm
    from .grating_couplers import grating_coupler_tree as grating_coupler_tree
    from .mems import anchored_flexure as anchored_flexure
    from .mems import bent_beam as bent_beam
    from .mems import bolometer as bolometer
    from .mems import cantilever as cantilever
    from .mems import comb_drive as comb_drive
    from .mems import doubly_clamped_beam as doubly_clamped_beam
    from .mems import folded_spring as folded_spring
    from .mems import gear as gear
    from .microfluidics import arrow_junction as arrow_junction
    from .microfluidics import h_junction as h_junction
    from .microfluidics import meander_channel as meander_channel
    from .microfluidics import t_junction as t_junction
    from .mmis import mmi as mmi
    from .mmis import mmi1x2 as mmi1x2
    from .mmis import mmi1x2_with_sbend as mmi1x2_with_sbend
    from .mmis import mmi2x2 as mmi2x2
    from .mmis import mmi2x2_with_sbend as mmi2x2_with_sbend
    from .mmis import mmi_90degree_hybrid as mmi_90degree_hybrid
    from .mmis import mmi_tapered as mmi_tapered
    from .mzis import mzi as mzi
    from .mzis import mzi1x2 as mzi1x2
    from .mzis import mzi1x2_2x2 as mzi1x2_2x2
    from .mzis import mzi1x2_2x2_heater as mzi1x2_2x2_heater
    from .mzis import mzi2x2_2x2 as mzi2x2_2x2
    from .mzis import mzi2x2_2x2_phase_shifter as mzi2x2_2x2_phase_shifter
    from .mzis import mzi_coupler as mzi_coupler
    from .mzis import mzi_lattice as mzi_lattice
    from .mzis import mzi_lattice_mmi as mzi_lattice_mmi
    from .mzis import mzi_pads_center as mzi_pads_center
    from .mzis import mzi_phase_shifter as mzi_phase_shifter
    from .mzis import (
        mzi_phase_shifter_top_heater_metal as mzi_phase_shifter_top_heater_metal,
    )
    from .mzis import mzi_pin as mzi_pin
    from .mzis import mzit as mzit
    from .mzis import mzit_lattice as mzit_lattice
    from .mzis import mzm as mzm
    from .pads import bump_pad as bump_pad
    from .pads import bump_pad_grid as bump_pad_grid
    from .pads import pad as pad
    from .pads import pad_array as pad_array
    from .pads import pad_array0 as pad_array0
    from .pads import pad_array90 as pad_array90
    from .pads import pad_array180 as pad_array180
    from .pads import pad_array270 as pad_array270
    from .pads import pad_gs as pad_gs
    from .pads import pad_gsg as pad_gsg
    from .pads import pad_gsg_open as pad_gsg_open
    from .pads import pad_gsg_short as pad_gsg_short
    from .pads import pad_rectangular as pad_rectangular
    from .pads import pad_small as pad_small
    from .pads import pads_shorted as pads_shorted
    from .pads import rectangle_with_slits as rectangle_with_slits
    from .pcms import _electrical_cross as _electrical_cross
    from .pcms import alignment_mark_cross as alignment_mark_cross
    from .pcms import bendu_double as bendu_double
    from .pcms import cavity as cavity
    from .pcms import cdsem_all as cdsem_all
    from .pcms import cdsem_bend180 as cdsem_bend180
    from .pcms import cdsem_coupler as cdsem_coupler
    from .pcms import cdsem_straight as cdsem_straight
    from .pcms import cdsem_straight_density as cdsem_straight_density
    from .pcms import cutback_2x2 as cutback_2x2
    from .pcms import cutback_bend as cutback_bend
    from .pcms import cutback_bend90 as cutback_bend90
    from .pcms import cutback_bend90circular as cutback_bend90circular
    from .pcms import cutback_bend180 as cutback_bend180
    from .pcms import cutback_bend180circular as cutback_bend180circular
    from .pcms import cutback_component as cutback_component
    from .pcms import cutback_component_mirror as cutback_component_mirror
    from .pcms import cutback_loss_spirals as cutback_loss_spirals
    from .pcms import cutback_splitter as cutback_splitter
    from .pcms import greek_cross as greek_cross
    from .pcms import greek_cross_with_pads as greek_cross_with_pads
    from .pcms import litho_calipers as litho_calipers
    from .pcms import litho_ruler as litho_ruler
    from .pcms import litho_steps as litho_steps
    from .pcms import pixel as pixel
    from .pcms import qrcode as qrcode
    from .pcms import resistance_meander as resistance_meander
    from .pcms import resistance_meander_net as resistance_meander_net
    from .pcms import resistance_meander_row as resistance_meander_row
    from .pcms import resistance_sheet as resistance_sheet
    from .pcms import resolution_test_pattern as resolution_test_pattern
    from .pcms import ruler as ruler
    from .pcms import staircase as staircase
    from .pcms import straight_double as straight_double
    from .pcms import vernier_scale as vernier_scale
    from .pcms import verniers as verniers
    from .pcms import version_stamp as version_stamp
    from .quantum import coupler_capacitive as coupler_capacitive
    from .quantum import coupler_interdigital as coupler_interdigital
    from .quantum import coupler_tunable as coupler_tunable
    from .quantum import flux_qubit as flux_qubit
    from .quantum import flux_qubit_asymmetric as flux_qubit_asymmetric
    from .quantum import resonator_cpw as resonator_cpw
    from .quantum import resonator_lumped as resonator_lumped
    from .quantum import resonator_quarter_wave as resonator_quarter_wave
    from .quantum import transmon as transmon
    from .quantum import transmon_circular as transmon_circular
    from .rings import _pn_ring as _pn_ring
    from .rings import _pn_ring_double as _pn_ring_double
    from .rings import _ring_arc as _ring_arc
    from .rings import coupler_bend as coupler_bend
    from .rings import coupler_ring_bend as coupler_ring_bend
    from .rings import disk as disk
    from .rings import disk_heater as disk_heater
    from .rings import ring as ring
    from .rings import ring_asymmetric as ring_asymmetric
    from .rings import ring_crow as ring_crow
    from .rings import ring_crow_couplers as ring_crow_couplers
    from .rings import ring_double as ring_double
    from .rings import ring_double_bend_coupler as ring_double_bend_coupler
    from .rings import ring_double_heater as ring_double_heater
    from .rings import ring_double_pn as ring_double_pn
    from .rings import ring_single as ring_single
    from .rings import ring_single_array as ring_single_array
    from .rings import ring_single_bend_coupler as ring_single_bend_coupler
    from .rings import ring_single_dut as ring_single_dut
    from .rings import ring_single_heater as ring_single_heater
    from .rings import ring_single_pn as ring_single_pn
    from .shapes import C as C
    from .shapes import L as L
    from .shapes import bbox as bbox
    from .shapes import bbox_to_points as bbox_to_points
    from .shapes import circle as circle
    from .shapes import circle_wave as circle_wave
    from .shapes import compass as compass
    from .shapes import cross as cross
    from .shapes import dash as dash
    from .shapes import ellipse as ellipse
    from .shapes import fiducial_squares as fiducial_squares
    from .shapes import fractal as fractal
    from .shapes import (
        grating_coupler_dual_pol_unit_cell as grating_coupler_dual_pol_unit_cell,
    )
    from .shapes import hexagon as hexagon
    from .shapes import marker_te as marker_te
    from .shapes import marker_tm as marker_tm
    from .shapes import nxn as nxn
    from .shapes import octagon as octagon
    from .shapes import pie_arc as pie_arc
    from .shapes import rect_su_shape as rect_su_shape
    from .shapes import rect_taper as rect_taper
    from .shapes import rectangle as rectangle
    from .shapes import rectangles as rectangles
    from .shapes import regular_polygon as regular_polygon
    from .shapes import rounded_rectangle as rounded_rectangle
    from .shapes import star as star
    from .shapes import torus as torus
    from .shapes import torus_wave as torus_wave
    from .shapes import triangle as triangle
    from .shapes import triangle2 as triangle2
    from .shapes import triangle2_thin as triangle2_thin
    from .shapes import triangle4 as triangle4
    from .shapes import triangle4_thin as triangle4_thin
    from .shapes import triangle_thin as triangle_thin
    from .spirals import _electrical_straight as _electrical_straight
    from .spirals import _spiral_archimedean as _spiral_archimedean
    from .spirals import delay_snake as delay_snake
    from .spirals import delay_snake2 as delay_snake2
    from .spirals import delay_snake_sbend as delay_snake_sbend
    from .spirals import spiral as spiral
    from .spirals import spiral_archimedes as spiral_archimedes
    from .spirals import spiral_double as spiral_double
    from .spirals import spiral_fermat as spiral_fermat
    from .spirals import spiral_inductor as spiral_inductor
    from .spirals import spiral_logarithmic as spiral_logarithmic
    from .spirals import spiral_racetrack as spiral_racetrack
    from .spirals import spiral_racetrack_fixed_length as spiral_racetrack_fixed_length
    from .spirals import spiral_racetrack_heater_doped as spiral_racetrack_heater_doped
    from .spirals import spiral_racetrack_heater_metal as spiral_racetrack_heater_metal
    from .spirals import spiral_rectangular as spiral_rectangular
    from .superconductors import hline as hline
    from .superconductors import optimal_90deg as optimal_90deg
    from .superconductors import optimal_hairpin as optimal_hairpin
    from .superconductors import optimal_step as optimal_step
    from .superconductors import snspd as snspd
    from .superconductors import ytron_round as ytron_round
    from .tapers import ramp as ramp
    from .tapers import taper as taper
    from .tapers import taper_0p5_to_3_l36 as taper_0p5_to_3_l36
    from .tapers import taper_adiabatic as taper_adiabatic
    from .tapers import taper_cross_section as taper_cross_section
    from .tapers import taper_cross_section_linear as taper_cross_section_linear
    from .tapers import taper_cross_section_parabolic as taper_cross_section_parabolic
    from .tapers import taper_cross_section_sine as taper_cross_section_sine
    from .tapers import taper_electrical as taper_electrical
    from .tapers import taper_from_csv as taper_from_csv
    from .tapers import taper_hecken as taper_hecken
    from .tapers import taper_meander as taper_meander
    from .tapers import taper_meander_arc as taper_meander_arc
    from .tapers import taper_meander_section as taper_meander_section
    from .tapers import taper_nc_sc as taper_nc_sc
    from .tapers import taper_parabolic as taper_parabolic
    from .tapers import taper_sc_nc as taper_sc_nc
    from .tapers import taper_strip_to_ridge as taper_strip_to_ridge
    from .tapers import taper_strip_to_ridge_trenches as taper_strip_to_ridge_trenches
    from .tapers import taper_strip_to_slab150 as taper_strip_to_slab150
    from .tapers import taper_terminator as taper_terminator
    from .tapers import taper_w10_l100 as taper_w10_l100
    from .tapers import taper_w10_l150 as taper_w10_l150
    from .tapers import taper_w10_l200 as taper_w10_l200
    from .tapers import taper_w11_l200 as taper_w11_l200
    from .tapers import taper_w12_l200 as taper_w12_l200
    from .texts import pixel_array as pixel_array
    from .texts import text as text
    from .texts import text_freetype as text_freetype
    from .texts import text_lines as text_lines
    from .texts import text_rectangular as text_rectangular
    from .texts import text_rectangular_multi_layer as text_rectangular_multi_layer
    from .vias import via as via
    from .vias import via1 as via1
    from .vias import via2 as via2
    from .vias import via_chain as via_chain
    from .vias import via_circular as via_circular
    from .vias import via_corner as via_corner
    from .vias import via_stack as via_stack
    from .vias import via_stack_corner45 as via_stack_corner45
    from .vias import via_stack_corner45_extended as via_stack_corner45_extended
    from .vias import via_stack_heater_m2 as via_stack_heater_m2
    from .vias import via_stack_heater_m3 as via_stack_heater_m3
    from .vias import via_stack_heater_meander_doped as via_stack_heater_meander_doped
    from .vias import via_stack_heater_mtop as via_stack_heater_mtop
    from .vias import via_stack_heater_mtop_mini as via_stack_heater_mtop_mini
    from .vias import via_stack_heater_ring_pn as via_stack_heater_ring_pn
    from .vias import via_stack_m1_m3 as via_stack_m1_m3
    from .vias import via_stack_m1_mtop as via_stack_m1_mtop
    from .vias import via_stack_m2_m3 as via_stack_m2_m3
    from .vias import via_stack_npp_m1 as via_stack_npp_m1
    from .vias import via_stack_slab_m1 as via_stack_slab_m1
    from .vias import via_stack_slab_m1_horizontal as via_stack_slab_m1_horizontal
    from .vias import via_stack_slab_m2 as via_stack_slab_m2
    from .vias import via_stack_slab_m3 as via_stack_slab_m3
    from .vias import via_stack_slab_npp_m3 as via_stack_slab_npp_m3
    from .vias import via_stack_with_offset as via_stack_with_offset
    from .vias import via_stack_with_offset_m1_m3 as via_stack_with_offset_m1_m3
    from .vias import via_stack_with_offset_ppp_m1 as via_stack_with_offset_ppp_m1
    from .vias import viac as viac
    from .waveguides import crossing as crossing
    from .waveguides import crossing45 as crossing45
    from .waveguides import crossing_arm as crossing_arm
    from .waveguides import crossing_etched as crossing_etched
    from .waveguides import crossing_linear_taper as crossing_linear_taper
    from .waveguides import straight as straight
    from .waveguides import straight_all_angle as straight_all_angle
    from .waveguides import straight_array as straight_array
    from .waveguides import straight_heater_doped_rib as straight_heater_doped_rib
    from .waveguides import straight_heater_doped_strip as straight_heater_doped_strip
    from .waveguides import straight_heater_meander as straight_heater_meander
    from .waveguides import (
        straight_heater_meander_doped as straight_heater_meander_doped,
    )
    from .waveguides import straight_heater_metal as straight_heater_metal
    from .waveguides import straight_heater_metal_90_90 as straight_heater_metal_90_90
    from .waveguides import straight_heater_metal_simple as straight_heater_metal_simple
    from .waveguides import (
        straight_heater_metal_undercut as straight_heater_metal_undercut,
    )
    from .waveguides import (
        straight_heater_metal_undercut_90_90 as straight_heater_metal_undercut_90_90,
    )
    from .waveguides import straight_piecewise as straight_piecewise
    from .waveguides import straight_pin as straight_pin
    from .waveguides import straight_pin_slot as straight_pin_slot
    from .waveguides import straight_pn as straight_pn
    from .waveguides import straight_pn_slot as straight_pn_slot
    from .waveguides import wire_corner as wire_corner
    from .waveguides import wire_corner45 as wire_corner45
    from .waveguides import wire_corner45_straight as wire_corner45_straight
    from .waveguides import wire_corner_sections as wire_corner_sections
    from .waveguides import wire_straight as wire_straight

    def __getattr__(name: str) -> object: ...


_CATEGORIES = (
    "analog",
    "bends",
    "containers",
    "couplers",
    "detectors",
    "dies",
    "edge_couplers",
    "filters",
    "grating_couplers",
    "mems",
    "microfluidics",
    "mmis",
    "mzis",
    "pads",
    "pcms",
    "quantum",
    "rings",
    "shapes",
    "spirals",
    "superconductors",
    "tapers",
    "texts",
    "vias",
    "waveguides",
)

_MODULES = ("layers", "xsections")

#: Every public name, and the category that re-exports it; a category
#: name maps to its own module.
# fmt: off
_EXPORTS = {
    "_electrical_cross": "pcms",
    "_electrical_straight": "spirals",
    "_pn_ring": "rings",
    "_pn_ring_double": "rings",
    "_ring_arc": "rings",
    "_spiral_archimedean": "spirals",
    "C": "shapes",
    "L": "shapes",
    "add_fiber_array_optical_south_electrical_north": "containers",
    "add_frame": "dies",
    "add_termination": "containers",
    "add_trenches": "containers",
    "add_trenches90": "containers",
    "align_wafer": "dies",
    "alignment_mark_cross": "pcms",
    "analog": "analog",
    "anchored_flexure": "mems",
    "array": "containers",
    "array_hexagonal": "containers",
    "array_polar": "containers",
    "arrow_junction": "microfluidics",
    "awg": "filters",
    "bbox": "shapes",
    "bbox_to_points": "shapes",
    "bend_circular": "bends",
    "bend_circular180": "bends",
    "bend_circular_all_angle": "bends",
    "bend_circular_heater": "bends",
    "bend_euler": "bends",
    "bend_euler180": "bends",
    "bend_euler_all_angle": "bends",
    "bend_euler_s": "bends",
    "bend_modified_hermite": "bends",
    "bend_modified_hermite180": "bends",
    "bend_modified_hermite_all_angle": "bends",
    "bend_modified_hermite_s": "bends",
    "bend_s": "bends",
    "bend_s_mode_converter": "bends",
    "bend_s_offset": "bends",
    "bend_topic": "bends",
    "bend_topic180": "bends",
    "bend_topic_all_angle": "bends",
    "bend_topic_s": "bends",
    "bends": "bends",
    "bendu_double": "pcms",
    "bent_beam": "mems",
    "bezier": "bends",
    "bolometer": "mems",
    "bump_pad": "pads",
    "bump_pad_grid": "pads",
    "cantilever": "mems",
    "cavity": "pcms",
    "cdsem_all": "pcms",
    "cdsem_bend180": "pcms",
    "cdsem_coupler": "pcms",
    "cdsem_straight": "pcms",
    "cdsem_straight_density": "pcms",
    "circle": "shapes",
    "circle_wave": "shapes",
    "comb_drive": "mems",
    "compass": "shapes",
    "containers": "containers",
    "copy_layers": "containers",
    "coupler": "couplers",
    "coupler90": "couplers",
    "coupler90bend": "couplers",
    "coupler90circular": "couplers",
    "coupler_adiabatic": "couplers",
    "coupler_asymmetric": "couplers",
    "coupler_bend": "rings",
    "coupler_bent": "couplers",
    "coupler_bent_half": "couplers",
    "coupler_broadband": "couplers",
    "coupler_capacitive": "quantum",
    "coupler_full": "couplers",
    "coupler_interdigital": "quantum",
    "coupler_pulley": "couplers",
    "coupler_ring": "couplers",
    "coupler_ring_bend": "rings",
    "coupler_straight": "couplers",
    "coupler_straight_asymmetric": "couplers",
    "coupler_symmetric": "couplers",
    "coupler_tunable": "quantum",
    "couplers": "couplers",
    "cross": "shapes",
    "crossing": "waveguides",
    "crossing45": "waveguides",
    "crossing_arm": "waveguides",
    "crossing_etched": "waveguides",
    "crossing_linear_taper": "waveguides",
    "cutback_2x2": "pcms",
    "cutback_bend": "pcms",
    "cutback_bend180": "pcms",
    "cutback_bend180circular": "pcms",
    "cutback_bend90": "pcms",
    "cutback_bend90circular": "pcms",
    "cutback_component": "pcms",
    "cutback_component_mirror": "pcms",
    "cutback_loss_spirals": "pcms",
    "cutback_splitter": "pcms",
    "dash": "shapes",
    "dbr": "filters",
    "dbr_cell": "filters",
    "dbr_tapered": "filters",
    "delay_snake": "spirals",
    "delay_snake2": "spirals",
    "delay_snake_sbend": "spirals",
    "detectors": "detectors",
    "die": "dies",
    "die_frame": "dies",
    "die_frame_phix": "dies",
    "die_frame_phix_dc": "dies",
    "die_frame_phix_rf": "dies",
    "die_frame_rf": "dies",
    "die_frame_with_pads": "dies",
    "die_with_pads": "dies",
    "dies": "dies",
    "disk": "rings",
    "disk_heater": "rings",
    "doubly_clamped_beam": "mems",
    "edge_coupler_array": "edge_couplers",
    "edge_coupler_array_with_loopback": "edge_couplers",
    "edge_coupler_silicon": "edge_couplers",
    "edge_couplers": "edge_couplers",
    "ellipse": "shapes",
    "extend_ports": "containers",
    "extend_ports_list": "containers",
    "fiber": "filters",
    "fiber_array": "filters",
    "fiducial_squares": "shapes",
    "filters": "filters",
    "flux_qubit": "quantum",
    "flux_qubit_asymmetric": "quantum",
    "folded_spring": "mems",
    "fractal": "shapes",
    "free_propagation_region": "filters",
    "free_propagation_region_input": "filters",
    "free_propagation_region_output": "filters",
    "ge_detector_straight_si_contacts": "detectors",
    "gear": "mems",
    "grating_coupler_array": "grating_couplers",
    "grating_coupler_dual_pol": "grating_couplers",
    "grating_coupler_dual_pol_unit_cell": "shapes",
    "grating_coupler_elliptical": "grating_couplers",
    "grating_coupler_elliptical_arbitrary": "grating_couplers",
    "grating_coupler_elliptical_lumerical": "grating_couplers",
    "grating_coupler_elliptical_lumerical_etch70": "grating_couplers",
    "grating_coupler_elliptical_te": "grating_couplers",
    "grating_coupler_elliptical_tm": "grating_couplers",
    "grating_coupler_elliptical_trenches": "grating_couplers",
    "grating_coupler_elliptical_uniform": "grating_couplers",
    "grating_coupler_loss": "grating_couplers",
    "grating_coupler_rectangular": "grating_couplers",
    "grating_coupler_rectangular_arbitrary": "grating_couplers",
    "grating_coupler_te": "grating_couplers",
    "grating_coupler_tm": "grating_couplers",
    "grating_coupler_tree": "grating_couplers",
    "grating_couplers": "grating_couplers",
    "greek_cross": "pcms",
    "greek_cross_with_pads": "pcms",
    "h_junction": "microfluidics",
    "hexagon": "shapes",
    "hline": "superconductors",
    "inductor": "analog",
    "interdigital_capacitor": "analog",
    "interdigitated_electrodes": "analog",
    "line": "containers",
    "litho_calipers": "pcms",
    "litho_ruler": "pcms",
    "litho_steps": "pcms",
    "loop_mirror": "filters",
    "marker_te": "shapes",
    "marker_tm": "shapes",
    "meander_channel": "microfluidics",
    "mems": "mems",
    "microfluidics": "microfluidics",
    "mmi": "mmis",
    "mmi1x2": "mmis",
    "mmi1x2_with_sbend": "mmis",
    "mmi2x2": "mmis",
    "mmi2x2_with_sbend": "mmis",
    "mmi_90degree_hybrid": "mmis",
    "mmi_tapered": "mmis",
    "mmis": "mmis",
    "mode_converter": "filters",
    "move_polar_rad_copy": "containers",
    "mzi": "mzis",
    "mzi1x2": "mzis",
    "mzi1x2_2x2": "mzis",
    "mzi1x2_2x2_heater": "mzis",
    "mzi2x2_2x2": "mzis",
    "mzi2x2_2x2_phase_shifter": "mzis",
    "mzi_coupler": "mzis",
    "mzi_lattice": "mzis",
    "mzi_lattice_mmi": "mzis",
    "mzi_pads_center": "mzis",
    "mzi_phase_shifter": "mzis",
    "mzi_phase_shifter_top_heater_metal": "mzis",
    "mzi_pin": "mzis",
    "mzis": "mzis",
    "mzit": "mzis",
    "mzit_lattice": "mzis",
    "mzm": "mzis",
    "nxn": "shapes",
    "octagon": "shapes",
    "optimal_90deg": "superconductors",
    "optimal_hairpin": "superconductors",
    "optimal_step": "superconductors",
    "pack_doe_grid": "containers",
    "pad": "pads",
    "pad_array": "pads",
    "pad_array0": "pads",
    "pad_array180": "pads",
    "pad_array270": "pads",
    "pad_array90": "pads",
    "pad_gs": "pads",
    "pad_gsg": "pads",
    "pad_gsg_open": "pads",
    "pad_gsg_short": "pads",
    "pad_rectangular": "pads",
    "pad_small": "pads",
    "pads": "pads",
    "pads_shorted": "pads",
    "pcms": "pcms",
    "pie_arc": "shapes",
    "pixel": "pcms",
    "pixel_array": "texts",
    "polarization_splitter_rotator": "filters",
    "polarization_splitter_rotator_bend": "filters",
    "qrcode": "pcms",
    "quantum": "quantum",
    "ramp": "tapers",
    "rect_su_shape": "shapes",
    "rect_taper": "shapes",
    "rectangle": "shapes",
    "rectangle_with_slits": "pads",
    "rectangles": "shapes",
    "regular_polygon": "shapes",
    "resistance_meander": "pcms",
    "resistance_meander_net": "pcms",
    "resistance_meander_row": "pcms",
    "resistance_sheet": "pcms",
    "resolution_test_pattern": "pcms",
    "resonator_cpw": "quantum",
    "resonator_lumped": "quantum",
    "resonator_quarter_wave": "quantum",
    "ring": "rings",
    "ring_asymmetric": "rings",
    "ring_crow": "rings",
    "ring_crow_couplers": "rings",
    "ring_double": "rings",
    "ring_double_bend_coupler": "rings",
    "ring_double_heater": "rings",
    "ring_double_pn": "rings",
    "ring_single": "rings",
    "ring_single_array": "rings",
    "ring_single_bend_coupler": "rings",
    "ring_single_dut": "rings",
    "ring_single_heater": "rings",
    "ring_single_pn": "rings",
    "rings": "rings",
    "rounded_rectangle": "shapes",
    "ruler": "pcms",
    "seal_ring": "dies",
    "seal_ring_segmented": "dies",
    "shapes": "shapes",
    "snspd": "superconductors",
    "spiral": "spirals",
    "spiral_archimedes": "spirals",
    "spiral_double": "spirals",
    "spiral_fermat": "spirals",
    "spiral_inductor": "spirals",
    "spiral_logarithmic": "spirals",
    "spiral_racetrack": "spirals",
    "spiral_racetrack_fixed_length": "spirals",
    "spiral_racetrack_heater_doped": "spirals",
    "spiral_racetrack_heater_metal": "spirals",
    "spiral_rectangular": "spirals",
    "spirals": "spirals",
    "splitter_chain": "containers",
    "splitter_tree": "containers",
    "stacked_transformer": "analog",
    "staircase": "pcms",
    "star": "shapes",
    "straight": "waveguides",
    "straight_all_angle": "waveguides",
    "straight_array": "waveguides",
    "straight_double": "pcms",
    "straight_heater_doped_rib": "waveguides",
    "straight_heater_doped_strip": "waveguides",
    "straight_heater_meander": "waveguides",
    "straight_heater_meander_doped": "waveguides",
    "straight_heater_metal": "waveguides",
    "straight_heater_metal_90_90": "waveguides",
    "straight_heater_metal_simple": "waveguides",
    "straight_heater_metal_undercut": "waveguides",
    "straight_heater_metal_undercut_90_90": "waveguides",
    "straight_piecewise": "waveguides",
    "straight_pin": "waveguides",
    "straight_pin_slot": "waveguides",
    "straight_pn": "waveguides",
    "straight_pn_slot": "waveguides",
    "superconductors": "superconductors",
    "switch_tree": "containers",
    "symmetric_transformer": "analog",
    "t_junction": "microfluidics",
    "taper": "tapers",
    "taper_0p5_to_3_l36": "tapers",
    "taper_adiabatic": "tapers",
    "taper_cross_section": "tapers",
    "taper_cross_section_linear": "tapers",
    "taper_cross_section_parabolic": "tapers",
    "taper_cross_section_sine": "tapers",
    "taper_electrical": "tapers",
    "taper_from_csv": "tapers",
    "taper_hecken": "tapers",
    "taper_meander": "tapers",
    "taper_meander_arc": "tapers",
    "taper_meander_section": "tapers",
    "taper_nc_sc": "tapers",
    "taper_parabolic": "tapers",
    "taper_sc_nc": "tapers",
    "taper_strip_to_ridge": "tapers",
    "taper_strip_to_ridge_trenches": "tapers",
    "taper_strip_to_slab150": "tapers",
    "taper_terminator": "tapers",
    "taper_w10_l100": "tapers",
    "taper_w10_l150": "tapers",
    "taper_w10_l200": "tapers",
    "taper_w11_l200": "tapers",
    "taper_w12_l200": "tapers",
    "tapers": "tapers",
    "terminator": "filters",
    "terminator_spiral": "filters",
    "text": "texts",
    "text_freetype": "texts",
    "text_lines": "texts",
    "text_rectangular": "texts",
    "text_rectangular_multi_layer": "texts",
    "texts": "texts",
    "torus": "shapes",
    "torus_wave": "shapes",
    "transformer_concentric_secondary": "analog",
    "transmon": "quantum",
    "transmon_circular": "quantum",
    "triangle": "shapes",
    "triangle2": "shapes",
    "triangle2_thin": "shapes",
    "triangle4": "shapes",
    "triangle4_thin": "shapes",
    "triangle_thin": "shapes",
    "vernier_scale": "pcms",
    "verniers": "pcms",
    "version_stamp": "pcms",
    "via": "vias",
    "via1": "vias",
    "via2": "vias",
    "via3": "analog",
    "via_chain": "vias",
    "via_circular": "vias",
    "via_corner": "vias",
    "via_stack": "vias",
    "via_stack_corner45": "vias",
    "via_stack_corner45_extended": "vias",
    "via_stack_heater_m2": "vias",
    "via_stack_heater_m3": "vias",
    "via_stack_heater_meander_doped": "vias",
    "via_stack_heater_mtop": "vias",
    "via_stack_heater_mtop_mini": "vias",
    "via_stack_heater_ring_pn": "vias",
    "via_stack_m1_m3": "vias",
    "via_stack_m1_mtop": "vias",
    "via_stack_m2_m3": "vias",
    "via_stack_npp_m1": "vias",
    "via_stack_slab_m1": "vias",
    "via_stack_slab_m1_horizontal": "vias",
    "via_stack_slab_m2": "vias",
    "via_stack_slab_m3": "vias",
    "via_stack_slab_npp_m3": "vias",
    "via_stack_with_offset": "vias",
    "via_stack_with_offset_m1_m3": "vias",
    "via_stack_with_offset_ppp_m1": "vias",
    "viac": "vias",
    "vias": "vias",
    "wafer": "dies",
    "waveguides": "waveguides",
    "wire_corner": "waveguides",
    "wire_corner45": "waveguides",
    "wire_corner45_straight": "waveguides",
    "wire_corner_sections": "waveguides",
    "wire_straight": "waveguides",
    "ytron_round": "superconductors",
}
# fmt: on

if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        return _lazy_getattr(
            __name__, globals(), _EXPORTS, (*_CATEGORIES, *_MODULES), name
        )


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_CATEGORIES) | set(_MODULES))


__all__ = [*_EXPORTS]
