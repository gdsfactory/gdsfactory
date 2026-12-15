# Legacy parser fixtures

Copied without modification from the earlier v2 application's source, revision
`6ee90ee0e05274e662eb99b2b85fcf333863483c` (the local v2 source snapshot):

| Fixture | Original path | Coverage |
| --- | --- | --- |
| `livewire_two_straights.gsch` | `sdk/tests/fixtures/livewire_two_straights.gsch` | Livewire IDs, component ports, physical centres and polyline endpoints |
| `livewire_port_markers.gsch` | `sdk/tests/fixtures/livewire_port_markers.gsch` | Livewire interface markers with attached instance ports |

Authored in this repository:

| Fixture | Coverage |
| --- | --- |
| `mosaic_lowpass.gsch` | One Mosaic schema (`lpf:`) with three components (inductor, capacitor, resistor), identity, rotated and mirrored affine transforms, properties and two geometric wires |

`src/lib.rs` is copied from an earlier reader implementation at a pinned
revision; only its fixture include paths change. These formats have no file
version marker. This pins source provenance, not acceptance on a released
build or a host/PDK matrix.

The adapter tests exercise conversion and CircuitFile JSON save/reopen in Rust.
They do not exercise a host application, Python integration, PDK realization or a layout
comparison. Mosaic geometric wires and Livewire route geometry are reported as
unsupported; the adapter imports connectivity that is explicitly recorded in
nets, attached ports and polyline endpoints.
