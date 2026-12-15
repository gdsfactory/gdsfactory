# Legacy `.gsch` model

`gdsf-gsch` is the standalone v2 Mosaic/Livewire parser and serde model. Its
`Document` maps entry keys to `Entry` values; `from_str`, `from_slice`,
`to_string` and `to_string_pretty` operate in memory. It depends only on serde
and serde_json. No Python interpreter, PDK or store is needed.

The model carries components, properties, arrays, inline nets, schematic and
Livewire physical placement metadata, ports and attached ports, geometric
wires, explicit nets, route polylines/materializers, vias, tapers and text.
Unknown component type tags fall through to `ComponentType::Other`. Port
references accept Livewire objects, Mosaic device/instance objects and legacy
pairs. The parser retains v2 behavior, including optional/default fields and
permissive handling of unknown fields and malformed optional materializer or
s-bend annotations; it is not a lossless archive of arbitrary source JSON.

The parser, its unit tests and the two Livewire fixtures are copied from the v2
snapshot recorded in `crates/gdsf-gsch/tests/fixtures/README.md`; the Mosaic
fixture `mosaic_lowpass.gsch` is authored here. The adapter lives in
`gdsf-schematic-adapters`; parsing does not convert, realize or write a file.
