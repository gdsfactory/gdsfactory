# Every explicitly named reference carries an instance label

!!! abstract "In one line"
    A cell labels each reference given a name with that name, on
    `LABEL_INSTANCE`, at the reference's centre. gdsfactory9 labels only the
    instances `from_yaml` places.

## gdsfactory9

`from_yaml` calls `label_instance_function` (by default `add_instance_label`)
on each instance it places: a text element with the instance name at the
reference's centre on `LABEL_INSTANCE`. Nothing else labels references, so a
cell that names its references in Python (`add_ref(..., name=...)`) writes no
labels.

## gdsfactory10

`@gf.cell` labels every **explicitly named** reference of the component the
body returns, after the off-grid flatten and before `post_process`, with
`add_instance_label`: the name, at the reference's centre, on
`LABEL_INSTANCE`. A reference whose name is derived (`<leaf>_<x>_<y>`) has no
explicit name (`ref.explicit_name is None`) and gets no label. `from_yaml`
keeps gdsfactory9's behaviour: it names its instances, runs
`label_instance_function` (`None` is `add_instance_label`, a callable that
draws nothing disables the labels), and the cell does not label them again.

The labels are ordinary text elements, so they live in the stored cell and in
its content key; nothing is generated at GDS write.

## Why

A name given in Python is as much a design intent as a name in a `.pic.yml`,
and the label is what carries it into a GDS that a reader without the netlist
sees. Labelling only explicit names keeps cells that never name their
references byte-identical to gdsfactory9.

## Porting impact

Cells that name references, such as `splitter_tree` and
`component_sequence`, write `LABEL_INSTANCE` text that gdsfactory9's do not; the
affected cells are in the [per-cell divergences](cells.md). A port that must
match gdsfactory9 byte for byte leaves `name=` unset.
