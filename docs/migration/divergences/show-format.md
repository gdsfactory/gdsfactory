# show streams GDS to KLayout, not OASIS

!!! abstract "In one line"
    `gf.show(..., target="klayout")` and `klayout_sync` write a GDS file by
    default; gdsfactory9 writes OASIS. `file_format="oas"` is still available.

## gdsfactory9

`show(component, file_format="oas")`: the component is saved as a temporary
OASIS file and KLayout is told to open it.

## gdsfactory10

`show(component, *, file_format="gds")` and `klayout_sync(component, *,
file_format="gds")` write a temporary `.gds` file. Passing
`file_format="oas"` writes OASIS, as gdsfactory9's default does.

## Why

gdsfactory10's GDS writer is its reference stream: it is the format every parity check
and the store's exports are compared in, so what KLayout shows is exactly what
`write_gds` writes.

## Porting impact

None for viewing. A workflow that reads the temporary file back and expects
`.oas` passes `file_format="oas"`.
