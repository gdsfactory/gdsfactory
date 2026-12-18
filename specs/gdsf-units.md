# gdsf-units

`gdsf-units` is a standalone Rust library for physical scalar units and
predicates. It has no knowledge of layout database grids, Python decorators
or annotation discovery. Its input is metadata already selected by a caller,
not arbitrary Python source.

## Units

`Unit` parses a case-sensitive symbol and displays its canonical spelling.
`source.convert(value, target)` takes and returns an `f64`. Conversion is
explicit: a number alone carries no source unit. Only units in the same row
are compatible.

| Quantity | Symbols | Additional spellings |
| --- | --- | --- |
| Length | `m`, `cm`, `mm`, `um`, `nm` | `µm`, `μm` |
| Angle | `deg`, `rad` | `°` |
| Time | `s`, `ms`, `us`, `ns`, `ps`, `fs` | `µs`, `μs` |
| Frequency | `Hz`, `kHz`, `MHz`, `GHz`, `THz` | |
| Voltage | `V`, `mV` | |
| Current | `A`, `mA` | |
| Power | `W`, `mW` | |
| Resistance | `ohm` | `Ohm`, `Ω` |

Decimal conversions scale by the exponent difference in one multiplication
or division, avoiding an extra rounding step through an intermediate unit.
Non-finite inputs or results and nonzero inputs converted to zero are errors.

## Arithmetic expressions

`Expression` parses a numeric formula such as `width + gap`. It shares
the arithmetic grammar below, but takes ASCII identifiers instead of the
dot, with no implicit operand, comparisons, attribute access or function
calls. `names()` lists distinct identifiers in first-use order. The caller
supplies their numerical values in that order to `evaluate()`; an incorrect
count or a non-finite operand or intermediate returns `None`. The same
256-byte bound applies. The Rust parser does not assign meaning to names
or perform unit conversion.

## Scalar metadata

Each string specifies either a unit or a predicate, never both.
`Annotation::from_metadata(["um", "1.0<.<3.0"])` combines them in either
order. A comparison marks a predicate; otherwise the entire string goes to
the unit parser. Repeated unit declarations must name the
same unit, not just the same quantity. An empty collection has no unit and no
predicates. An empty string is invalid.

```text
annotation = unit | predicate
predicate  = sum (comparison sum)+
comparison = "<" | "<=" | "==" | "!=" | ">=" | ">"
sum        = product (("+" | "-") product)*
product    = atom (("*" | "/" | "%") atom)*
atom       = number | "." | "-" atom | "+" atom | "(" sum ")"
```

Whitespace between expression tokens is optional. Numbers are finite decimal
literals with optional `e` or `E` exponent and exponent sign. A dot adjacent
to digits belongs to the number (`.25`, `1.`); a standalone dot denotes
the input. If a predicate contains no standalone dot, it is valid only if
inserting an input token at the start makes it valid. For example, `< 3`,
`% 90 == 0` and `>= .5` mean `. < 3`, `. % 90 == 0` and
`. >= .5`. This includes signed expressions: `-1 < 3` reads as `. - 1 < 3`,
but `-1 < . < 3` keeps its explicit input and negative lower bound.
Neither `5 < 10` nor `< .` is valid.

Each trimmed predicate is
limited to 256 UTF-8 bytes to bound parsing and expression depth. Syntax error
offsets count bytes from the start of that predicate. Names and calls are
not expressions.

When `has_predicates()` is false, `accepts(value)` always returns true:
a unit alone is descriptive. Otherwise it requires a finite `f64` and all
predicates to hold. Each comparison tests its two adjacent expressions.
Arithmetic uses Rust `f64` semantics, including signed remainder (`%`),
left associativity within each precedence level and exact comparisons.
A non-finite intermediate, including division or remainder by zero, fails the
predicate. No tolerance is implied: `. % 2 == 0` tests parity for exactly
represented integers, but `. % 0.1 == 0` is not a decimal grid check.
