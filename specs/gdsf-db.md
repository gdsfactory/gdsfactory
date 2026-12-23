# `gdsf-db` crate

The `process` metadata key records the selected context alongside the immutable context record in the same write transaction. Selecting an earlier process again changes the pointer without discarding intervening revisions.

Path: `crates/gdsf-db`. A library crate.

The store: persistence for layouts. Owns the columnar encoding, the durable
substrate, sessions and transactions, versioning, and indexes.

## Dependencies

- `gdsf-types` (workspace path `../gdsf-types`).
- `heed` (LMDB bindings, native only) — the memory-mapped transactional
  environment.
- `thiserror`.

The engine is behind `backend`, a small byte-table API (`get`/`put`/`delete`/
`iter`/`prefix_iter`/`len` over eleven named tables): native builds use LMDB,
the only database engine; everything else is a **table host**. A `TableHost` keeps
rows per table (by table code) and offers `read()` — a `TableRead` with `get`,
`scan(table, prefix)` in key order and `len` — and an atomic `apply(batch)`
(`Batch`: `(table code, key, Some(value) | None)` in order). `HostBackend`
implements the seam over any host: a write transaction buffers its puts and
deletes (its reads, scans and counts see them), takes the store's writer lock
for its lifetime, and commits them as one batch; an abort drops them.
`MemoryHost`, the in-process host, keeps a sorted map per table shared
copy-on-write, so a read view is a snapshot a later commit does not change.
`Store::open_memory()` is a store over a fresh `MemoryHost`;
`Store::open_host(host)` over any host. On wasm, `Store::open(path)` uses the
host a factory registered with `set_table_host` gives for `path`, else a fresh
`MemoryHost`; natively it is LMDB and ignores the factory. `StoreInit`
carries optional units and definitions; `Store::open_with` and its host and
`open_or_reset_with` counterparts write them in the transaction that creates a
fresh store's tables and stamps its format version (one commit, one revision
step), while an existing compatible store ignores the seed. A compatible warm
open validates the format and writes nothing. `Store`,
`Session`, `WriteTxn`, the columnar encoding and the format version are
substrate-agnostic. `tests/table_host.rs` covers the host natively (round
trip, abort, versions, a reader's snapshot across a commit, a transaction
seeing its own writes, one batch per commit to a host of the test's own).

## Modules

- `encode` — [`encode_cell`] / [`decode_cell`], the columnar cell codec. A
  cell stores a first-use table of length-delimited XS1 profile values and a
  separate table of optional origins (factory and 64-bit artifact key). Ports
  refer to these by compact indices, preserving order. The physical address
  includes the value, semantic label, exact and snapped pose, mirror, domain
  but excludes origin and user info (including legacy type). Full encoding
  preserves all three. The cell's info follows the ports.
- `store` — [`Store`], [`Session`], [`WriteTxn`], [`InsertPolicy`], [`DbError`].

## The substrate

An embedded memory-mapped transactional key/value environment (LMDB). A single
on-disk store plus a small lock sidecar, providing:

- all-or-nothing commits,
- readers on a consistent snapshot that never block the writer,
- an exhausted reader table triggers stale-reader cleanup and one retry, so a
  killed worker does not prevent later reads; live readers are left intact and
  genuine reader exhaustion remains an error,
- one writer at a time, enforced by the environment (workable across processes
  on one machine),
- crash safety: an interrupted write leaves the last committed state.

Table shape:

- `cells` — key is the cell name; value is `u64` version (little-endian)
  followed by the columnar encoding.
- `meta` — the store format version, library name, library stream version, and
  units. The store records a single on-disk format version (currently **72**,
  bumped when the store's layout or encoding changes; e.g. the unset `None`
  parameter tag, an artifact's factory bindings and external file inputs, a port's `mirror` bit, a layout facet's relative placements
  and a virtual instance, an artifact's process context, a typed
  `ProcessEntry`, a pinned instance, or the exact points of an off-grid
  boundary and port, issue #29) — a
  dedicated constant in [`Store`], independent of the crate versions. [`Store::open`] reads it and
  refuses a store written by an incompatible one ([`DbError::UnsupportedFormat`];
  [`DbError::is_format_mismatch`] reports the case so a caller can regenerate);
  it writes the current version only on first open. A mismatch is regenerated,
  never migrated: [`Store::open_or_reset`] deletes only the native store's `data.mdb` and
  `lock.mdb`, preserving local settings and other sibling files,
  or on a target with no filesystem clears the table host registered for the
  path ([`clear_table_host`], the web's page tables), and recreates it at the
  current version. The library
  stream version defaults to 600 when a store never recorded one, so a freshly
  authored store exports a valid GDS header.
  The meta table also indexes factory names for replaying a short-name
  decision: `F`, the definition kind byte, the leaf hash and factory id
  (big-endian) map to the full name. `factories_named` checks the leaf in the returned
  names, so a hash collision cannot add a candidate. The index changes
  atomically with factory writes, kind changes and deletions.
- `parents` — the reverse-reference index: child name → set of parent names.
- `documents` — opaque named blobs, read and written whole
  ([`Session::document`], [`WriteTxn::put_document`], `delete_document`,
  `document_names`). The encoding is the caller's concern. **No caller in the
  repository writes to it today** — the table is reserved, kept at the current
  format version. Circuits used to live here as one `postcard` blob; a realization now stores
  its recorded circuit with its artifact in `artifacts`.
- `process` — key is a kind byte then a big-endian fingerprint, so a prefix
  scan by kind returns one structure's entries in fingerprint order; value is
  the structure's canonical interchange bytes. A project's **process**: the layer map,
  stack, views, constants, materials and routing strategies, each
  content-addressed and immutable ([`Session::process`],
  `process_fingerprints`; [`WriteTxn::put_process`]).
- `contexts` — key is the context id (big-endian `u64`); value is a
  `postcard`-encoded `ContextRecord { name, entries }`, a project's flavor bound
  to the fingerprint of each structure it resolves from ([`Session::context`],
  `contexts`; [`WriteTxn::put_context`]). It is derived, so the store can
  enumerate the flavors it holds.
- `factories` — key is the factory id (big-endian `u64`, the `definition_id` of
  its qualified name); value is a `postcard`-encoded `FactoryRecord { id, name,
  kind, latest }`, `latest` being the fingerprint of the most recently
  registered revision ([`Session::factory`], `factories`;
  [`WriteTxn::put_factory`], `delete_factory`, which also removes the factory's
  revisions).
- `revisions` — key is `(factory id, fingerprint)` (both big-endian `u64`, so a
  factory's revisions are contiguous); value is a `postcard`-encoded
  `DefinitionMeta` **schema only** — one immutable declaration of the factory
  ([`Session::revision`], `revisions(factory)`; [`WriteTxn::put_revision`],
  `delete_revision`). `Session::definition(id)` / `definitions()` read each
  factory's **latest** revision. A definition's contract is `params ->
  Interface` and is **not** stored per definition; a realized cell's ports carry
  it. A cell
  record carries only the `GDSF` magic bytes as a corruption check, not its own
  version (the store format version is the single compatibility gate).
- `artifacts` — key is the artifact id (big-endian `u64`); value is a
  `postcard`-encoded `Artifact { factory, revision, context, params, consumed,
  inputs, files, extra, bindings, payload, circuit }` — a factory's immutable result
  with its provenance, including short-name selections, misses, exact cell lookups and PDK-scoped profile bindings,
  whatever the kind: a cell (whose geometry is the `cells` row `<factory>$<id>`),
  a cross-section profile or a materializer config ([`Session::artifact`],
  `artifacts`; [`WriteTxn::put_artifact`], `delete_artifact`). A reader may
  decode the artifact without its circuit (`Store::artifact_head`) or only its
  factory and params (`Store::artifact_identity`). Imported cells
  have none. `context` is the process it was built in. Format 63 resets
  artifacts built without dependencies from structured parameter values;
  their input lists cannot certify a hit after a nested factory changes.
- `calls` — key is `(factory id, call key)` (both big-endian `u64`; the call key
  is `gdsf_types::call_key(factory, context, params)`, the call without a
  revision, in its process);
  value is a `postcard`-encoded `Vec<u64>` of **candidate** artifact ids, oldest
  first. [`WriteTxn::add_candidate`] makes an id the newest candidate: it
  appends it, or moves an already listed id to the end, and writes nothing when
  it is already last; a row is never replaced by a newer build ([`Session::candidates`],
  `factory_artifacts(factory)`, `calls`; [`WriteTxn::delete_call`]).
- `checks` — key is the checked artifact id (big-endian `u64`), the check kind
  byte and its 32-byte input fingerprint, so one artifact's checks scan in kind
  then fingerprint order; value is a `postcard`-encoded `CheckRecord` — a
  **rewritable** LVS, DRC or connectivity result linked to the artifact it
  checked ([`Session::check`], `checks`, `checks_for`; [`WriteTxn::put_check`],
  `delete_check`, `delete_checks_for`). A record is never a root: cleanup drops
  a record whose artifact it removes.

## Columnar encoding

[`encode_cell`] groups elements by kind (boundary, path, sref, aref, text, node,
box) and stores each kind as parallel columns:

- fixed fields as per-element arrays (layers, type numbers, origins, colrow),
- optional fields (elflags, plex, pathtype, width, extensions, presentation,
  strans) as a presence bitset followed by the present values,
- coordinates as an offsets column plus a flat `i32` run,
- properties and text strings in length-prefixed side buffers addressed by
  offsets,
- a positive contour count per boundary. The coordinate offsets address
  contours (exterior first); flags, plex, layer, datatype and properties
  still address boundaries. The sparse exact tail uses a flattened contour
  index, point count and `f64` pairs. Duplicate indices, mismatched sample
  counts and samples that do not round to the grid coordinates are errors,
- the exact origins of explicitly exact `Sref`s as a sparse tail (sref index,
  `f64` pair), written only while they still round to `origin`,
  and each port's exact position as a presence byte plus an `f64` pair
  (issue #29), so all three are part of the content address.

Decoding restores a `Cell`; elements come back grouped by kind, so the original
interleaving of different kinds is not preserved (order within a kind is).
Offsets read from the data are validated (monotonic, in range) so a corrupted
value yields [`EncodeError::Truncated`] rather than an out-of-range slice panic;
truncated input likewise decodes to an error.

## Versions and insert policy

Each stored cell has a `u64` version, bumped on every write. [`WriteTxn::put_cell`]
takes an [`InsertPolicy`]:

- `Insert` — new cell only; fails if the name exists.
- `ReplaceIfVersion(expected)` — replaces only if the stored version equals
  `expected`; fails on mismatch or if absent. This is the recommended default.
- `Force` — overwrite unconditionally.

`delete_cell` removes a cell and updates the reverse index; it is purely a
cell-row operation (an artifact naming the cell is the caller's concern).
Deleting and overwriting are what compaction later reclaims.

## Sessions and library assembly

- [`Store::open`] records each open store's canonical path, so a second open
  of the same store in one process is refused with [`DbError::AlreadyOpen`]
  (LMDB must not open an environment twice); the record is released when the
  [`Store`] is dropped.
- [`Store::read`] returns a [`Session`] on a consistent snapshot; it never
  blocks and is never blocked by the writer. Its `snapshot_revision()` reports
  the revision the snapshot began at. The environment keeps LMDB's
  default per-thread reader-slot caching, so a warm thread's read transactions
  are lock-free and scale across threads; a session is tied to its thread.
  `MDB_NOTLS`, which takes and releases a slot per transaction, was tried and
  reverted because it makes every read transaction take the reader table's
  lock (about 7-9x slower on eight threads,
  `crates/gdsf-sdk/tests/concurrency.rs`). A process killed mid-read leaves its
  slots (one per reader thread) occupied — LMDB cannot reclaim a dead reader on
  Windows, its probe opening the process without `SYNCHRONIZE` — and
  `max_readers` is 1024: a generous table is the guard against
  `MDB_READERS_FULL`. Several threads and several processes may read at once —
  a host runs concurrent builds as separate `gdsf` subprocesses — and the reader
  table's lock is held only to claim a slot, never across the read. Tests track
  it at the store level (`crates/gdsf-db/src/backend.rs`:
  `concurrent_readers_make_progress`, `concurrent_processes_read`) and at the
  SDK level (`crates/gdsf-sdk/tests/concurrency.rs`:
  `concurrent_compose_threads`, `concurrent_compose_processes`).
- [`Session::library`] assembles all cells into a `gdsf_types::Library`,
  assigning cell ids in sorted-name order and resolving `Sref`/`Aref` targets by
  name. Units default to `Units::default` when the store never recorded any (a
  store authored only through the Python SDK).
- [`WriteTxn::commit`] applies everything atomically; `abort` discards it. A
  write transaction can also **read** what it touches — `cell(name)`,
  `version(name)`, `factory(id)`, `revision(factory, fingerprint)`,
  `artifact(id)`, `candidates(factory, call)`, `calls()`, `names()`,
  `parents_of(child)`, `factories()`, `revisions(factory)`, `artifacts()`,
  `check(checked, kind, hash)`, `checks()`, `checks_for(checked)` —
  so a publish checks, and a cleanup decides, inside the same transaction
  that writes. `is_dirty()` reports
  whether it has written anything.

## Cleanup

[`Store::compact_to`] writes a compacted copy of the store (a directory
containing `data.mdb`) via the environment's copy-with-compaction, reclaiming
space from overwritten and deleted entries. This is the explicit space-reclaim
step; nothing runs automatically. Deciding which artifacts are unreachable and
deleting their rows is `gdsf-sdk`'s `Project::cleanup` ([`gdsf-sdk`](gdsf-sdk.md)).

[`Store::clear`] empties every table **in place**, in one write transaction,
keeping only the format version, so an environment change invalidates every
cached result without closing and reopening the store (a host's `Arc` handles
and other processes' sessions keep working) and the cleared store is not
mistaken for one an older engine wrote. It is
the `gdsf-sdk` `Project::reset` a session runs on a host's behalf; the
filesystem-level counterpart is `Store::open_or_reset`'s `reset`, which deletes
`data.mdb`/`lock.mdb` because the format-mismatch gate holds the environment
alone.

## Spatial index

`spatial::SpatialIndex` is a uniform-grid index over cell bounding boxes,
built from the store (`Session::spatial_index`, backed by
`Session::cell_bboxes`). `query_region` returns the names of cells whose
bounding box overlaps a region. Most entries are bucketed into every tile they
touch; entries spanning more tiles than a cap are kept in a separate oversized
list that every query tests directly, so the grid stays bounded and no
overlapping cell is missed.

## Layer queries

`Session::cells_using_layer(layer, datatype)` returns the names of cells with a
boundary or path on that layer (via `Cell::uses_layer`). This scans cell
values; it is a lookup, not an index.

## Tests

- `tests/codec.rs` — round-trips every cell of all 358 gdsfactory files, plus a
  synthetic cell covering every element kind and optional field.
- `tests/store.rs` — write/reopen/read; version conflict refusal and
  matching-version replace; fail-if-exists and force; a reader keeping its
  snapshot while a writer commits (on a second thread); a reader in a **separate
  process** holding its snapshot while this process commits (via the
  `store_probe` helper binary); an aborted write leaving no trace; compaction
  preserving data; the reverse-reference index tracking edits; the layer query;
  ingesting a real file and reloading it; factory, revision, artifact and call
  rows round-tripping (candidates appended, not duplicated).

## Revision and the web's shared tables

A store carries a **revision** (`meta["revision"]`, a `u64`, absent reads as
0): how many write transactions have committed changes to it. A committing
`WriteTxn` that wrote anything reads it **inside its own transaction** and
writes it back plus one, so every process sharing an LMDB store, and both
runtimes sharing the page's tables on the web, count the same; a transaction
that wrote nothing does not move it. `Store::revision()` reads it; a read
session's `Session::snapshot_revision()` reports the revision its snapshot
began at, which a later commit does not change. Tests use it to show that a
hit writes nothing.

There is no replication: on the web the host page and Pyodide use **one** store, the
page's shared tables, as their table host; Pyodide runs in a worker and
keeps a working set of those tables for one run, returned to the page when the
run succeeds. The `wire` module is how a
host exchanges rows with the page: keys and values as lower-case hex (whose
order is the bytes' order), `wire::ABSENT` (`-`) for a missing key, a batch as
the JSON array `[[table, "key", "value" | null], ...]` (`batch_json`) and
scanned rows as `[["key", "value"], ...]` (`rows_from_json`); both runtimes'
hosts use it, so the page sees one encoding.

## Not implemented

- Per-element spatial queries (the index is over cell bounding boxes; polygon
  predicates live in `gdsf-types::geometry`).
- In-place space reclaim of a live store (compaction writes a copy).
