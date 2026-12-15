# AGENTS.md

Guidance for contributors, human or AI coding agent, working in this
repository.

## Project

gdsfactory10 is the Rust-based implementation of gdsfactory: the domain model
(`gdsf-types`), the store (`gdsf-db`), the SDK (`gdsf-sdk`) and the `gdsfactory`
Python package (the root crate). See `README.md` for the crate map.

In comparisons, call this implementation **gdsfactory10** and the pinned
reference **gdsfactory9**. Both use `import gdsfactory as gf`. Keep literal
identifiers such as `gdsf-sdk`, `.gdsf/` and `upstream/` in paths and commands.

Where to look:

- `README.md` — the crates and how to build and test them.
- `specs/` — what the code does today (living specification), one per crate.
- `TESTING.md` — how to run the tests.
- `.agents/skills/` — step-by-step procedures, one `<name>/SKILL.md` each (a
  local benchmark run).

Explain the reason for a design where it matters, in the code, spec or doc
itself, rather than pointing somewhere else for it.

## Workflow

- **Keep small things small.** A bug fix, a refactor, a tweak, or anything
  minor is just an edit. Do not rewrite a spec unnecessarily and do not run a
  verification gauntlet for it.
- **Changes go through pull requests.** Work on a topic branch, commit with
  clear, descriptive messages, and open a PR targeting `main`; small fixes and
  documentation changes too. Never commit or push directly to `main`. Re-check
  `git status` before committing and stage explicit paths so nothing is
  accidentally left out or swept in. PRs are **squash-merged**, so each lands
  as one commit titled by the PR.
- **Update `specs/` in the same commit** as any change to implemented
  behaviour: present-tense reality, never aspirational.
- **Regenerate the guide on the branch, before merging.** When docs, the mirror
  ledger, or divergences change, run `just docs-gen` (and `just docs-build` if
  needed) on the branch before merging — never regenerate on `main` after the
  merge.
- **Run pre-commit.** `pre-commit run --all-files` must pass before a PR.
- **Don't over-verify.** Run the crate's own tests for a local change; the full
  suite when a change crosses crates. Check the web/wasm build only after
  working on wasm or web features, or when asked.
- **Leave CI alone unless the change is about CI.**

## Rules

- **Dependencies point one way.** The crates form a stack
  (`specs/workspace.md`); a lower crate never depends on a higher one, and
  nothing here depends on code outside this repository except crates.io.
- **No migrations.** A store-format change resets the cache (the store is a
  derived cache keyed by a format version); do not add back-compat readers or
  shims.
- **Tests stay inside the repository.** A test reads only its own crate's
  fixtures, a sibling crate's, or `vendor/gdsfactory-test-data`.
- **Touching the SDK?** Rebuild the extension before testing:
  `uv run --reinstall-package gdsfactory pytest` from the repository root. Edits to
  `python/gdsfactory/**` apply at once (editable install); only the Rust
  extension is a build artefact. Regenerate and commit the type stub when a
  binding's signature changes (`specs/gdsf-python.md`, "Type stubs").
- **Performance-sensitive change?** Compare a `just bench` run before and after
  it (the `benchmark` skill) and mention the result in the PR.
