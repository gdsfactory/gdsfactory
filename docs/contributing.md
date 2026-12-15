# Contributing to gdsfactory

Bug reports, examples, documentation improvements, PDK feedback and code
changes are welcome. Ask questions in [Discussions](https://github.com/gdsfactory/gdsfactory/discussions)
or [open an issue](https://github.com/gdsfactory/gdsfactory/issues/new/choose).
Please follow the [code of conduct](code_of_conduct.md). Report vulnerabilities
privately using the [security policy](https://github.com/gdsfactory/gdsfactory/security/policy).

## Set up a checkout

Fork the repository, then clone your fork with the public regression data.
Install [Rust via rustup](https://rustup.rs/), [uv](https://docs.astral.sh/uv/),
[just](https://just.systems/) and [pre-commit](https://pre-commit.com/).

```sh
git clone --recurse-submodules https://github.com/YOUR-USERNAME/gdsfactory.git
cd gdsfactory
git switch -c my-change
rustup show
uv sync --locked
pre-commit install
uv run python -c "import gdsfactory as gf; print(gf.c.straight())"
```

If you already cloned the repository, run `git submodule update --init --recursive`.
The first build compiles the native extension. Python changes under
`python/gdsfactory/` take effect immediately. Rebuild after editing Rust.

## Test a change

Start with a small regression test for the behavior you want to change.
For example:

```sh
uv run pytest tests/test_path_core.py
cargo test -p gdsf-sdk
uv run --reinstall-package gdsfactory pytest
```

Use `just test` for changes spanning crates. When geometry changes, inspect
the difference before updating any reference. Do not regenerate snapshots
just to make a test pass. See [Testing](https://github.com/gdsfactory/gdsfactory/blob/main/TESTING.md)
for the regression data, compatibility suites and notebook checks.

## Submit a pull request

- Update the relevant file in `specs/` when behavior changes. For documentation
  or API updates run `just docs-gen` and commit regenerated pages.
- Run `pre-commit run --all-files` and `uv run --locked ty check`.
- Push the branch to your fork and open a pull request against `main`. Explain
  what changed, why, and which tests you ran. Mention any migration impact.

For the crate map and development conventions, read the
[repository overview](https://github.com/gdsfactory/gdsfactory#readme)
and [contributor instructions](https://github.com/gdsfactory/gdsfactory/blob/main/AGENTS.md).
