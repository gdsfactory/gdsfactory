# SDK compatibility checks

The `SDK semver` workflow runs on pull requests, the SDK branch, SDK release tags and
manual dispatches. Its Rust job checks workspace library APIs with
`cargo-semver-checks`; its Python job checks the `gdsfactory` package and the
committed PyO3 stub with Griffe, and regenerates the stub to detect drift.
Both use the SDK version in `pyproject.toml`, the root `Cargo.toml` and
`python/gdsfactory/_version.py`; their release and prerelease numbers must agree. A detected incompatible API change
requires a higher SDK major version. Support-crate Cargo versions are not used
for this decision. Rust checks run on Linux with the tool's default feature
selection; Python checks use the statically visible API. Behavioral changes,
other target configurations and dynamic interfaces still require tests and
review.

The baseline is the latest reachable `sdk-v*` release tag, excluding a tag on
the commit being checked. Before the first tag it is commit
`a396d3a3ac1d20a82ed650dbbb9a5cea0203d9d5`, the SDK branch snapshot when the
checks were introduced; this initial baseline is not a released artifact.
Create an `sdk-v<version>` tag at each SDK release. After an SDK major bump,
subsequent pull requests compare against the first SDK-branch commit of that major
until its release tag exists, so the major bump does not exempt later changes.
The checks are a CI gate only when both job statuses are required by branch
protection, and the release process must require the same workflow before
publishing.
