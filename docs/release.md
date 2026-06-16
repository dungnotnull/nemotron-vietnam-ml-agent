# Release process (maintainers only)

`nemotron-vietnam-ml` follows [Semantic Versioning](https://semver.org/).

## 1. Prepare the release

```bash
make release VERSION=1.2.0
```

This:

- Updates `agent/version.py` (`__version__ = "1.2.0"`).
- Stages `agent/version.py` and `CHANGELOG.md`.
- Commits with `chore(release): v1.2.0`.
- Tags `v1.2.0`.

Update `CHANGELOG.md` first — move `[Unreleased]` items into a new
`[1.2.0] - YYYY-MM-DD` section.

## 2. Push and let CI do the rest

```bash
git push origin main
git push origin v1.2.0
```

The `release.yml` workflow builds the wheel + sdist, publishes to
PyPI, and builds/pushes the multi-arch Docker image to GHCR.

## 3. Smoke test the release

Against the published image:

```bash
docker run --rm -p 8006:8006 \
  ghcr.io/nemotron-vietnam/nemotron-vietnam-ml:1.2.0
```

Walk through every scenario in
[`tests/test-scenarios.md`](../tests/test-scenarios.md) and confirm
each passes.

## 4. Announce

- GitHub Release notes (auto-generated from the changelog).
- Project discussion channel / mailing list.
- Update the "Supported Versions" table in `SECURITY.md` if a minor
  version drops off.

## Hotfix releases

For a `1.2.1` patch:

1. Branch `hotfix/1.2.1` from the `v1.2.0` tag.
2. Apply the minimal fix; add a regression test.
3. `make release VERSION=1.2.1` from that branch.
4. Cherry-pick the fix back to `main`.

## Yanking

If a release must be withdrawn:

```bash
twine yank nemotron-vietnam-ml==1.2.0
```

Leave the Git tag in place; document the yank in `CHANGELOG.md` and
the GitHub Release notes.
