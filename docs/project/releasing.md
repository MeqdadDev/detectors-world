# Releasing

Publishing to PyPI is automatic once a GitHub Release is published.

## Version numbers

The project follows [Semantic Versioning](https://semver.org/):

| Change | Example |
|---|---|
| Bug fixes | `1.0.0` to `1.0.1` |
| New features that keep existing code working | `1.0.1` to `1.1.0` |
| Changes that break existing code | `1.1.0` to `2.0.0` |

The version lives in one place: `__version__` in `src/detectors_world/__init__.py`. Change it only when releasing.

## Changelog

Add each change that users would notice to `CHANGELOG.md`, in the same pull request, under an `## [Unreleased]` heading at the top.

## Steps

1. On the [Actions page](https://github.com/MeqdadDev/detectors-world/actions/workflows/tests.yml), check that the latest weekly test run passed. GitHub turns weekly runs off after 60 days without activity in the repository. If that happened, turn them on again there.
2. On a branch, update `__version__`. In `CHANGELOG.md`, replace the `Unreleased` heading with the version and date, such as `## [1.0.1] - 2026-10-30`. Check that the section lists everything since the last release.
3. Open a pull request, and merge it once the tests pass.
4. Create the release, with a tag matching the version:

    ```bash
    gh release create v1.0.1 --target main --title "v1.0.1" --notes "See the changelog."
    ```

5. Watch the publish workflow:

    ```bash
    gh run watch
    ```

6. Install the new version in a fresh environment, and try it.

## What the workflows do

| Workflow | Runs on | Does |
|---|---|---|
| `tests.yml` | Pull requests, pushes to `main`, and every Monday | Runs the tests on Linux, Windows and macOS, with the newest and the oldest allowed dependencies, and checks the package build |
| `publish.yml` | A published GitHub Release | Runs the tests, builds the package, checks the version against the tag, and uploads to PyPI |
| `docs.yml` | Pull requests and pushes to `main` | Builds this site, and publishes it from `main` |

Publishing uses PyPI Trusted Publishing, so no token is stored in the repository.
