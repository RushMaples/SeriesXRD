# Releasing SeriesXRD

Releases are driven by the tag-triggered workflow in
`.github/workflows/release.yml`: it builds the distributions once, verifies
the tag matches the package version, install-tests the wheel and sdist,
publishes to TestPyPI, waits if the pypi environment requires approval,
publishes the same
artifacts to PyPI through Trusted Publishing (with automatic attestations),
and creates the GitHub release.

## One-time setup (before the first release)

These are account-level actions the workflow depends on. Do them once, in
this order:

1. **Reserve the name with Pending Trusted Publishers.** On both
   [test.pypi.org](https://test.pypi.org/manage/account/publishing/) and
   [pypi.org](https://pypi.org/manage/account/publishing/), add a *pending*
   Trusted Publisher for the project name `seriesxrd` with:
   - Owner: `RushMaples`, Repository: `SeriesXRD`
   - Workflow name: `release.yml`
   - Environment: `testpypi` (on TestPyPI) / `pypi` (on PyPI)

   No API tokens are created or stored anywhere. See the
   [PyPI Trusted Publishers docs](https://docs.pypi.org/trusted-publishers/).
2. **Create the GitHub environments.** Repository → Settings →
   Environments: create `testpypi` and `pypi`. On `pypi`, add yourself as a
   **required reviewer** — this is the manual approval gate between TestPyPI
   and production PyPI.
3. **Protect `main`.** Settings → Branches → add a ruleset/protection rule
   for `main` requiring the CI checks to pass before merging.
4. **Enable Zenodo archiving.** Log in to [zenodo.org](https://zenodo.org)
   with GitHub, flip the toggle for `RushMaples/SeriesXRD` under GitHub
   integration *before* creating the first release. Zenodo reads
   `CITATION.cff` for metadata and archives every GitHub release
   automatically.
5. **Confirm licensing and attribution.** MIT release confirmed with the
   host lab/PI; funding acknowledgment present in `CREDITS.md`; bundled
   phase-library data provenance documented in `docs/phase-sources.md`.

## Push a branch for review

A branch push does not run the release workflow. Check `git remote -v` first.
The commands below use `github` for the remote pointing to
`https://github.com/RushMaples/SeriesXRD.git`. Substitute the correct name
if your checkout uses another one. Never push to a local bundle.

```powershell
git status -sb
git log -1 --oneline
git push --set-upstream github resubmission/software
```

[Open the comparison](https://github.com/RushMaples/SeriesXRD/compare/main...resubmission/software?expand=1)
and create a pull request against `main`. Check the files and CI results.
No DOI change is needed for review.

## Publish an approved release

1. Choose an unused version. Review [existing tags](https://github.com/RushMaples/SeriesXRD/tags)
   and [PyPI history](https://pypi.org/project/seriesxrd/#history).
   Check the Zenodo profile menu under **GitHub** for the enabled
   `RushMaples/SeriesXRD` repository. In GitHub under **Settings > Environments
   > pypi**, check who can approve production. Without a required reviewer,
   production publishing can proceed automatically.
2. In a release pull request, set `VERSION` in `seriesxrd/core/config.py`.
   Match `version`, `date-released` and the PyPI URL in `repository-artifact`
   in `CITATION.cff`. Remove the previous release's `doi` field. Move the
   Unreleased notes in `CHANGELOG.md` under the version and date.
   Check the distribution in a clean checkout with `python -m build` and
   `python -m twine check dist/*`. Merge and check CI on the merged commit.
3. Only when ready to publish, tag that exact commit. Run these PowerShell
   commands one at a time. Stop on any error or unexpected version.

   ```powershell
   git fetch github main --tags
   $release = git rev-parse FETCH_HEAD
   git show --no-patch --oneline $release
   git show "${release}:seriesxrd/core/config.py" | Select-String '^VERSION'
   $version = Read-Host "Approved version without v"
   git tag -a "v$version" $release -m "SeriesXRD v$version"
   git push github "refs/tags/v$version"
   ```

4. Follow [Release in Actions](https://github.com/RushMaples/SeriesXRD/actions/workflows/release.yml).
   After TestPyPI, check the exact build in a fresh environment with its
   dependencies installed. Approve the production deployment if prompted.

   ```powershell
   python -m pip install --no-deps --index-url https://test.pypi.org/simple/ "seriesxrd==$version"
   seriesxrd --help
   seriesxrd-audit --help
   ```

5. The workflow publishes to PyPI and creates the GitHub release. Let
   [Zenodo process the release](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/).
   Open the record for this tag, check the version and archived files,
   then copy its version DOI. If there is no record, inspect the integration
   errors before trying anything else.
6. In a follow-up pull request add `doi: "10.5281/zenodo.<record-number>"` to
   `CITATION.cff` using the actual DOI. Leave the project badge alone.
   This metadata update needs no new release. Cite the version used to
   generate each published result and retain the run settings and input hashes.

## Yanking / fixing a bad release

Never delete and re-upload the same version — PyPI forbids re-using a file
name. Fix forward: bump the patch version, tag again, and yank the bad
release on PyPI (yanked releases stay installable for pinned users but stop
being the default).
