# Design documents

The documents the package is built from. The user documentation is the site under `docs/`; these are for people
who change the package or need to check what it promises.

| File | What it is | Who it is for |
|---|---|---|
| [`SPEC.md`](SPEC.md) | The specification: scope, architecture, public API, release matrix, code provenance, quality bar. It wins where the other files differ | Contributors and reviewers; users checking what is under the stability promise |
| [`DESIGN.md`](DESIGN.md) | Harness validity: the leak types L1–L12, the checks C1–C10 and the harness card | Anyone writing or reviewing a setting or a check |
| [`BUILD_PLAN.md`](BUILD_PLAN.md) | The engineering work plan (tasks, order, reuse decisions) and the stability and compatibility policy | Maintainers and contributors |
| [`COMPAT.md`](COMPAT.md) | Supported and tested Python and Inspect versions, platforms, the coverage baseline, known exceptions | Users checking that their environment is supported; maintainers at release time |

The test catalogue is [`tests/TEST_PLAN.md`](../tests/TEST_PLAN.md), generated from the tests by
`python tests/_gen_catalogue.py`.
