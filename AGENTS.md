# arcae: Arrow C++ and Python Bindings for casacore

[ska-sa/arcae](https://github.com/ska-sa/arcae) provides Apache Arrow bindings
for [casacore](https://github.com/casacore/casacore) tables (the CASA Table Data
System, CTDS). It implements a focused subset of
[python-casacore](https://github.com/casacore/python-casacore) that releases the
GIL and offers safe multi-threaded access to CASA tables, so MeasurementSet data
can be read concurrently and exported to Arrow, Parquet and Zarr.

```python
import arcae
T = arcae.table("/data/data.ms", ninstances=4)
AT = T.to_arrow(columns=["TIME", "DATA"])
data = T.getcol("DATA", index=(slice(0, 100),))
```

Read [`design/design.md`](design/design.md) before changing the threading,
locking, instance or read/write machinery. It describes `0.4.0-dev` (see
Branches), except for its section on spreading I/O over instances, which
describes `main`.

## Where things live

- `src/arcae/__init__.py`: the public entry points, `arcae.table()` and
  `arcae.safe_multithreaded_writes()`.
- `src/arcae/lib/arrow_tables.pyx`: the Cython `Table` class wrapping the C++
  `NewTableProxy`.
- `src/arcae/config.py`: `arcae.config`, the runtime configuration.
- `src/arcae/testing.py`: test helpers, including the `sanity()` check run on
  wheels.
- `src/arcae/applications/`: the `arcae` command line tool (`applications`
  extra).
- `cpp/arcae/isolated_table_proxy.{h,cc}`: table instances and task dispatch
  (and, on `0.4.0-dev`, table locking).
- `cpp/arcae/new_table_proxy.{h,cc}`, `cpp/arcae/table_factory.{h,cc}`: the
  C++ table API and table construction.
- `cpp/arcae/read_impl.{h,cc}`, `cpp/arcae/data_partition.{h,cc}`,
  `cpp/arcae/result_shape.{h,cc}`, `cpp/arcae/selection.h`: the read path.
- `cpp/arcae/write_impl.{h,cc}`: the write path.
- `cpp/arcae/type_traits.{h,cc}`, `cpp/arcae/descriptor.{h,cc}`: CASA types and
  table descriptors.
- `vcpkg/overlay-ports/casacore/`: casacore, built from source with arcae's
  patches, one per concern.
- `vcpkg/manifest/vcpkg.json`, `vcpkg/overlay-triplets/`: the C++ dependencies
  and how vcpkg builds them.
- `benchmarks/`: benchmark scripts.

## Rules

- casacore and its dependencies are linked statically into the extension
  module, which exports only `PyInit_arrow_tables`. Keep it that way: CI fails
  the wheel if any other symbol is exported (`ci/scripts/run-tests.sh`). A new
  vcpkg dependency must build as a static, hidden-visibility archive under the
  overlay triplets.
- Changes to casacore go in a new numbered patch under
  `vcpkg/overlay-ports/casacore/`, listed in its `portfile.cmake`.
- The extension is marked free-threading compatible. Shared Python state
  (such as `arcae.config`) must be thread-safe.

## Branches

- `main`: arcae 0.5.x. Writes are supported only with `ninstances=1`, and
  `arcae.safe_multithreaded_writes()` returns `False`.
- `0.4.0-dev`: arcae 0.4.0 alphas, with writes supported for any
  `ninstances`. It contains the `FileLocker` changes that
  `design/design.md` describes.

## Tooling

Create a virtual environment and install the build system requirements
(`[build-system] requires` in `pyproject.toml`) and `ninja` into it. The
editable install below pulls in the extras (`test`, `dev`, `applications`).

The following commands are run from the repository root in that environment.
The first CMake configure builds casacore and the other dependencies with
vcpkg, which takes a while. Later runs reuse vcpkg's binary cache.

- Configure the C++ build: `cmake -S . -B build -G Ninja`. The editable
  install below reuses `build/` through scikit-build-core, which uses Ninja, so
  configure with Ninja too.
- Build the C++ library and tests: `cmake --build build`.
- Run the C++ tests: `ctest --test-dir build --verbose`.
- Build and install the Python extension and its extras in editable mode,
  reusing `build/`:
  `pip install --no-build-isolation --config-settings=editable.rebuild=true -Cbuild-dir=build -ve ".[test,dev,applications]"`
- Run the Python tests: `python -m pytest src/arcae/tests`.
- Run the linters and formatters: `pre-commit run --all-files`.

## Tests

- C++ tests use gtest, in `cpp/tests/`, one executable per `*_test.cc`
  registered in `cpp/tests/CMakeLists.txt`. They create the tables they need
  (helpers in `test_utils.{h,cc}`).
- Python tests use pytest, in `src/arcae/tests/`. `conftest.py` runs every
  test with `validation-level` set to `full`.
- Tests comparing against python-casacore use
  `pytest.importorskip("casacore.tables")`. The `test` extra installs
  python-casacore only on Linux x86_64 with Python < 3.14. CI runs the full
  suite on Linux x86_64, and only `arcae.testing.sanity()` elsewhere.
- The duckdb test skips when duckdb is missing (it isn't installed for the
  free-threaded wheels).

## Test data

Most Python tests build small MeasurementSets in temporary directories
(fixtures in `conftest.py`). The `tau_ms` fixture downloads the
`HLTau_B6cont.calavg.tav300s` MeasurementSet from the ratt-public-data S3
bucket, checks its SHA256 and caches the tarball under
`platformdirs.user_cache_dir("arcae")/test-data`. Tests using it need network
access the first time.

## Conventions

- C++: C++20, formatted by clang-format (`.clang-format`: Google style, 90
  columns). The `arcae` library compiles with `-Wall -Werror -pedantic`.
- Python: formatted and linted by ruff, type-checked by mypy.
- Cython: linted by cython-lint, with double-quoted strings.
- pre-commit (`.pre-commit-config.yaml`) runs all of the above.
- Record user-visible changes at the top of `HISTORY.rst`, under the literal
  heading `X.Y.Z (DD-MM-YYYY)` (add it if the top section is a release; the
  release commit fills it in), as ``* Description (:pr:`NNN`)``.
- Releases are cut with tbump (`tbump.toml`).
