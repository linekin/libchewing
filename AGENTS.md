# AGENTS.md

## Cursor Cloud specific instructions

This is **libchewing** (v0.3.3), a C library for intelligent Chinese phonetic (Zhuyin/Bopomofo) input. It uses **GNU Autotools** as its build system.

### Build workflow

```
./autogen.sh          # bootstrap autotools (only needed once or after configure.ac changes)
./configure --prefix=/usr --enable-debug
make -j$(nproc)
```

### Running tests

The test suite lives in `test/` and is **not** included in the top-level `SUBDIRS`, so `make check` from the repo root does **not** run tests. You must run:

```
cd test && make check
```

This runs both:
- `testchewing` — feeds phonetic keystrokes from `test/test.txt` and prints converted Chinese text
- `do-test` — unit tests via the `check` framework (key2pho, UTF-8 util, plat_mmap)

### Other test tools (in `test/`)

- `simulate` — batch accuracy test against `data/tsi.src` phrase corpus
- `randkeystroke <N>` — generates N random keystroke sequences for fuzz testing
- `genkeystroke` — interactive ncurses-based keystroke tester (requires terminal)

### Key caveats

- After `./autogen.sh`, the generated `configure` script and `Makefile.in` files are placed in the source tree (not gitignored). A `make distclean` removes all generated build artifacts if you need a clean slate.
- Build-time data generation tools (`sort_word`, `sort_dic`, `maketree`) in `src/tools/` compile raw dictionary data from `data/` into binary `.dat` files. These are built automatically by `make` and do not need separate invocation.
- The library produces several compiler warnings (unused return values, string overflow) which are expected and harmless for this codebase version.
- Build dependencies: `gcc`, `autoconf`, `automake`, `libtool`, `pkg-config`, `check` (unit tests), `libncursesw5-dev` (genkeystroke TUI).
