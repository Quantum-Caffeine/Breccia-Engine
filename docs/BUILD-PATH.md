# Build path

StrataMix builds and runs the binary from the repository-local `target/` directory:

- `cargo build --release --locked` writes `target/release/rustingstrata` (`.exe` on Windows).
- `bench/run.sh` uses `$ROOT/target/release/rustingstrata` by default (and adds `.exe` on Windows).
- `STRATA_BIN` can override the binary path explicitly.

## Why this repository config is needed

Some machines have a global Cargo configuration in `$CARGO_HOME/config.toml` (for example a shared
`CARGO_HOME=D:\GitHub\apiary_rust\.toolchain\cargo`) with:

```toml
[build]
target-dir = "D:/GitHub/apiary_rust/.cargo-target"
```

Cargo merges configuration files, and the repository-local `.cargo/config.toml` has higher priority than
the global one. This repository pins:

```toml
[build]
target-dir = "target"
```

so builds stay in this checkout's `target/` directory. Do not edit the global Cargo config for this
repository; keep the override local.

## Verify

```sh
cargo metadata --format-version 1 --no-deps
cargo build --release --locked
ls target/release/rustingstrata*
```

`cargo metadata` must report `target_directory` ending in this repository's `target` directory, and the
release binary must exist under `target/release/`. `bench/run.sh` accepts `--bin PATH` as an explicit
override when testing another build.
