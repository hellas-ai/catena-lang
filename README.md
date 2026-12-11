# Catena

A Rust monorepo managed as a Cargo workspace. Requires Rust 1.85 or newer.

## Development

```sh
cargo check --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo run -p catena-cli -- --help
```

Add new crates under `crates/`; the workspace includes them automatically.
Crates inherit shared package settings from the root `Cargo.toml`. Shared
dependencies belong in `[workspace.dependencies]` and can be used by member
crates with `workspace = true`.

## Folder Structure

```text
.
├── .github/
│   └── workflows/    # CI workflows
├── build/            # Generated output; only .keep is tracked
├── crates/
│   └── catena-cli/   # Command-line interface
├── design/           # Design notes and architecture documents
├── AGENTS.md         # Instructions for coding agents
└── README.md         # Project overview and repository layout
```
