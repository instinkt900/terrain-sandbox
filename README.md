# Terrain Sandbox

A small open-world terrain editor in Rust with [wgpu](https://wgpu.rs): a streamed world that you can
sculpt, paint, fill with objects and walk around in.

This is the **companion repo** for the Terrain Sandbox tutorial series:
**https://tutorials.arrakeen.site/terrain-sandbox/**

> [!NOTE]
> The tutorial series and the code in this repo were written by Claude (Anthropic's AI model) as an
> experiment: can an AI write a long, multi-chapter programming tutorial with working code at every step?
> A human directed and reviewed the work, but the text and the code are Claude's. Expect mistakes.

## How to use this repo

Each chapter of the tutorial has a git tag (`ch01`, `ch02`, ...) with the finished code for that chapter.
The code at each tag builds and its tests pass.

```sh
git checkout ch05          # the code at the end of chapter 5
cargo run --release
cargo test
git diff ch04 ch05 -- src/ # what chapter 5 adds
```

If you follow the tutorial and get stuck, compare your code with the tag for that chapter. `master` is the
code at the end of the series.

## Requirements

- Rust (stable, edition 2024).
- A GPU with Vulkan, Metal or DirectX 12.
- Linux, Windows or macOS. Chapter 0 of the tutorial installs the tools.

## Layout

- `src/`: the application.
- `assets/`: models, lighting settings and zone data.
- `tools/`: scripts used to write and check the tutorial (snippet checks, diff sections). You do not need
  them to build the code.

## Licence

MIT. See [LICENSE](LICENSE).
