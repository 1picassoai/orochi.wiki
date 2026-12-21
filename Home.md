# Welcome to the OROCHI Wiki

**OROCHI (大蛇)** is an **Apache-2.0**, single-binary, bare-metal **C++17 + Pure Vulkan 1.2** LLM engine (`0% CUDA`, `0% Python`, `0% speculative-decoding tricks`) built to run 30B dense and 35B MoE models directly from standard `.gguf` files on everyday **8 GB NVIDIA & AMD GPUs**.

## Engineering Deep Dives

- **[Running 30B Dense Models in 8 GB VRAM at 27 tok/s in Pure Vulkan 1.2](Running-30B-Dense-Models-in-8GB-VRAM-at-27-toks-in-Pure-Vulkan-1.2)** — Exact `7.53 / 8.00 GiB` VRAM budget, why 2-bit `W_down` failed quality tests (`3.5/8` → `7.5/8`), L2-hot 4-row sequential AVX2 `s2_quad_axpy_1tok_avx2`, cgroup CFS throttling fix, and 30-second reproduction commands.
- **[Models Support](Models-Support)** — Live-verified flagships (`Muse-Glimmer-1.5-30B`, `Qwen3.5-35B-A3B`, `Qwen3.8-27B`), drop-in dense & MoE catalog, and hardware speed cutoffs.

## Official Links

- **Repository:** [github.com/1picassoai/orochi](https://github.com/1picassoai/orochi)
- **v0.3.0 Releases (Linux & Windows `.exe`):** [github.com/1picassoai/orochi/releases/tag/v0.3.0](https://github.com/1picassoai/orochi/releases/tag/v0.3.0)
- **License:** [Apache-2.0](https://github.com/1picassoai/orochi/blob/main/LICENSE)
- **Website:** [orochi.juvina.ai](https://orochi.juvina.ai)
