# Running 30B Dense Models in 8 GB VRAM at 27 tok/s in Pure Vulkan 1.2

> **No speculative decoding. No CUDA. No Python. No 24 GB card hidden behind a demo.**  
> **Hardware:** Single **8 GB NVIDIA GeForce RTX 3070** (`8192 MiB` physical VRAM, `448 GB/s` GDDR6) + consumer x86-64 AVX2 host CPU.  
> **Model:** Meta `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`15.7 GB` on disk · 30B dense parameters · 52 layers · `hidden=5120`, `intermediate=19968`).  
> **Result (`v0.3.0`, Apache-2.0):** **27.0–29.1 tok/s** plain decode (**26.6 tok/s** at `8.8K` cached multi-turn context with `Think: ON`) inside **7.53 / 8.00 GiB Active VRAM** (`7775 / 8192 MiB` reported by `nvidia-smi`).

---

## 1. Why Every Local-LLM Developer Assumes This Is Impossible

Take a standard `Q4_K_M` GGUF of a 30B dense model (~`15.7 GB`). On an 8 GB GPU with standard layer-offload engines (`llama.cpp` / `Ollama`), the arithmetic is brutal:

- Only ~`21–24` of the `52` transformer layers fit in 8 GB VRAM alongside a KV cache.
- The remaining **28–31 full layers** spill onto system RAM (`~40–60 GB/s` DDR4/DDR5) — forcing the CPU to stream **~8–9 GB of dense weights per token**.
- `8.5 GB / 50 GB/s ≈ 170 ms/tok` → **5–6 tok/s**, before attention or KV overhead.

People see "30B on 8 GB at 27 tok/s" and assume either:
1. It is a **MoE** model pretending to be 30B dense, or
2. It is hiding **speculative decoding** or aggressive quantization that turns code output into garbage.

OROCHI does neither. Instead, it treats the **8 GB GPU + AVX2 host CPU** as a **single asymmetric co-processor** split *inside every FFN layer* rather than across layers, using **Walsh-Hadamard rotated 3.125-bit DP4A packing** on the GPU and an **L2-hot 4-row AVX2 streaming tail** on the CPU.

---

## 2. Exact 8 GB VRAM Budget Breakdown (`7.53 / 8.00 GiB`)

Every megabyte on an 8 GB card matters (`8192 MiB` minus ~`400 MiB` Vulkan driver / display / allocator headroom leaves **~7.60 GiB** usable). Here is the exact memory layout OROCHI allocates for `Muse-Glimmer-1.5-30B` across all **52 layers** (taken verbatim from OROCHI's startup telemetry):

| Resident GPU Allocation | Precision & Packing | Dimensions (52 Layers) | VRAM Footprint |
| :--- | :--- | :--- | :---: |
| **Attention Projections (`W_q`, `W_o`) + `W_k`, `W_v`** | **3.125-bit `g256`** FWHT-128 DP4A (`W_q, W_o`) + 4-bit (`W_k, W_v`) | All 52 layers GPU-resident | **1.55 GiB** |
| **GPU-Resident Dense MLP (`W_gate`, `W_up`, `W_down`)** | **100% 3.125-bit `g256`** FWHT-128 DP4A | **14,336 of 19,968** FFN neurons/layer (`71.8%`) across 2 slabs | **5.42 GiB** |
| **GPU-Resident LM Head (`lm_head`)** | **2-bit DP4A** Stage-1 + **Top-128 exact BF16** rerank | `vocab=202,048 × 5120` | **0.33 GiB** |
| **32K Context KV Cache (100% GPU-Resident)** | **4-bit S4** quantized K/V | `ctx=32,768` across hybrid attention layers | **0.14 GiB** |
| **Scratch, Norms, RoPE, Vulkan Descriptors** | FP16 / FP32 | Activation buffers + staging | **0.09 GiB** |
| **Total OROCHI Active VRAM** | — | **52 / 52 GPU layers** | **7.53 / 8.00 GiB** |
| **`nvidia-smi` Process Total** | Includes NVIDIA Vulkan driver | `417 MiB` free safety margin | **`7775 / 8192 MiB`** |

**What sits in system RAM?**  
Only the remaining **5,632 FFN tail neurons per layer** (`28.2%` of the FFN width) — packed in **2-bit FWHT-128** (`~1.05 GiB` total across all 52 layers), plus the **KV-Vault** host tier when scaling context beyond `32K` up to `262K`.

---

## 3. Why 2-Bit `W_down` Failed (Quality Ablation: `3.5/8` → `7.5/8`)

Speed without coding intelligence is worthless. During `v0.3.0` development we tested `Muse-Glimmer-1.5-30B` against hard, multi-file engineering prompts (deterministic TypeScript state-machine + Jest invariant suites, and Rust zero-dependency concurrency crates) — scored strictly out of `8.0` on contract correctness, edge cases, overflow guards, and test determinacy.

Early 8 GB prototypes hit `28+ tok/s` by compressing GPU `W_down` to **2-bit** and pruning weak CPU tail neurons (`rel_thr = 1.25`). The result? **3.5 / 8** — subtle logic hallucinations and occasional repetition loops.

Controlled ablations isolated all four root causes:

| Defect Identified by Ablation | What It Broke | `v0.3.0` Fix |
| :--- | :--- | :--- |
| **1. 2-bit GPU `W_down` projection** | `W_down` projects SwiGLU activations back into the residual stream; 2-bit quantization noise compounded across 52 layers and triggered token loops even with `0%` CPU pruning. | Upgraded **100% of GPU transformer weights** (`W_q`, `W_o`, `W_gate`, `W_up`, `W_down`) to **3.125-bit `g256` FWHT-128 DP4A** (`14,336` GPU neurons/layer). |
| **2. Aggressive CPU tail pruning (`rel_thr = 1.25`)** | Skipped ~75% of the 5,632 CPU tail neurons, starving specialized syntax/type-checking neurons. | Lowered threshold to **`1.00`** — running the dense tail accurately with zero destructive pruning. |
| **3. Repetition penalty (`1.03`) + low temperature (`0.25`)** | `rep_pen = 1.03` penalized repeated TypeScript/Rust identifiers (`BreakerError`, `probeId`); `temp = 0.25 + min_p = 0.06` collapsed logits into greedy decoding that missed `<|eot|>`. | Set **`rep_pen = 1.00`**, **`temperature = 0.60`**, and Muse-Glimmer's trained `Reasoning strength: 8.` (`Think: OFF`) / `32.` (`Think: ON`). |
| **4. No long-range replay guard** | Multi-thousand-token generations could occasionally replay an earlier file block. | Added a zero-false-positive **`W = 96 / MIN_DIST = 512`** document-replay detector & cleaner in `http_server.hpp`. |

**Verified Quality Jump on Real 8 GB RTX 3070:**
- TypeScript `CircuitBreaker` + 120-step deterministic Jest suite: **`3.5 / 8` → `7.0–7.5 / 8`**
- Hard multi-file Rust `RetryBudget` crate: **`5.5 / 8`**
- Long multi-turn vibe-coding session (`8,752` cached tokens, `Think: ON`): **`26.6 tok/s`** steady, **7.53 GiB VRAM**.

---

## 4. Closing the Speed Gap (`22.0 tok/s` → `27.8–29.1 tok/s`) Without Losing a Single Bit of Precision

Upgrading GPU `W_down` to 3.125-bit and restoring full CPU tail accuracy initially dropped decode speed from `28 tok/s` to **`22.0 tok/s`** (`45.4 ms/tok`). Rather than touching quantization quality, we instrumented every microsecond of the 52-layer decode step:

```text
BEFORE optimization (22.0 tok/s = 45.4 ms/tok):
  GPU attention + 14,336-neuron 3.125-bit MLP : 13.8 ms
  CPU 5,632-neuron 2-bit tail (cold path)     : 29.7 ms  <-- BOTTLENECK
  LM head + Vulkan sync + sampling            :  1.9 ms
```

Three hardware-level fixes cut the CPU tail from `29.7 ms` down to **`22.2 ms`** — with **bit-identical math**:

### Fix A: Eliminating 29% Linux CFS Container Throttling (`src/main.cpp`)
On containerized Linux hosts (cloud VMs, Docker, Kubernetes), `std::thread::hardware_concurrency()` reports physical host cores (e.g., `32`), ignoring `cfs_quota_us / cfs_period_us` (e.g., `15.36` vCPUs). Spawning 16+ spin-waiting threads caused **29% of CFS periods to stall** while waiting on the kernel scheduler.
- Reading `/sys/fs/cgroup/cpu/cpu.cfs_quota_us` (v1) and `cpu.max` (v2) and flooring worker count to **`floor(quota)`** (`15` threads on `15.36` vCPUs) dropped CFS throttled periods to **0**.

### Fix B: Single-Barrier Fused CPU MLP Runner (`src/engine/cpu_mlp_runners.inc`)
Previously, each layer launched 4 separate thread-pool dispatches (FWHT + Q8_1 quantization, Pass-1 `W_gate`, Pass-2 `W_up + W_down`, cross-thread reduction + inverse FWHT).
- Fusing all 4 phases into a **single `pool.run()`** with lightweight spin barriers eliminated `144` barrier wakeups per token and kept worker threads hot (`80,000` spin iterations) across the `0.21 ms` GPU attention window.

### Fix C: L2-Hot 4-Row Sequential AVX2 `s2_quad_axpy_1tok_avx2` (`src/engine/cpu_simd_mlp_kernels.inc`)
Profiling Pass-2 revealed `s2_axpy_flush_l1_avx2` was thrashing **64 separate 4 KB pages** in DTLB when scattering `W_down` accumulations across non-contiguous neuron rows.
- We wrote a bit-exact **4-row sequential AVX2 micro-kernel (`s2_quad_axpy_1tok_avx2`)** that flushes `W_down` immediately off `s2_quad_dot_avx2` while the 4 packed rows are still resident in the same 4 KB page:
  - **0 DTLB misses** during flush
  - **1 `p32` bit-plane load** shared across 4 bit planes
  - **1 `_mm256_cvtph_ps`** per 8 lanes, **4× fewer** `d0` accumulator load/stores
- Result: `p2_up` dropped **`8.20 ms → 4.18 ms`**, `p2_axpy` dropped **`9.69 ms → 7.65 ms`**, total CPU tail dropped **`29.7 ms → 22.2 ms`**.

### Fix D: Overlapped `W_q + W_k + W_v` & `vkGetFenceStatus` Spin-Poll (`src/engine/forward_step.inc`, `src/engine/vk_context.inc`)
Dispatching `W_q`, `W_k`, and `W_v` concurrently in a single Vulkan command submission plus spin-polling `vkGetFenceStatus` trimmed Vulkan synchronization latency down to `1.35 ms` total across all 52 layers.

---

## 5. Verified Benchmark Receipts (`v0.3.0` on 8 GB RTX 3070)

| Measurement | Metric | Hardware / Settings |
| :--- | :--- | :--- |
| **Steady-State Decode (Profiled)** | **29.07 tok/s** | 8 GB RTX 3070 · Pure Vulkan 1.2 · `0% SD` |
| **Web UI End-to-End (`PY_INTERVALS`)** | **27.76 tok/s** | Full SSE HTTP streaming · `temp=0.6` |
| **Web UI End-to-End (`TS_LRU`)** | **27.44 tok/s** | Full SSE HTTP streaming · `temp=0.6` |
| **Multi-Turn Coding (`8,752` Cached Prompt, `Think: ON`)** | **26.6 tok/s** | `1,986` generated tokens · `7.53 GiB` VRAM |
| **Active VRAM (`nvidia-smi`)** | **7.53 GiB (`7775 / 8192 MiB`)** | `417 MiB` spare headroom |
| **Vulkan Validation Layer (`VK_LAYER_KHRONOS_validation`)** | **0 VUID Errors** | Clean `v0.3.0` release binary |
| **Compiler Warnings (`-Wall -Wextra`)** | **0 Warnings** | Linux `g++` (2.2 MB) & Windows `mingw-w64` (3.3 MB) |

---

## 6. Reproduce It Yourself in 30 Seconds

No Python environment, no CUDA toolkit, no Docker image. One static binary under **Apache License 2.0**:

### Linux (`x86_64`)
```bash
curl -fL https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-linux-x86_64 -o orochi
chmod +x orochi
./orochi run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

### Windows (`x64` PowerShell)
```powershell
Invoke-WebRequest -Uri https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-windows-x86_64.exe -OutFile orochi.exe
.\orochi.exe run .\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

### Or Build From Source (~10 Seconds)
```bash
git clone https://github.com/1picassoai/orochi.git
cd orochi
make -j$(nproc)
./build/orochi probe
```

Then open **`http://127.0.0.1:8080`** for the built-in Web Chat UI, or point **Cline / Roo Code / Cursor / Aider** at **`http://127.0.0.1:8080/v1`**.

---

*Licensed under [Apache-2.0](https://github.com/1picassoai/orochi/blob/main/LICENSE). Source code & all 30+ GLSL Vulkan 1.2 compute shaders are in [`1picassoai/orochi`](https://github.com/1picassoai/orochi).*
