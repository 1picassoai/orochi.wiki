# Running a 30B Dense Model on an 8 GB GPU at 27 tok/s (Pure Vulkan 1.2)

If you try to run a 30B dense `.gguf` (`~15.7 GB`) on an 8 GB card with standard layer offloading, half the layers spill to system RAM and speed drops to ~5–6 tok/s.

With **OROCHI v0.3.0** (Apache-2.0, single 2.2 MB C++17 + Vulkan 1.2 binary, no CUDA, no Python), here is what you actually get on a single **8 GB RTX 3070** running **Meta Muse-Glimmer-1.5 30B**:

- **Speed:** **27–29 tok/s** plain decode (**26.6 tok/s** deep into an 8.8K multi-turn coding chat) — no speculative decoding tricks.
- **VRAM:** **7.53 / 8.00 GiB** (`7775 / 8192 MiB` in `nvidia-smi`), with a **32K context window** resident on GPU (up to 262K with KV-Vault).
- **Quality:** Clean multi-file TypeScript/Jest and Rust coding output — no lobotomized 2-bit loops.

*(Same binary also runs `Qwen3.5-35B-A3B` MoE at **38 tok/s** on an 8 GB card, and works on AMD & NVIDIA Vulkan 1.2 GPUs.)*

---

## How did we achieve it?

**1. Split inside every layer, not between layers**  
Instead of putting 22 full layers on GPU and dumping the other 30 onto slow CPU RAM, OROCHI keeps **all 52 layers on the GPU** and splits only the widest part (the FFN neurons). Out of 19,968 FFN neurons per layer, **14,336 stay in VRAM** and only the remaining **5,632 tail neurons** run on the CPU in parallel.

**2. 3.125-bit GPU weights instead of fragile 2-bit**  
Early tests squeezed more weights into 8 GB using 2-bit `W_down` projections — it was fast, but coding quality fell apart and looped. Rotating weights with Walsh-Hadamard (FWHT-128) and packing **100% of GPU weights (`W_q, W_o, W_gate, W_up, W_down`) at 3.125-bit DP4A** fits everything inside **7.53 GiB** (`5.42 GiB` MLP + `1.55 GiB` attention + `0.33 GiB` GPU LM head + `0.14 GiB` 32K 4-bit KV) while keeping real coding intelligence intact.

**3. Fixing the CPU tail bottleneck (22 → 27+ tok/s)**  
Once GPU weights were upgraded to 3.125-bit, the 5,632-neuron CPU tail became the bottleneck (`29.7 ms/tok`). Three low-level fixes brought it down to `22.2 ms/tok` with bit-identical math:
- Fused all CPU FFN passes into one thread-pool dispatch (eliminating per-layer wakeup overhead).
- Replaced scattered memory writes with an L2-hot 4-row sequential AVX2 kernel (`s2_quad_axpy_1tok_avx2`) so `W_down` flushes inside the same 4 KB page.
- Read Linux cgroup CPU quotas (`cfs_quota_us`) so containers don't oversubscribe threads and stall the scheduler.

---

## Try it on your own GPU (30 seconds)

Download the prebuilt Apache-2.0 binary from **[Releases (`v0.3.0`)](https://github.com/1picassoai/orochi/releases/tag/v0.3.0)** and point it at your `.gguf`:

**Linux (`x86_64`):**
```bash
curl -fL https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-linux-x86_64 -o orochi
chmod +x orochi
./orochi run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

**Windows (PowerShell):**
```powershell
Invoke-WebRequest -Uri https://github.com/1picassoai/orochi/releases/download/v0.3.0/orochi-v0.3.0-windows-x86_64.exe -OutFile orochi.exe
.\orochi.exe run .\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
```

Open **`http://127.0.0.1:8080`** for the built-in chat UI, or point **Cline / Cursor / Aider / Open WebUI** at **`http://127.0.0.1:8080/v1`**.

**Source code & Vulkan shaders:** [github.com/1picassoai/orochi](https://github.com/1picassoai/orochi) (builds from source with `make -j$(nproc)` in ~10 seconds · Apache-2.0).
