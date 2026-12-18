# OROCHI Models Support

OROCHI is a bare-metal **Pure Vulkan 1.2** runtime (`0% CUDA`, `0% Python`) that loads standard Hugging Face SafeTensors (`config.json` + `tokenizer.json` + BF16/FP16 weights) directly — with **no GGUF conversion** required.

> **Interactive catalog:** [orochi.juvina.ai/models.html](https://orochi.juvina.ai/models.html)
> **164/164 HumanEval audit:** [orochi.juvina.ai/benchmarks.html](https://orochi.juvina.ai/benchmarks.html)

---

## 1. Live-Verified Flagships (8 GB RTX 3070)

| Model | Architecture | Raw Size | Measured Speed | Active VRAM | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Qwen/Qwen3.8-27B` | Full Dense (Hybrid DeltaNet + GQA) | 55.6 GB | **16.77 tok/s** (17.62 peak) | 7.47 GiB | **Live Verified (`v0.2.1`)** — `78.05%` HumanEval |
| `mistralai/Mistral-Small-24B-Instruct-2501` | Full Dense (GQA) | 47.1 GB | **20.94 tok/s** (21.45 peak) | 7.45 GiB | **Silicon Verified (`v0.2.2` rolling out)** |
| `Qwen/Qwen3.5-35B-A3B` | MoE (256 experts, 3B active) | 71.9 GB | **21.35 tok/s** (31.15 peak) | 7.38 GiB | **Live Verified (`v0.2.1`)** — `90.85%` HumanEval |
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B` | Bidirectional Decision Engine | 16.98 GB | **397 ms/dec** (322 ms 4-Q) | 3.92 GiB | **Live Verified (`v0.2.1`)** — `11/11` vs BF16 |

---

## 2. Full Dense Model Catalog (`>= 15–20+ tok/s` Floor on 8 GB GPUs)

### Heavyweight Dense (`22B–32B`, `44–65 GB` raw weights)
Target speed on 8 GB GPUs: **`~15–22+ tok/s`**

| Hugging Face Repo | Family | Raw BF16 | Status |
| :--- | :--- | :---: | :--- |
| `Qwen/Qwen3.8-27B` | Qwen | 55.6 GB | **Live Verified (`v0.2.1`)** — `16.77 tok/s`, `78.05%` HumanEval |
| `mistralai/Mistral-Small-24B-Instruct-2501` | Mistral | 47.1 GB | **Silicon Verified (`v0.2.2`)** — `20.94 tok/s` |
| `google/gemma-4-31B-it` | Gemma 4 | 62.6 GB | **Universal primitives built (`v0.2.2`)** |
| `google/gemma-3-27b-it` | Gemma 3 | 54.8 GB | Drop-in (`v0.2.2`) |
| `mistralai/Devstral-Small-2505` | Mistral | 47.1 GB | Drop-in (`v0.2.2`) |
| `mistralai/Codestral-22B-v0.1` | Mistral | 44.5 GB | Drop-in (`v0.2.2`) |
| `Qwen/Qwen3-32B` | Qwen | 65.5 GB | Drop-in (`v0.2.2`) |
| `Qwen/Qwen2.5-Coder-32B-Instruct` | Qwen | 65.5 GB | Drop-in (`v0.2.2`) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | DeepSeek | 65.5 GB | Drop-in (`v0.2.2`) |
| `allenai/OLMo-2-0325-32B-Instruct` | OLMo 2 | 64.4 GB | Drop-in (`v0.2.2`) |

### Midweight Dense (`12B–14B`, `24–30 GB` raw weights)
Target speed on 8 GB GPUs: **`~30–45+ tok/s`**

| Hugging Face Repo | Family | Raw BF16 | Status |
| :--- | :--- | :---: | :--- |
| `Qwen/Qwen3-14B` | Qwen | 29.5 GB | Drop-in (`v0.2.1+`) |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Qwen | 29.5 GB | Drop-in (`v0.2.1+`) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` | DeepSeek | 29.5 GB | Drop-in (`v0.2.1+`) |
| `mistralai/Mistral-Nemo-Instruct-2407` | Mistral | 24.5 GB | Drop-in (`v0.2.2`) |
| `google/gemma-3-12b-it` | Gemma 3 | 24.4 GB | Drop-in (`v0.2.2`) |

### Everyday Dense (`4B–9B`, `8–18.5 GB` raw weights)
Target speed on 8 GB GPUs: **`~50–90+ tok/s`** (100% GPU-resident)

| Hugging Face Repo | Family | Raw BF16 | Status |
| :--- | :--- | :---: | :--- |
| `meta-llama/Llama-3.1-8B-Instruct` | Llama 3 | 16.1 GB | Drop-in (`v0.2.1+`) |
| `Qwen/Qwen3-8B` | Qwen | 16.4 GB | Drop-in (`v0.2.1+`) |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | Qwen | 15.2 GB | Drop-in (`v0.2.1+`) |
| `google/gemma-2-9b-it` | Gemma 2 | 18.5 GB | Drop-in (`v0.2.2`) |
| `mistralai/Mistral-7B-Instruct-v0.3` | Mistral | 14.5 GB | Drop-in (`v0.2.2`) |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | DeepSeek | 16.1 GB | Drop-in (`v0.2.1+`) |

---

## 3. Universal Architecture Primitives (Auto-Detected from `config.json`)

Instead of hardcoding model names, OROCHI builds execution graphs directly from standard Hugging Face config fields:

- **Attention:** MHA, MQA, GQA (`head_dim` 64 / 128 / 256 / 512), Q/K/V bias, Q/K RMSNorm, V-Norm, shared `k_eq_v`, sliding-window + global mixed layers, Hybrid DeltaNet linear attention.
- **RoPE:** Standard, partial rotary factor, YaRN, and proportional RoPE.
- **MLP & Norms:** SwiGLU & GeGLU activations, standard pre-norm & 4-norm sandwich layouts, residual layer scalars, logit softcapping, tied/untied embeddings.
- **Native C++ Tokenizers (`0% Python`):** Byte-Level BPE (Qwen, Llama 3, Mistral Tekken) and SentencePiece Metaspace + ByteFallback BPE (Gemma 2/3/4), with automatic chat templates (ChatML, Llama 3, `[INST]`, Gemma 4 turns).

---

## 4. Honest Hardware Speed Cutoff

- **8 GB GPUs (RTX 3070 / 4060 / RX 6600 / Intel Arc):** Best for **4B–32B Full Dense** (`>= 15–20+ tok/s`) and up to **72 GB MoE** (`30+ tok/s`).
- **16–24 GB GPUs (RTX 4060 Ti 16 GB / 3090 / 4090 / RX 7900 XTX):** Recommended for **70B Full Dense** (`140 GB`, e.g., `Llama-3.3-70B`, `Qwen2.5-72B`) to maintain interactive speed.
- **Not yet supported:** Vision encoders (multimodal image/audio towers run text-only via the language backbone), non-standard fused QKV layouts requiring custom split shaders (e.g., Phi-4 fused `qkv_proj` — planned).

---

## 5. Quick Run

```bash
# Linux
./orochi run Qwen/Qwen3.8-27B --port 8080

# Windows
orochi.exe run Qwen/Qwen3.8-27B --port 8080

# Gated Hugging Face repositories (Llama / Gemma)
HF_TOKEN=hf_your_token ./orochi run google/gemma-4-31B-it --port 8080
```

Want a specific model verified or tested? Open an issue on [GitHub Issues](https://github.com/1picassoai/orochi/issues) with the Hugging Face repo ID and your `orochi probe` output.
