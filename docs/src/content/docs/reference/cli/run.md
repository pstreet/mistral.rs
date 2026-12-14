---
title: "mistralrs run"
description: "Run model in interactive mode, or one-shot mode with `-i`"
sidebar:
  order: 3
---

<!-- Generated from clap definitions by mistralrs-cli docgen. Do not edit. -->

Run model in interactive mode, or one-shot mode with `-i`

```
mistralrs run [OPTIONS] [MAX_SEQ_LEN_ALIAS] [COMMAND]
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` |  | Hugging Face model ID or local model directory; optional when `-f` names local files |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple). Naming any one shard of a split GGUF expands to all siblings |
| `--mmproj <MMPROJ>` |  | GGUF projector override; auto-selected when unambiguous (semicolon-separated for multiple) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA without preloading an adapter. Supports compatible text and multimodal language models, including GGUF. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Supports compatible text and multimodal language models, including GGUF. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--legacy-lora <SOURCE>` |  | Static LoRA adapter source for GGML or a Phi3 GGUF model |
| `--legacy-lora-order <LEGACY_LORA_ORDER>` |  | Ordering JSON file for a legacy raw GGUF or GGML LoRA adapter |
| `--xlora <XLORA>` |  | X-LoRA adapter model ID |
| `--xlora-order <XLORA_ORDER>` |  | X-LoRA ordering JSON file |
| `--tgt-non-granular-index <TGT_NON_GRANULAR_INDEX>` |  | Target non-granular index for X-LoRA |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA/ROCm, disabled on Metal/CPU (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length (total tokens the KV pool can hold). Overrides the model's native `max_seq_len` from GGUF metadata |
| `<MAX_SEQ_LEN_ALIAS>` |  | Alias for `context_len` — matches the GGUF `max_seq_len` field name |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA/ROCm) |
| `--fit-ctx` | `false` | Shrink-to-fit: when the configured KV pool does not fit post-load memory, cut it (loudly) instead of refusing to load. Off by default |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache quantization type |
| `--pa-k-cache-type <K_CACHE_TYPE>` |  | K cache quantization type override (`cache_type` when unset) |
| `--pa-v-cache-type <V_CACHE_TYPE>` |  | V cache quantization type override (`cache_type` when unset) |
| `--encoder-cache-memory-mb <ENCODER_CACHE_MEMORY_MB>` |  | Maximum logical tensor memory retained by the multimodal encoder cache, in MiB |
| `--max-edge <MAX_EDGE>` |  | Maximum edge length for image resizing (aspect ratio preserved) |
| `--max-num-images <MAX_NUM_IMAGES>` |  | Maximum number of images per request |
| `--max-image-length <MAX_IMAGE_LENGTH>` |  | Maximum image dimension for device mapping |
| `--max-seqs <MAX_SEQS>` | `32` | Maximum concurrent sequences |
| `--max-num-batched-tokens <MAX_NUM_BATCHED_TOKENS>` | `4096` | Maximum tokens processed in one paged-attention scheduler step |
| `--max-prefill-chunk-tokens <MAX_PREFILL_CHUNK_TOKENS>` | `2048` | CUDA prompt-token quantum used while decode is resident and for recurrent prefill batching |
| `--max-decode-steps-before-prefill <MAX_DECODE_STEPS_BEFORE_PREFILL>` | `8` | Maximum decode steps before a waiting prefill batch is admitted |
| `--no-kv-cache` | `false` | Disable KV cache entirely |
| `--prefix-cache-n <PREFIX_CACHE_N>` | `16` | Number of prefix caches to hold (0 to disable) |
| `--prefill-chunk-size <PREFILL_CHUNK_SIZE>` | `0` | Prefill chunk size in tokens for paged attention (0 to use default of 4096) |
| `-c, --chat-template <CHAT_TEMPLATE>` |  | Custom chat template file (.json or .jinja) |
| `-j, --jinja-explicit <JINJA_EXPLICIT>` |  | Explicit JINJA template override |
| `--matformer-config-path <MATFORMER_CONFIG_PATH>` |  | Path to a MatFormer config (CSV/JSON describing available slices). See model card |
| `--matformer-slice-name <MATFORMER_SLICE_NAME>` |  | MatFormer slice to load (must match a slice name in the config file) |
| `--mtp` | `false` | Enable MTP speculative decoding with the head built into the model checkpoint |
| `--mtp-model <MTP_MODEL>` |  | MTP assistant model id or path |
| `--mtp-n-predict <MTP_N_PREDICT>` |  | Fixed MTP draft tokens per step; omit to adapt the depth automatically |
| `--mtp-draft-sampling <MTP_DRAFT_SAMPLING>` | `auto` | MTP draft sampling policy. Auto uses probabilistic DFlash2 drafting when supported. Possible values: `auto`, `greedy`, `probabilistic`. |
| `--mcp-config <MCP_CONFIG>` |  | Path to an MCP client configuration JSON. Also reads `MISTRALRS_MCP_CONFIG_PATH` if unset |
| `--agent` | `false` | Build a local agent: enables web search, Python code execution, and shell execution, runs the agentic tool loop with a per-session temp workdir. Equivalent to passing `--enable-search --enable-code-execution --enable-shell` together |
| `--enable-search` | `false` | Enable web search (requires embedding model) |
| `--search-embedding-model <SEARCH_EMBEDDING_MODEL>` |  | Search embedding model to use. Requires `--enable-search` or `--agent`. Possible values: `embedding-gemma`. |
| `--enable-code-execution` | `false` | Enable Python code execution tool (WARNING: allows arbitrary code execution) |
| `--enable-shell` | `false` | Enable shell execution tool (WARNING: allows arbitrary command execution) |
| `--code-exec-python <CODE_EXEC_PYTHON>` |  | Python interpreter path for code execution. Requires code execution to be on (via `--enable-code-execution` or `--agent`). Defaults to `python3` |
| `--code-exec-timeout <CODE_EXEC_TIMEOUT>` |  | Code execution timeout in seconds (default: 60). Requires code execution to be on |
| `--code-exec-workdir <CODE_EXEC_WORKDIR>` |  | Working directory for code execution. Defaults to a temp dir; use "." for cwd. Requires code execution to be on |
| `--shell-path <SHELL_PATH>` |  | Shell executable path. Requires shell execution to be on. Defaults to /bin/sh |
| `--shell-timeout <SHELL_TIMEOUT>` |  | Shell execution timeout in seconds (default: 600). Requires shell execution to be on |
| `--shell-workdir <SHELL_WORKDIR>` |  | Root directory for per-session shell working directories. Defaults to temp dirs |
| `--skills-dir <SKILLS_DIR>` |  | Directory for uploaded OpenAI-compatible Skills. Defaults to the system temp directory |
| `--agent-permission <PERMISSION>` | `auto` | Agent action permission mode. Possible values: `auto`, `ask`, `deny`. |
| `--sandbox <MODE>` | `auto` | Sandbox mode. Possible values: `auto`, `on`, `off`. |
| `--sandbox-profile <PROFILE>` |  | Sandbox policy profile. Possible values: `restricted`, `developer`. |
| `--sb-max-memory-mb <MEMORY_MB>` |  | Per-session memory cap in MiB (default: 2048) |
| `--sb-max-cpu-secs <CPU_SECS>` |  | Per-session CPU time cap in seconds (default: 600). Raised to at least enabled code/shell timeouts |
| `--sb-max-procs <PROCS>` |  | Per-session process/thread cap (default: 64) |
| `--sandbox-network <NETWORK>` |  | Network access permitted to the sandboxed session. Possible values: `none`, `loopback`, `full`. |
| `--thinking <THINKING>` |  | Control thinking mode for models that support it. Use --thinking or --thinking true to force on, --thinking false to force off. If both reasoning controls are omitted, effort is unspecified and thinking is enabled. Possible values: `true`, `false`. |
| `--reasoning-effort <REASONING_EFFORT>` |  | Set reasoning effort without changing the model's sampling parameters. Values are off, low, medium, high, or xhigh. "none" is an alias for off |
| `-i, --input <INPUT>` |  | One-shot text prompt. When provided, sends a single request and exits instead of entering interactive mode. Combine with --image, --video, or --audio for multimodal requests |
| `--image <IMAGE>` |  | Image URL(s) or file path(s) to include in the request (requires -i). Can be specified multiple times: --image img1.jpg --image img2.png |
| `--video <VIDEO>` |  | Video URL(s) or file path(s) to include in the request (requires -i). Can be specified multiple times: --video vid1.mp4 --video vid2.webm |
| `--audio <AUDIO>` |  | Audio URL(s) or file path(s) to include in the request (requires -i). Can be specified multiple times: --audio audio1.wav --audio audio2.mp3 |
| `--adapter <ADAPTER>` |  | LoRA adapter alias to use for requests. Omit to run the base model |

## mistralrs run auto

Auto-detect model type (recommended)

```
mistralrs run auto [OPTIONS] --model-id <MODEL_ID> [MAX_SEQ_LEN_ALIAS]
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple). Naming any one shard of a split GGUF expands to all siblings |
| `--mmproj <MMPROJ>` |  | GGUF projector override; auto-selected when unambiguous (semicolon-separated for multiple) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA without preloading an adapter. Supports compatible text and multimodal language models, including GGUF. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Supports compatible text and multimodal language models, including GGUF. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--legacy-lora <SOURCE>` |  | Static LoRA adapter source for GGML or a Phi3 GGUF model |
| `--legacy-lora-order <LEGACY_LORA_ORDER>` |  | Ordering JSON file for a legacy raw GGUF or GGML LoRA adapter |
| `--xlora <XLORA>` |  | X-LoRA adapter model ID |
| `--xlora-order <XLORA_ORDER>` |  | X-LoRA ordering JSON file |
| `--tgt-non-granular-index <TGT_NON_GRANULAR_INDEX>` |  | Target non-granular index for X-LoRA |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA/ROCm, disabled on Metal/CPU (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length (total tokens the KV pool can hold). Overrides the model's native `max_seq_len` from GGUF metadata |
| `<MAX_SEQ_LEN_ALIAS>` |  | Alias for `context_len` — matches the GGUF `max_seq_len` field name |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA/ROCm) |
| `--fit-ctx` | `false` | Shrink-to-fit: when the configured KV pool does not fit post-load memory, cut it (loudly) instead of refusing to load. Off by default |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache quantization type |
| `--pa-k-cache-type <K_CACHE_TYPE>` |  | K cache quantization type override (`cache_type` when unset) |
| `--pa-v-cache-type <V_CACHE_TYPE>` |  | V cache quantization type override (`cache_type` when unset) |
| `--encoder-cache-memory-mb <ENCODER_CACHE_MEMORY_MB>` |  | Maximum logical tensor memory retained by the multimodal encoder cache, in MiB |
| `--max-edge <MAX_EDGE>` |  | Maximum edge length for image resizing (aspect ratio preserved) |
| `--max-num-images <MAX_NUM_IMAGES>` |  | Maximum number of images per request |
| `--max-image-length <MAX_IMAGE_LENGTH>` |  | Maximum image dimension for device mapping |

## mistralrs run text

Text generation model with explicit configuration

```
mistralrs run text [OPTIONS] --model-id <MODEL_ID> [MAX_SEQ_LEN_ALIAS]
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple). Naming any one shard of a split GGUF expands to all siblings |
| `--mmproj <MMPROJ>` |  | GGUF projector override; auto-selected when unambiguous (semicolon-separated for multiple) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA without preloading an adapter. Supports compatible text and multimodal language models, including GGUF. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Supports compatible text and multimodal language models, including GGUF. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--legacy-lora <SOURCE>` |  | Static LoRA adapter source for GGML or a Phi3 GGUF model |
| `--legacy-lora-order <LEGACY_LORA_ORDER>` |  | Ordering JSON file for a legacy raw GGUF or GGML LoRA adapter |
| `--xlora <XLORA>` |  | X-LoRA adapter model ID |
| `--xlora-order <XLORA_ORDER>` |  | X-LoRA ordering JSON file |
| `--tgt-non-granular-index <TGT_NON_GRANULAR_INDEX>` |  | Target non-granular index for X-LoRA |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA/ROCm, disabled on Metal/CPU (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length (total tokens the KV pool can hold). Overrides the model's native `max_seq_len` from GGUF metadata |
| `<MAX_SEQ_LEN_ALIAS>` |  | Alias for `context_len` — matches the GGUF `max_seq_len` field name |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA/ROCm) |
| `--fit-ctx` | `false` | Shrink-to-fit: when the configured KV pool does not fit post-load memory, cut it (loudly) instead of refusing to load. Off by default |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache quantization type |
| `--pa-k-cache-type <K_CACHE_TYPE>` |  | K cache quantization type override (`cache_type` when unset) |
| `--pa-v-cache-type <V_CACHE_TYPE>` |  | V cache quantization type override (`cache_type` when unset) |

## mistralrs run multimodal

Multimodal model

```
mistralrs run multimodal [OPTIONS] --model-id <MODEL_ID> [MAX_SEQ_LEN_ALIAS]
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple). Naming any one shard of a split GGUF expands to all siblings |
| `--mmproj <MMPROJ>` |  | GGUF projector override; auto-selected when unambiguous (semicolon-separated for multiple) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA for the language model without preloading an adapter. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA/ROCm, disabled on Metal/CPU (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length (total tokens the KV pool can hold). Overrides the model's native `max_seq_len` from GGUF metadata |
| `<MAX_SEQ_LEN_ALIAS>` |  | Alias for `context_len` — matches the GGUF `max_seq_len` field name |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA/ROCm) |
| `--fit-ctx` | `false` | Shrink-to-fit: when the configured KV pool does not fit post-load memory, cut it (loudly) instead of refusing to load. Off by default |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache quantization type |
| `--pa-k-cache-type <K_CACHE_TYPE>` |  | K cache quantization type override (`cache_type` when unset) |
| `--pa-v-cache-type <V_CACHE_TYPE>` |  | V cache quantization type override (`cache_type` when unset) |
| `--encoder-cache-memory-mb <ENCODER_CACHE_MEMORY_MB>` |  | Maximum logical tensor memory retained by the multimodal encoder cache, in MiB |
| `--max-edge <MAX_EDGE>` |  | Maximum edge length for image resizing (aspect ratio preserved) |
| `--max-num-images <MAX_NUM_IMAGES>` |  | Maximum number of images per request |
| `--max-image-length <MAX_IMAGE_LENGTH>` |  | Maximum image dimension for device mapping |

## mistralrs run diffusion

Image generation model (diffusion)

```
mistralrs run diffusion [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |

## mistralrs run speech

Speech synthesis model

```
mistralrs run speech [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |

## mistralrs run embedding

Embedding model

```
mistralrs run embedding [OPTIONS] --model-id <MODEL_ID> [MAX_SEQ_LEN_ALIAS]
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple). Naming any one shard of a split GGUF expands to all siblings |
| `--mmproj <MMPROJ>` |  | GGUF projector override; auto-selected when unambiguous (semicolon-separated for multiple) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA/ROCm, disabled on Metal/CPU (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length (total tokens the KV pool can hold). Overrides the model's native `max_seq_len` from GGUF metadata |
| `<MAX_SEQ_LEN_ALIAS>` |  | Alias for `context_len` — matches the GGUF `max_seq_len` field name |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA/ROCm) |
| `--fit-ctx` | `false` | Shrink-to-fit: when the configured KV pool does not fit post-load memory, cut it (loudly) instead of refusing to load. Off by default |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache quantization type |
| `--pa-k-cache-type <K_CACHE_TYPE>` |  | K cache quantization type override (`cache_type` when unset) |
| `--pa-v-cache-type <V_CACHE_TYPE>` |  | V cache quantization type override (`cache_type` when unset) |

## mistralrs run reranker

Reranker (cross-encoder) model, loaded from GGUF

```
mistralrs run reranker [OPTIONS] --model-id <MODEL_ID> [MAX_SEQ_LEN_ALIAS]
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple). Naming any one shard of a split GGUF expands to all siblings |
| `--mmproj <MMPROJ>` |  | GGUF projector override; auto-selected when unambiguous (semicolon-separated for multiple) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--cpu` | `false` | Force CPU-only execution |
| `--device <DEVICE>` |  | Explicit device: "cpu", "cuda:<idx>", or "hip:<idx>". Omit to auto-select (native GPU serving this build, else CPU). The API qualifier is the vendor-API choice; the index is per-API |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--cpu-embeddings` | `false` | Keep the token embedding table in RAM (also MISTRALRS_CPU_EMBEDDINGS=1): the layers and the head stay on the GPU, decode graphs stay on. Automatic device mapping turns it on by itself when that is what lets every layer fit (MISTRALRS_CPU_EMBEDDINGS=0 stops it) |
| `--cpu-moe` | `false` | Keep the routed experts of every MoE layer in RAM (also MISTRALRS_CPU_MOE=1): attention, norms, the router and shared experts stay on the GPU; only the hidden states of each MoE block and its top-k routing cross over. On ROCm, batches of at least 384 tokens (MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS, 0 turns it off) copy their routed GGUF experts to the GPU and run them there |
| `--n-cpu-moe <N>` |  | Keep the routed experts of the last N layers in RAM (also MISTRALRS_N_CPU_MOE=N), the first layers keep theirs on the GPU. Automatic device mapping picks the smallest N by itself when that lets every layer fit (MISTRALRS_CPU_MOE=0 stops it) |
| `--moe-hot-cache-mb <MB>` |  | VRAM in MB for a cache of the most-routed experts of the layers whose experts are in RAM (also MISTRALRS_MOE_HOT_CACHE_MB): those run on the GPU from copies of their GGUF blocks (BF16 copies for the types without a GPU MoE kernel), the others on the CPU. GGUF experts only, off by default. The cache is built at the first request, after the KV cache: it takes from the runtime reserve, keep it small |
| `--elastic-hot-cache` | `false` | Resize the expert hot cache at runtime with the VRAM in use on the whole machine, Windows applications included under WSL2 (read from the Windows GPU counters, else hipMemGetInfo): it shrinks, down to empty, when usage nears --vram-ceiling-mb and grows back, up to --moe-hot-cache-mb, once usage has stayed well below it. Decode graphs keep running. ROCm |
| `--vram-ceiling-mb <MB>` |  | VRAM ceiling in MB for --elastic-hot-cache [default: 15050]: the cache shrinks above it minus 200 and grows below it minus 1700 |
| `--no-kv-offload` | `false` | Keep the KV cache in RAM and run attention on the CPU next to it, so every weight can stay on the GPU (llama.cpp -nkvo). Only the query and the attention output cross the bus each layer; PagedAttention and decode graphs are off with it |
| `--cpu-ple` | `false` | Keep the Qwen4-Exp PLE n-gram table in RAM (also MISTRALRS_CPU_PLE=1) instead of copying it to the GPU when it fits: its VRAM goes to the layers and the expert hot cache, and the few rows each step reads are gathered on the host |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA/ROCm, disabled on Metal/CPU (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length (total tokens the KV pool can hold). Overrides the model's native `max_seq_len` from GGUF metadata |
| `<MAX_SEQ_LEN_ALIAS>` |  | Alias for `context_len` — matches the GGUF `max_seq_len` field name |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA/ROCm) |
| `--fit-ctx` | `false` | Shrink-to-fit: when the configured KV pool does not fit post-load memory, cut it (loudly) instead of refusing to load. Off by default |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache quantization type |
| `--pa-k-cache-type <K_CACHE_TYPE>` |  | K cache quantization type override (`cache_type` when unset) |
| `--pa-v-cache-type <V_CACHE_TYPE>` |  | V cache quantization type override (`cache_type` when unset) |

