<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg">
  <img src="docs/images/icon-rounded-light.svg" width="72" height="72" alt="Gabbro">
</picture>

# Gabbro

Gabbro runs Qwen4-35B-A3B locally on a Mac Studio. It serves one generation at a time, with a browser dashboard and an OpenAI-compatible HTTP API. The two performance questions that guide development are how soon the first token arrives and how quickly the rest follow.

[Gabbro vs oMLX](#gabbro-vs-omlx-087) · [Quick start](#quick-start) · [Inference engine](#inference-engine) · [Speculative decoding](#speculative-decoding) · [M1 Max results](#m1-max-results) · [Validation](#validation) · [Source map](#source-map)

## Gabbro vs oMLX 0.8.7

On a 1,024-token English prompt, Gabbro delivered **36.6% higher prefill throughput**, **12.2% faster single-token decoding** and **10.0% faster four-token MTP decoding**. Both engines used the same Qwen4-35B-A3B-oQ4e-mtp weights on an M1 Max with 64 GiB and returned identical text for this prompt in both modes.

| Metric | Gabbro | oMLX 0.8.7 | Gabbro change |
| --- | ---: | ---: | ---: |
| Prefill, serial (tokens/s) | **698.35** | 511.12 | +36.6% |
| Single-token decode (tokens/s) | **63.94** | 57.01 | +12.2% |
| Four-token MTP window (tokens/s) | **75.73** | 68.87 | +10.0% |
| Time to first token, serial (s) | **1.466** | 2.003 | -26.8% |
| Full request, MTP (s) | **2.414** | 2.974 | -18.8% |
| Peak process footprint, MTP (GiB) | **23.44** | 34.81 | -32.7% |

Each row shows the median of five warm requests per engine, with 65 output tokens per request. Higher throughput is better. Lower latency and memory use are better. The test paired [Gabbro `65b84340`](https://github.com/Ryuchen/Gabbro/commit/65b84340fe33684ccb799e29ff76f4c90e9c7568) with the official oMLX 0.8.7 CLI. The [later DMTP comparison](#m1-max-results) used separate Gabbro builds.

<details>
<summary>All six workloads, output checks and measurement method</summary>

Each pair lists **Gabbro / oMLX**. Serial decoding advances one token per step. Both MTP configurations used a fixed depth of three proposals plus one known token. Each round can emit fewer than four tokens.

| Input | Mode | Prefill (tok/s) | Decode (tok/s) | HTTP time (s) | Peak (GiB) | Returned text |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| English 1,024 | Serial | 698.35 / 511.12 | 63.94 / 57.01 | 2.494 / 3.129 | 23.37 / 34.11 | Identical |
| Python 1,024 | Serial | 680.58 / 499.52 | 61.61 / 56.94 | 2.638 / 3.173 | 23.24 / 34.11 | Different |
| English 4,096 | Serial | 674.17 / 516.53 | — | 6.260 / 8.133 | 24.00 / 34.79 | Different |
| English 8,192 | Serial | 670.52 / 494.12 | — | 12.379 / 16.765 | 24.10 / 34.99 | Whitespace only |
| English 1,024 | MTP | 673.60 / 502.67 | 75.73 / 68.87 | 2.414 / 2.974 | 23.44 / 34.81 | Identical |
| Python 1,024 | MTP | 652.45 / 493.21 | 71.67 / 65.54 | 2.493 / 3.063 | 23.44 / 34.81 | Different |

- **Setup.** Both services ran separately on the same 24-core GPU Mac Studio with macOS 27.3 and the same seven weight shards. Each served one non-streaming request at a time through `/v1/completions`, with greedy sampling, repetition penalty 1 and prefix caching disabled. All 60 measured requests had zero cached tokens.
- **Inputs.** Use the first 2,875, 13,722 or 29,324 UTF-8 bytes of [Moby-Dick](data/bench_corpora/novel_en.txt) for the three English lengths and the first 3,730 bytes of [Python source](data/bench_corpora/code_python.txt) for the code prompt. Preserve whitespace. Output checks compare returned text because oMLX did not supply token IDs. Rows with different text measure throughput at equal lengths only.
- **Execution.** Gabbro used memory-mapped PLE tables and the Apple Neural Engine for the MTP prompt projection only. oMLX kept PLE resident and used Lightning MTP for the speculative runs. These choices affect both throughput and footprint. The comparison covers the complete services.
- **Timing.** Two passes reversed engine order. After one warmup per workload in each pass, the first pass contributed three samples and the second contributed two. Prefill includes the first token. Decode counts the remaining 64 tokens over the server-reported generation interval. Longer prompts generated just nine tokens, so their decode rates are omitted. HTTP time covers the full local request and response.
- **Resources.** The client sampled process physical footprint every 50 ms. For the 8,192-token prompt, median time to first token was 12.22 s for Gabbro and 16.58 s for oMLX. Gabbro used more process CPU time on that input (5.15 s vs 0.76 s). The OS page cache was never cleared between runs. Results apply to this machine and workload.

</details>

## Status on develop

Rattle controls all 40 model layers, prompt processing, speculative verification, sampling, cache recovery and graph replay. [Rattle-Metal](https://github.com/Ryuchen/Rattle-Metal/tree/develop) compiles the execution plans to Darwin ARM64 and generates Metal kernels. The C++20 service owns the API, tensor storage and device resources. The repository includes the generated files, so a normal build needs no Rattle compiler. Inference runs without Python or MLX.

**Start with adaptive MTP.** On the tested oQ4e workload it delivered 70.0 decode tokens/s across three prompts. Two optional BF16 drafts are available for experiments. DFlash2 verifies up to two four-row segments. DMTP combines the built-in MTP head with a parallel draft and verifies up to eight rows in one pass. [Measured results](#m1-max-results) include both fixed and adaptive policies.

## Supported configuration

| Component | Requirement |
| --- | --- |
| Host | Mac Studio `Mac13,1`, Apple M1 Max, 8 performance cores, 2 efficiency cores, 24 GPU cores, 64 GiB unified memory |
| Model | `Qwen4-35B-A3B-oQ3e-mtp` or `Qwen4-35B-A3B-oQ4e-mtp` in the original MLX checkpoint layout |
| Model directory | Seven original safetensors shards, `config.json`, `tiktoken.model` and `tokenizer_config.json` |
| Execution | One process with one active model. Concurrency settings control the waiting queue. |

The [host check](src/gabbro/cpp/host.h) runs at build time and startup. It reads the hardware configuration without reading the serial number. A mismatch or an unavailable GPU core count stops execution. The [loader](src/gabbro/cpp/weights.h) checks the actual model layout, including 256 experts with eight active per token, 128 PLE partitions and a 6-bit output projection.

## Quick start

### Build

Install Xcode with the C++ and Metal compilers, Python 3, Node.js with npm, CMake, PCRE2, OpenSSL 3 and yaml-cpp 0.8. Point `METAL_CPP` at the Apple metal-cpp directory containing `Metal/Metal.hpp` and `Foundation/Foundation.hpp`.

```sh
make build METAL_CPP=/path/to/metal-cpp
./gabbro --help
./gabbro serve --help
```

The [build script](src/gabbro/build) keeps dependencies, headers, caches, the dashboard and the executable in `.dev/cpp/`. The first build uses npm for the dashboard and [downloads and verifies json-c](src/gabbro/build-json-c) before compiling it locally. Once the headers are cached, run `make build`. Supply model weights separately.

### Start the service

Pass the parent directory of your model folders. For a checkpoint at `~/Downloads/Qwen4-35B-A3B-oQ4e-mtp/`, run

```sh
./gabbro serve --host 127.0.0.1 --port 8000 --model-dir "$HOME/Downloads"
```

Open the [dashboard](http://127.0.0.1:8000/admin), finish setup and confirm the model ID. You can chat, manage models, inspect resource use and run throughput or accuracy tests there. Press Ctrl-C to stop the foreground process.

The launcher stores settings under `.dev/cpp/home/.gabbro/`. Use `--base-path` for an isolated configuration. Command-line options take precedence over environment variables and saved settings. Some options persist across runs.

### Send a request

Set `GABBRO_KEY` to the key configured in the dashboard. Omit both authorization headers if authentication is disabled. Replace the model ID with one returned by the first command.

```sh
curl -fsS http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $GABBRO_KEY"

curl -fsS -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $GABBRO_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-oQ4e-mtp",
    "messages": [{"role": "user", "content": "How does gabbro form? Answer in two sentences."}],
    "temperature": 0,
    "max_tokens": 128,
    "mtp_depth": 3,
    "adaptive_mtp": true,
    "mtp_strategy": "cost",
    "stream": true
  }'
```

Use `http://127.0.0.1:8000/v1` as the client base URL. See the [route matrix](src/gabbro/routes.csv) for API coverage. The [developer launcher](src/gabbro/serve) uses port `18092` by default and accepts different options. See the [native service manual](src/gabbro/README.md).

<details>
<summary>Upgrading from v0.9.1</summary>

Use the `GABBRO_` environment prefix, the `X-Gabbro-Cache` and `X-Gabbro-Cache-Store` request headers, and the provider ID `gabbro`. The dashboard uses separate sessions and browser storage. Export any chats you want to keep before upgrading and sign in again afterwards.

</details>

## Inference engine

### Prefill

1. The prefix planner searches RAM and eligible SSD snapshots for reusable state. The current QSA index format uses cache version 8. Earlier snapshots are ignored, so the first matching request rebuilds its prefix.
2. The CPU prefetches rows from memory-mapped PLE tables while the GPU processes the current prompt chunk. Frequently used rows stay in unified memory.
3. The GPU groups tokens by expert for quantized matrix products, then restores token order. For long prompts, QSA ranks complete four-token blocks, retains the top 512 and handles the unfinished block separately.
4. Gated DeltaNet (GDN) solves eight-row triangular systems and processes the remaining rows separately. Decode continues from the resulting FP32 recurrent state. Prefill and decode use separate execution plans.

### Decode and recovery

The GPU can chain draft predictions and use a vocabulary shortlist for proposals. The target verifies against the full vocabulary. Greedy decoding can combine token selection with quantized output projection. Only the target consumes sampling randomness and updates penalties and thinking budgets.

Rattle schedules graph capture, buffer reuse, dispatch bindings and barriers. Replay requires compatible shapes, KV capacity and attention partitions. The runtime retains buffers until the GPU finishes reading them. During decode it caps the reusable buffer cache at the smaller of 1,280 MiB and the remaining memory budget. Completion or cancellation restores the previous limit. The MoE router selects eight experts and breaks equal FP16 probabilities by expert ID. Rows routed to the same expert can share unpacked weights.

When a candidate fails verification, the engine keeps the matching prefix and emits the target correction. It restores GDN and PLE history and overwrites rejected KV and QSA entries before reuse. The QSA ring now retains 16 raw rows so an eight-row speculative write leaves enough history to recover a partial block.

### Device placement

The CPU handles requests, tokenization and prefetch. Metal runs the target and verifies candidates. The native launcher's `--ane prompt` mode also uses the Apple Neural Engine for the MTP embedding projection or DFlash2 context and KV projections during prefill. DFlash2 can project confirmed decode rows with `--ane on`. DMTP runs on Metal.

ANE support uses private system interfaces and IOSurface buffers. Gabbro checks the MTP projection against a GPU reference at load time. After an OS update, use `--ane off` to isolate an ANE compilation or accuracy failure. Inspect `ane_calls`, `ane_prompt_rows` and `ane_flash_calls` to check which requests actually used the accelerator.

## Speculative decoding

`mtp_depth` counts proposed tokens. A full verification window also includes the known input token. The remaining output budget and attention partition boundaries can shorten a round.

| Mode | Request fields | Verification |
| --- | --- | --- |
| Serial | `mtp_depth: 0` with external drafts disabled | One target token per step |
| Lightning MTP (native) | `mtp_depth: 1` through `7` | Up to eight rows in one pass. Use `adaptive_mtp: true` and `mtp_strategy: "cost"` to price each depth against serial decoding. |
| DFlash2 | `dflash_enabled: true`, `mtp_depth: 1` through `7` | Up to four rows per segment. A second segment runs only if the first passes and the boundary token matches. |
| DMTP | `dmtp_enabled: true`, `mtp_depth: 2` through `7` (default 7) | MTP proposes the first candidate. A five-layer parallel draft proposes up to six more. The target verifies the entire window together. |

The default depth is three. Set `adaptive_mtp` to `false` for a fixed depth. Adaptive mode budgets attention workspace, logits and draft probabilities against available memory. It restarts timing estimates when the attention partition count or sparse mode changes. The cost policy tracks acceptance conditional on reaching each position and can pause drafting and probe again.

At positive temperatures, `mtp_sampling: "target"` (default) draws from the target alone to retain its seeded sequence. With `"rejection"`, native MTP samples the draft distribution Q and accepts a proposal x with probability min(1, P(x)/Q(x)). On rejection it draws from the normalized positive part of P − Q. This preserves the target distribution, but consumes additional random numbers. A fixed seed can produce different text across modes or schedules. Full draft projections and sampling can cost more than the extra accepted tokens save. Greedy, constrained, lookup and external drafts keep their existing verification rules.

Open the native engine settings in the dashboard to change the global policy and see live acceptance, tokens per round and cumulative draft and verification times. Model settings can override depth, mode and sampling. Response metrics include `mtp_rejection_active`, `depth_counts`, `mtp_hits` and `mtp_trials`.

For an external draft, place the matching BF16 file next to the executable in the indicated subdirectory.

| Checkpoint | Local path after a source build |
| --- | --- |
| [incoai DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | `.dev/cpp/dflash2/model.safetensors` |
| [Piggy12 DMTP](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | `.dev/cpp/dmtp/model.safetensors` |

Enable only one external draft per request. Both disable prefix reuse and reject structured output. DMTP requires text input without adapters and allows at most 262,144 input and output tokens combined. Its first four layers use sliding attention. The last layer retains the full confirmed context, so copying that history adds work as the context grows.

For fixed three-candidate DMTP, add `"dmtp_enabled": true` to the example request, keep `mtp_depth` at 3 and change `adaptive_mtp` to `false`. For adaptive DMTP, set the depth to 7 and enable `adaptive_mtp`. When at least four candidate slots are available, the router samples both paths, compares moving averages of time per emitted token and periodically probes the other path. With three or fewer slots it chooses native MTP. Inspect `dmtp_rounds` and `mtp_rounds` in a non-streaming response to see how often each path proposed candidates.

## M1 Max results

The oQ4e comparison used a baseline build at `60c15aa0` and the DMTP build at `5efeb4c1`. Each ran on the same Mac Studio with `--ane prompt`, greedy decoding, a 1,024-token chunk size and prefix reuse disabled. The three prompts were an English table of contents, Python source code and a short Chinese question. All 96 measured requests produced identical token IDs for the same prompt.

| Build and policy | Prefill | English | Python | Chinese | Combined decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline MTP 3 | 639.5 | 75.6 | 73.4 | 50.4 | 64.2 |
| **Baseline adaptive MTP** | 632.9 | **78.8** | **75.2** | **59.4** | **70.0** |
| Baseline DFlash2 3 | 652.7 | 48.0 | 45.9 | 33.5 | 41.4 |
| Baseline DFlash2 7 | 657.8 | 46.2 | 45.9 | 31.0 | 39.6 |
| Current MTP 3 | 637.9 | 75.6 | 73.0 | 50.3 | 64.1 |
| Current DMTP 3 | 618.1 | 64.0 | 62.2 | 43.8 | 55.0 |
| Current DMTP 7 | 635.4 | 48.6 | 39.0 | 24.8 | 34.7 |
| Current adaptive DMTP | 617.4 | 72.3 | 63.5 | 45.0 | 57.9 |

All rates are in tokens per second. Each configuration ran four times per prompt after warmup, reversing the order between batches. Prefill includes the first token and combines the two 1,024-token prompts. Each request generated 65 tokens. Combined decode divides 192 tokens by the sum of the three median times for the remaining 64 tokens per prompt. The Chinese input contained 18 tokens.

**Draft cost matters even when acceptance matches.** On the English prompt, MTP 3 and DMTP 3 each accepted 43 of 61 proposals. DMTP spent 13.90 ms per round drafting versus 6.91 ms for MTP. DMTP 7 raised output from 3.05 to 4.27 tokens per round, but verification rose from 33.60 to 71.09 ms. Across all prompts DMTP 3 decoded 32.9% faster than DFlash2 3 and 14.4% slower than MTP 3.

Wider verification also moved more data. The sum of median system-wide memory reads and writes across the three prompts was 873 GiB for DMTP 3 and 1,236 GiB for DMTP 7. These counters include other activity on the Mac. The next performance questions are how much weight traffic the eight-row path can share and how much time it spends copying confirmed draft history.

<details>
<summary>Earlier oQ3e measurements at commit 728284a0</summary>

These seven sequential requests used a loaded oQ3e model, greedy decoding, fixed MTP depth 3 and no prefix reuse. All 632 output token IDs matched saved references. The prompts differ, including those with equal lengths. Weights and hot rows could remain resident.

| Input / output tokens | Prefill tok/s | First token (s) | Decode tok/s | Accepted / proposed | Pool peak (GiB) | Process energy (J) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 / 24 | 570.09 | 7.18 | 11.85 | 11 / 35 | 17.84 | 5.16 |
| 512 / 32 | 572.84 | 0.89 | 42.52 | 22 / 24 | 17.50 | 0.39 |
| 1024 / 128 | 653.88 | 1.57 | 40.00 | 81 / 134 | 17.74 | 1.78 |
| 512 / 128 | 616.00 | 0.83 | 59.28 | 90 / 108 | 17.50 | 1.49 |
| 2048 / 64 | 715.95 | 2.86 | 45.79 | 42 / 62 | 17.79 | 1.97 |
| 512 / 128 | 660.83 | 0.77 | 24.81 | 46 / 240 | 17.50 | 2.15 |
| 4096 / 128 | 659.56 | 6.21 | 34.92 | 76 / 151 | 17.84 | 4.31 |

The legacy field `mlx_peak_bytes` reports native tensor pool usage. Process footprint can overlap that figure. Energy uses the process attribution reported by macOS.

</details>

## Validation

Run `make check-fast` for script and dashboard checks. For full regression tests, provide the independent MLX 0.32.5 reference SDK and a supported model.

```sh
make check-all MLX_SDK=/path/to/mlx-sdk MODEL="$HOME/Downloads/Qwen4-35B-A3B-oQ4e-mtp"
```

- `make check MODEL=/path/to/model` covers the CLI, HTTP and HTTPS, authentication, dashboard, cache recovery and real generation. Install the external draft files to include their model-dependent checks.
- `make check-kernels MODEL=/path/to/model` compares native operations and runtime fingerprints with MLX. The oQ4e run matched all 1,526 fingerprint lines. Additional device checks covered all eight rollback lengths, seeded sampling and a 4,096-token input.
- `make verify-engine` regenerates the checked-in code for comparison. It requires the matching Rattle-Metal checkout and exported MIR. See the [integration instructions](https://github.com/Ryuchen/Rattle-Metal/blob/develop/README.md#generate-the-qwen4-layer-plans) and [testing guide](docs/TESTING.md).

The DMTP measurements cover one Mac and one quantization. The maximum context length and end-to-end parity with the upstream CUDA implementation remain untested.

## Source map

| Area | Entry points |
| --- | --- |
| CLI, service and API | [main.cpp](src/gabbro/cpp/main.cpp) · [CLI](src/gabbro/cpp/cli) · [api.h](src/gabbro/cpp/api.h) |
| Inference plans and kernels | [Rattle plans](engine/layers) · [operators](engine/kernels) · [dispatch](engine/dispatch.rt) · [generation](engine/build.py) |
| Model and cache | [weights](src/gabbro/cpp/weights.h) · [session](src/gabbro/cpp/model.h) · [prefix](src/gabbro/cpp/prefix.h) · [QSA](src/gabbro/cpp/qsa.h) |
| Proposals and verification | [decode](src/gabbro/cpp/decode.h) · [MTP](src/gabbro/cpp/proposals.h) · [external drafts](src/gabbro/cpp/dflash.h) · [DMTP routing](engine/layers/dmtp_route.rt) · [verification](src/gabbro/cpp/verify.h) |
| Runtime and accelerators | [tensors](kernels/include/gabbro/tensor.h) · [storage](kernels/include/gabbro/storage.h) · [commands](kernels/include/gabbro/commands.h) · [ANE](kernels/quant_matmul/csrc/ane) |
| Dashboard and evaluation | [Web UI](web) · [datasets](data) · [metrics](src/gabbro/cpp/activity.h) |

## History and license

Gabbro grew out of the native branch of [oMLX](https://github.com/jundot/omlx) and is maintained independently. Parts of the Qwen4 design draw on [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX). See the [research notes in Chinese](README.zh.md) and [project history](HISTORY.md) for earlier experiments and configurations.

[Contributing](docs/CONTRIBUTING.md) · [Apache License 2.0](LICENSE) · [Notices](NOTICE) · [Third-party components](third_party)
