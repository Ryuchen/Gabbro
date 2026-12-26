<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg">
  <img src="docs/images/icon-rounded-light.svg" width="72" height="72" alt="Gabbro">
</picture>

# Gabbro

Gabbro runs Qwen4-35B-A3B locally on a Mac Studio. It serves one generation at a time, with a browser dashboard and an OpenAI-compatible HTTP API. The two performance questions that guide development are how soon the first token arrives and how quickly the rest follow.

[Quick start](#quick-start) · [Inference engine](#inference-engine) · [Speculative decoding](#speculative-decoding) · [Gabbro vs. oMLX 0.8.9](#gabbro-vs-omlx-089) · [Earlier results](#m1-max-results) · [Validation](#validation) · [Source map](#source-map)

## Gabbro 1.0.0

[Download the macOS ARM64 release](https://github.com/Ryuchen/Gabbro/releases/tag/v1.0.0). The archive includes the native service, dashboard and local benchmark inputs. Supply your own supported weights.

Gabbro now manages its own settings and benchmark data. The dashboard no longer fetches remote presets, imports settings recipes or publishes benchmark results. Existing model files and locally saved settings stay in place. The code benchmarks use CPython 3.13.11. For comparisons made with the previous corpus, see the [archived oMLX 0.8.7 results](https://github.com/Ryuchen/Gabbro/blob/abedcd82/README.md#gabbro-vs-omlx-087).

### Execution

Rattle controls all 40 model layers, prompt processing, speculative verification, sampling, cache recovery and graph replay. [Rattle-Metal](https://github.com/Ryuchen/Rattle-Metal/tree/develop) compiles the execution plans to Darwin ARM64 and generates Metal kernels. The C++20 service owns the API, tensor storage and device resources. The repository includes the generated files, so a normal build needs no Rattle compiler. Inference runs without Python or MLX.

**Start with adaptive Lightning MTP at depth three.** The embedded head supports one to seven proposals. The [example request](#quick-start) uses the cost policy and target sampling. For experiments with external BF16 drafts, DFlash2 verifies up to two four-row segments and DMTP verifies up to eight rows together. See the [earlier external draft comparison](#m1-max-results).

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
    "mtp_sampling": "target",
    "stream": true
  }'
```

Use `http://127.0.0.1:8000/v1` as the client base URL. The [developer launcher](src/gabbro/serve) uses port `18092` by default and accepts different options. See the [native service manual](src/gabbro/README.md).

<details>
<summary>Upgrading from v0.9.1</summary>

Use the `GABBRO_` environment prefix, the `X-Gabbro-Cache` and `X-Gabbro-Cache-Store` request headers, and the provider ID `gabbro`. The dashboard uses separate sessions and browser storage. Export any chats you want to keep before upgrading and sign in again afterwards.

</details>

## Inference engine

### Packed prefill

Start the service with `--max-concurrent-requests 4` to allow four waiting requests. After the queue drains, the first text completion runs on its own, even if several requests arrive together. Once it finishes, the server groups up to four adjacent, compatible requests already waiting for the same model. It never waits to fill a group. Four simultaneous requests typically run as one followed by three. A lone request always runs immediately when the model is free.

The server packs token rows for embedding, residual updates and compatible expert computation. Projections retain the original reduction order. Each sequence has its own PLE history, recurrent state, attention positions, KV cache and draft state. The last prompt token and generation run per request in queue order.

This applies to `/v1/completions` and `/v1/chat/completions` with at least three input tokens and a chunk size up to 2048. Cache hits, vision, adapters and external drafts retain their normal execution paths. In response metrics, `packed_prefill_requests` gives the initial group size and `packed_prefill_tokens` counts shared rows for this request. Both are zero for serial execution.

### Prefill

1. The prefix planner searches RAM and eligible SSD snapshots for reusable state. The current QSA index format uses cache version 8. Earlier snapshots are ignored, so the first matching request rebuilds its prefix.
2. The CPU prefetches rows from memory-mapped PLE tables while the GPU processes the current prompt chunk. Frequently used rows stay in unified memory.
3. The GPU groups tokens by expert for quantized matrix products, then restores token order. Causal attention skips products for tiles entirely beyond the visible prefix. Explicit masks retain their full range. For long prompts, QSA ranks complete four-token blocks, retains the top 512 and handles the unfinished block separately.
4. Gated DeltaNet (GDN) solves eight-row triangular systems and processes the remaining rows separately. Decode continues from the resulting FP32 recurrent state. Prefill and decode use separate execution plans.

### Decode and recovery

The GPU can chain draft predictions and use a vocabulary shortlist for proposals. The target verifies against the full vocabulary. Greedy decoding can combine token selection with quantized output projection. Only the target consumes sampling randomness and updates penalties and thinking budgets.

Rattle schedules graph capture, buffer reuse, dispatch bindings and barriers. Replay requires compatible shapes, KV capacity and attention partitions. The runtime registers model weights with the Metal queue for the lifetime of the loaded model. After the last use of an activation and its views, later commands on the same serial queue can reuse its storage. Command buffers retain the underlying allocation until completion.

During decode the runtime caps the reusable buffer cache at the smaller of 1,280 MiB and the remaining memory budget. Completion or cancellation restores the previous limit. The MoE router selects eight experts and breaks equal FP16 probabilities by expert ID. Rows routed to the same expert can share unpacked weights.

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

## Gabbro vs. oMLX 0.8.9

**With four simultaneous 4,096-token prompts, Gabbro finished the batch in 25.92 seconds and oMLX in 30.52 seconds.** Each request generated one token. Gabbro delivered both the first and last replies earlier in all six rounds.

The test compared [Gabbro `9bc6d208`](https://github.com/Ryuchen/Gabbro/commit/9bc6d20861b43b60d7f01439e3f1047fbadc85e9) on `develop` with the oMLX 0.8.9 app on a 64 GiB M1 Max Mac Studio. Both engines loaded the same `Qwen4-35B-A3B-oQ4e-mtp` weights from a T1000 SSD.

Rates and latencies are medians of 12 measurements per engine after warmup. Each percentage compares Gabbro's rate with oMLX's using unrounded medians. Background builds and a virtual machine shared the Mac during testing.

### Prefill throughput and first reply

The client sent all requests in a batch together and waited for one token per request without streaming. Input throughput is the total prompt token count divided by the time until the last reply, including queueing and HTTP overhead.

| Requests × input tokens | Gabbro tok/s | oMLX tok/s | Change | Gabbro first reply (s) | oMLX first reply (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 256 | 551.18 | 414.65 | +32.9% | 0.51 | 0.73 |
| 1 × 1,024 | 683.45 | 530.31 | +28.9% | 1.50 | 1.93 |
| 2 × 1,024 | 686.42 | 518.26 | +32.4% | 1.50 | 1.97 |
| 4 × 1,024 | 697.19 | 559.72 | +24.6% | 1.55 | 1.95 |
| 8 × 1,024 | 701.76 | 556.01 | +26.2% | 1.55 | 2.00 |
| 4 × 2,048 | 669.45 | 579.28 | +15.6% | 3.13 | 3.53 |
| 8 × 2,048 | 662.58 | 569.54 | +16.3% | 3.19 | 3.53 |
| 4 × 4,096 | 631.99 | 537.25 | +17.6% | 6.70 | 7.61 |

### Streaming completions

Each request generated 33 tokens. Output throughput includes prefill and covers the entire batch. The client measured the time until any stream returned its first nonempty text chunk.

| Requests × input tokens | Gabbro tok/s | oMLX tok/s | Change | Gabbro first text (s) | oMLX first text (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 256 | 26.58 | 28.70 | -7.4% | 0.55 | 0.69 |
| 4 × 1,024 | 14.90 | 11.31 | +31.8% | 1.52 | 1.97 |
| 8 × 1,024 | 14.25 | 11.81 | +20.7% | 1.57 | 1.95 |
| 4 × 2,048 | 8.52 | 6.75 | +26.2% | 3.25 | 3.59 |

With four 256-token prompts, Gabbro returned the first text sooner. The last stream started later, at 4.27 seconds versus 3.36 seconds on oMLX. Each engine led in batch throughput in three of the six rounds.

### Single-request decode

Both engines received 1,024-token prompts. The client divided the remaining 64 or 128 tokens by the time between the first text chunk and the end of the stream. Fixed MTP depth 3 allows up to three proposals in a four-token verification window.

| Prompt | Output tokens | Mode | Gabbro tok/s | oMLX tok/s | Change |
| --- | ---: | --- | ---: | ---: | ---: |
| English | 65 | Serial | 48.36 | 47.75 | +1.3% |
| English | 65 | MTP, fixed depth 3 | 53.54 | 40.56 | +32.0% |
| English | 129 | Serial | 44.65 | 43.10 | +3.6% |
| English | 129 | MTP, fixed depth 3 | 46.88 | 39.87 | +17.6% |
| Python | 129 | Serial | 43.54 | 48.04 | -9.4% |
| Python | 129 | MTP, fixed depth 3 | 51.87 | 39.00 | +33.0% |

All 48 responses in the 65-token English test contained identical text. The 1.3% gap in serial decoding was smaller than the variation between runs. With MTP, Gabbro decoded faster than oMLX in all six rounds. Median request time was 2.74 seconds on Gabbro and 3.59 seconds on oMLX.

On that same prompt, enabling MTP raised Gabbro's median decode rate by 10.7% over its own serial rate. MTP beat serial decoding in four of six rounds. The two engines produced different text on the 129-token tests, so those rows compare speed at equal output lengths only.

<details>
<summary>Test conditions, run-to-run variation and peak memory</summary>

The client sent 1,464 measured requests in 432 batches to `/v1/completions` on macOS 27.3. Only one engine ran at a time. Both used greedy sampling, disabled prefix caching, and allowed up to eight concurrent requests. The prefill and streaming tests used serial decoding. The prompts came from the [English and Python corpora](data/bench_corpora/).

Each engine ran first in three of six paired rounds. After warmup, each service ran the cases in forward and reverse order. Round comparisons use the mean of those two runs. The medians include all timed runs. On the 65-token English test, serial decode ranged from 19.69 to 54.58 tok/s on Gabbro and 31.13 to 55.68 tok/s on oMLX.

Gabbro memory-mapped the PLE tables. oMLX chose between memory mapping and keeping the tables resident based on available memory. The table gives the median peak process footprint in GiB, including warmup. The counts show how many launches used each mode.

| Mode | Gabbro mapped | oMLX mapped | oMLX resident |
| --- | ---: | ---: | ---: |
| Serial | 23.41 (6 runs) | 24.18 (2 runs) | 36.05 (4 runs) |
| MTP, fixed depth 3 | 22.48 (6 runs) | 22.99 (1 run) | 34.89 (5 runs) |

The following medians use only rounds where oMLX kept the tables resident. Each row compares the same rounds for both engines. Background load also varied between rounds, so these comparisons cannot isolate the effect of memory placement.

| Workload | Paired rounds | Gabbro tok/s | oMLX tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Prefill, 4 × 4,096 | 4 | 631.99 | 557.95 | +13.3% |
| English, 65 tokens, serial | 4 | 43.06 | 49.94 | -13.8% |
| English, 65 tokens, MTP depth 3 | 5 | 54.23 | 41.67 | +30.1% |

Each engine led in serial decode in two of those four rounds.

</details>

## Lightning MTP on M1 Max

**Adaptive depth three was fastest in an earlier policy comparison.** The table shows median decode tokens per second for 1,024-token prompts with 65 output tokens. Each follow-up configuration ran three times per prompt after warmup. Fixed depth seven used separate service runs. The other Gabbro policies alternated in one process.

| Greedy decoding | English | Python |
| --- | ---: | ---: |
| Gabbro, fixed 3 | 76.40 | 74.43 |
| **Gabbro, adaptive up to 3** | **79.46** | **78.19** |
| Gabbro, adaptive up to 7 | 69.60 | 69.64 |
| Gabbro, fixed 7 | 47.33 | 41.25 |

On English, seven proposals raised output from 3.05 to 4.27 tokens per round. Verification time per round rose from about 32 to 78 ms.

### Positive-temperature sampling

These runs used three fixed proposals, temperature 0.7, top-k 16, top-p 0.9 and seed 656. Acceptance divides accepted tokens by all proposed tokens, including unused suffixes. Both modes generated 65 tokens per request. They can generate different text from the same seed.

| Input | Sampling | Accepted | Draft time per round | Decode (tok/s) |
| --- | --- | ---: | ---: | ---: |
| English | Target | 72.9% | 6.40 ms | 60.71 |
| English | Rejection | 65.6% | 23.76 ms | 41.70 |
| Python | Target | 45.0% | 5.67 ms | 47.28 |
| Python | Rejection | 53.4% | 24.18 ms | 36.05 |

On Python, rejection sampling improved acceptance by 8.4 percentage points. The extra draft time outweighed that gain. Target sampling remains the default.

## M1 Max results

This earlier oQ4e comparison used a baseline build at `60c15aa0` and the DMTP build at `5efeb4c1`. Each ran on the same Mac Studio with `--ane prompt`, greedy decoding, a 1,024-token chunk size and prefix reuse disabled. The three prompts were an English table of contents, Python source code and a short Chinese question. All 96 measured requests produced identical token IDs for the same prompt.

| Build and policy | Prefill | English | Python | Chinese | Combined decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline MTP 3 | 639.5 | 75.6 | 73.4 | 50.4 | 64.2 |
| **Baseline adaptive MTP** | 632.9 | **78.8** | **75.2** | **59.4** | **70.0** |
| Baseline DFlash2 3 | 652.7 | 48.0 | 45.9 | 33.5 | 41.4 |
| Baseline DFlash2 7 | 657.8 | 46.2 | 45.9 | 31.0 | 39.6 |
| `5efeb4c1` MTP 3 | 637.9 | 75.6 | 73.0 | 50.3 | 64.1 |
| `5efeb4c1` DMTP 3 | 618.1 | 64.0 | 62.2 | 43.8 | 55.0 |
| `5efeb4c1` DMTP 7 | 635.4 | 48.6 | 39.0 | 24.8 | 34.7 |
| `5efeb4c1` adaptive DMTP | 617.4 | 72.3 | 63.5 | 45.0 | 57.9 |

All rates are in tokens per second. Each configuration ran four times per prompt after warmup, reversing the order between batches. Prefill includes the first token and combines the two 1,024-token prompts. Each request generated 65 tokens. Combined decode divides 192 tokens by the sum of the three median times for the remaining 64 tokens per prompt. The Chinese input contained 18 tokens.

**Draft cost matters even when acceptance matches.** On the English prompt, MTP 3 and DMTP 3 each accepted 43 of 61 proposals. DMTP spent 13.90 ms per round drafting versus 6.91 ms for MTP. DMTP 7 raised output from 3.05 to 4.27 tokens per round, but verification rose from 33.60 to 71.09 ms. Across all prompts DMTP 3 decoded 32.9% faster than DFlash2 3 and 14.4% slower than MTP 3.

Wider verification also moved more data. The sum of median system-wide memory reads and writes across the three prompts was 873 GiB for DMTP 3 and 1,236 GiB for DMTP 7. These counters include other activity on the Mac.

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

Gabbro is maintained independently. Parts of the Qwen4 design draw on [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX). See the [research notes in Chinese](README.zh.md) and [project history](HISTORY.md) for earlier experiments and configurations.

[Contributing](docs/CONTRIBUTING.md) · [Apache License 2.0](LICENSE) · [Notices](NOTICE) · [Third-party components](third_party)
