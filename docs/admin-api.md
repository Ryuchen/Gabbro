# Admin API

Gabbro serves Qwen4-35B-A3B with oQ3e or oQ4e weights on the M1 Max. The endpoints below describe the upstream API for reference. See the [native route list](../src/gabbro/routes.csv) for local coverage.

## Authentication

Send the main API key as a Bearer token:

```bash
curl -H "Authorization: Bearer $GABBRO_API_KEY" http://127.0.0.1:8000/admin/api/stats
```

- Only the main API key is accepted. Sub keys are for the inference API (`/v1/*`) and get 401 here. Rejected keys are logged by fingerprint, never in plain text.
- `POST /admin/api/models/{model_id}/load` and `POST /admin/api/models/{model_id}/import-mtplx` also accept sub keys.
- Browsers use a session cookie instead. `POST /admin/api/login` with `{"api_key": "...", "remember": false}` sets `gabbro_session`, valid for up to 12 hours, or 30 days with `"remember": true`. `POST /admin/api/logout` clears it.
- With "Disable all authentication" (`skip_api_key_verification`) enabled and a loopback-only bind, admin requests need no credentials. "Allow inference without API key" (`allow_unauthenticated_inference`) does not affect admin authentication.
- Failed authentication returns 401 with a JSON `detail`. A browser request without credentials (`Accept: text/html`) is redirected to the `/admin` login page instead, except in headless mode, where there is no login page.

## Full route list

`GET /openapi.json` and the Swagger page at `GET /docs` list every route with its query parameters and request body schema. Response bodies are plain JSON objects that the schema does not describe yet; the endpoints below show what they hold.

## Endpoints

### Server and settings

| Endpoint | Description |
|---|---|
| `GET /admin/api/server-info` | Host, port, and server aliases |
| `GET /admin/api/global-settings` | All global settings |
| `GET /admin/api/global-settings/defaults` | Default values for the settings form |
| `POST /admin/api/global-settings` | Partial update with flat fields, for example `{"max_concurrent_requests": 16}`. `runtime_applied` in the response lists the changes that took effect without a restart |
| `POST /admin/api/server/restart` | Restart, only when the server runs under a supervisor (the macOS app or `brew services`) |
| `POST /admin/api/sub-keys`, `DELETE /admin/api/sub-keys` | Create or remove sub keys |

### Status and logs

| Endpoint | Description |
|---|---|
| `GET /admin/api/stats?scope=session\|alltime&model=` | Request and token counters, speeds, cache use, and loaded models |
| `GET /admin/api/activity` | Loaded models and their live activity, cheap enough for frequent polling |
| `POST /admin/api/stats/clear`, `POST /admin/api/stats/clear-alltime` | Reset session or all-time counters |
| `GET /admin/api/usage?range=&model=` | Local usage history, see [usage-analytics.md](usage-analytics.md) |
| `GET /admin/api/logs?lines=&file=` | Tail of the server log |
| `GET /admin/api/device-info` | Chip, GPU cores, and memory |
| `POST /admin/api/ssd-cache/clear`, `POST /admin/api/hot-cache/clear` | Clear the SSD or in-memory KV cache |

Inference endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`) accept an `X-Gabbro-Cache-Store: off` request header. The request still reuses any cached prefix, but its own prompt and output are not stored in the hot or SSD cache, so one-shot calls such as summaries do not evict prefixes that other requests reuse. Other values, or no header, keep the default behavior. Anthropic `cache_control` blocks and HTTP `Cache-Control` headers do not change what the engine stores.

Send `X-Gabbro-Cache: off` on the same endpoints to skip both reading and writing the Gabbro prefix cache for one request. This takes precedence over `X-Gabbro-Cache-Store`. Other requests can still reuse existing prefixes. Only `off` (case-insensitive) changes the behavior. The header does not control separate engine or image caches or guarantee identical output across requests.

### Native Lightning MTP

Set `mtp_depth` (0 disables drafting, 1–7 sets the proposal count), `adaptive_mtp` and `mtp_sampling` (`target` or `rejection`) through global settings, model settings or a completion request. Requests take precedence over model settings, which override global defaults. The `mtp_strategy` option (`cost` or `default`) is available globally and per request. See [speculative decoding](../README.md#speculative-decoding) for the sampling rules.

The native `GET /admin/api/activity` response includes `decode` for the current or most recent generation. Check `active_models.total_active_requests` to distinguish a live request from a completed one. The dashboard divides `accepted` by `drafted` and `decode_tokens` by the sum of `depth_counts`. The first generated token belongs to prefill. Before any round completes, the rates are undefined. The `draft_wall_ms` and `verify_wall_ms` counters accumulate over the request.

### Models

| Endpoint | Description |
|---|---|
| `GET /admin/api/models` | Discovered models with load state, size, and settings |
| `POST /admin/api/models/{model_id}/load`, `.../unload` | Load or unload a model |
| `POST /admin/api/models/{model_id}/requests/{request_id}/abort` | Stop one waiting, prefilling, or generating request and keep the model loaded |
| `POST /admin/api/reload` | Rescan the model directories |
| `PUT /admin/api/models/{model_id}/settings` | Update per-model settings (sampling, context, aliases, acceleration) |
| `POST /admin/api/models/{model_id}/settings/reset` | Reset per-model settings |
| `GET`, `POST /admin/api/models/{model_id}/settings/optimal` | List or apply benchmarked optimal settings |
| `POST /admin/api/models/{model_id}/settings/recipe` | Apply a shared settings recipe |
| `GET /admin/api/models/{model_id}/lora-adapters` | List LoRA adapters in the model folders, each with why it does not fit this model |
| `GET`, `POST /admin/api/models/{model_id}/profiles`, `PUT`, `DELETE .../profiles/{name}`, `POST .../profiles/{name}/apply` | Per-model profiles |
| `GET`, `POST /admin/api/profile-templates`, `PUT`, `DELETE .../{name}` | Global profile templates |

`POST /v1/models/{model_id}/load` and `/unload` do the same as the admin load and unload, and accept the main key or a sub key.

### Downloads and uploads

| Endpoint | Description |
|---|---|
| `GET /admin/api/hf/search?q=&model_format=`, `GET /admin/api/hf/recommended?model_format=` | Search Hugging Face, or list trending and popular repos; `model_format` is `mlx` (default), `gguf` or `all` |
| `GET /admin/api/hf/model-info?repo_id=` | Available checkpoint files and sizes |
| `POST /admin/api/hf/download` | Start a download, `{"repo_id": "mlx-community/..."}`; `"files": [...]` fetches only those repo paths. One download runs per repo |
| `GET /admin/api/hf/tasks` | Download progress |
| `POST /admin/api/hf/cancel/{task_id}`, `POST .../retry/{task_id}`, `DELETE .../task/{task_id}` | Cancel, retry, or remove a task |
| `GET /admin/api/hf/models`, `DELETE /admin/api/hf/models/{model_name}` | List or delete downloaded checkpoints |
| `/admin/api/ms/...` | The same for ModelScope |
| `/admin/api/upload/...` | Upload oQ models to Hugging Face |

### Benchmarks

| Endpoint | Description |
|---|---|
| `POST /admin/api/bench/start`, `GET .../{bench_id}/results`, `POST .../{bench_id}/cancel` | Throughput benchmark; a start while one runs is queued (`"status": "queued"`) |
| `GET /admin/api/bench/active`, `DELETE /admin/api/bench/queue/{queue_id}` | Active run plus waiting queue; remove one queued request by its id |
| `GET /admin/api/bench/{bench_id}/stream` | Server-sent events for the same run |
| `/admin/api/bench/context/...` | Long-context benchmark, same pattern |
| `/admin/api/bench/accuracy/...` | Accuracy benchmark queue |
| `/admin/api/bench/ane-tune/...` | ANE prefill tuning |

## Long-running tasks

Downloads, oQ, uploads, and benchmarks run in the background. The start call returns a task or benchmark ID right away — a throughput start that arrives while one is running returns `{"status": "queued"}` and runs after it; poll the matching `tasks` or `results` endpoint (benchmarks also offer an SSE `stream`), and use `cancel` to stop. The web UI polls downloads every 500 ms and stats every 500 ms while the dashboard is open; scripts rarely need anything that fast.

## Examples

```bash
export GABBRO=http://127.0.0.1:8000
export AUTH="Authorization: Bearer $GABBRO_API_KEY"

# Loaded models and serving stats
curl -s -H "$AUTH" "$GABBRO/admin/api/stats"

# Load a model
curl -s -X POST -H "$AUTH" "$GABBRO/admin/api/models/Qwen4-35B-A3B-oQ3e-mtp/load"

# Change a setting at runtime
curl -s -X POST -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"max_concurrent_requests": 16}' "$GABBRO/admin/api/global-settings"

# Download a model and watch progress
curl -s -X POST -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"repo_id": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"}' "$GABBRO/admin/api/hf/download"
curl -s -H "$AUTH" "$GABBRO/admin/api/hf/tasks"
```
