# Changelog

## v0.13.5 — 2026-12-31

- Explain how to inject the master password at launch and protect process environments, legacy files and backups. Show verified HTTPS for remote engines.
- Documentation and release metadata only. Runtime behavior and governance are unchanged.

## v0.13.4 — 2026-12-29

- Reject empty, null or undecodable JSON reads with an explicit API error. Keep legitimate empty write acknowledgements.
- Route malformed nonempty write responses through the existing uncertain-outcome path.
- Distinguish status-only engine probes from model inventory. Report missing TGI identity and keep absent pressure metrics unknown.

## v0.13.3 — 2026-12-29

- Add bounded `secret set --stdin` input, retain hidden prompts and legacy `--value` compatibility, and warn about command-line exposure on stderr. Reject invalid or conflicting stdin before unlocking the credential store.
- Default current setup examples to TLS certificate verification and clarify encrypted-store scope and legacy plaintext cleanup.
- Clarify current audit persistence boundaries and retain historical verification evidence.

- Add layered PR/push CI, weekly full/compatibility runs, and full release checks with verified wheel artifacts.

## v0.13.2 — 2026-12-27

- Fixed execution failures and unknown outcomes being returned with a successful MCP envelope. Governance completes on the original result before one SDK conversion; the operation executes once.
- Explicit legacy list/text failure carriers preserve JSON shapes while recording truthful error/unknown audit summaries and avoiding false undo records. Ordinary business lists, nested item errors and literal text remain successful.
- Added direct and actual stdio regressions for outcome flags, audit results, a single durable intent, one execution, success boundaries and raw value compatibility. Authorization, durable-intent enforcement, budgets and undo policy are unchanged.

## v0.13.1 — 2026-11-06

- Clarified the searchable display name to identify the supported products. Install IDs and API behavior are unchanged.

## v0.13.0 — 2026-10-30

### Security and observability (BREAKING)
- **BREAKING:** Writes now require a durable audit intent before contacting the upstream platform. If the audit database cannot accept the intent, the write fails closed; a failed final audit update leaves an unresolved `pending` intent.
- Real writes now commit a durable `pending` audit intent before the upstream call. If audit storage is unavailable, the write does not start; a failed final update leaves a visible pending intent and blocks further writes in that process.
- Audit rows retain outcome metadata instead of full business responses. `AIOPS_WORKFLOW_ID` links calls across a workflow; optional `AIOPS_TELEMETRY=1` emits metadata-only JSON events and `AuditEngine.health()` reports audit failures and pending intents.


## v0.12.0 — 2026-10-15

### Fixed
- The MCP server moved from a top-level `mcp_server` package to
  `inference_aiops.mcp_server`. Every AIops tool used to ship its own top-level
  `mcp_server`, so installing two of them into one environment merged the two
  into one package: `inference-aiops-mcp` could start another tool's server, and
  `inference-aiops undo` wrote audit and undo rows into the other tool's home
  directory. Installs through `uvx`, the Claude Code plugin or the OpenClaw
  bundle were isolated and unaffected. The `inference-aiops-mcp` command is
  unchanged; only code that imported `mcp_server` directly must now import
  `inference_aiops.mcp_server`.

## v0.11.0 — 2026-10-15

### Added
- MCP tool annotations derived from each tool's governance `risk_level`, so
  clients can gate approval from `tools/list` alone. `low` tools advertise
  `readOnlyHint: true`; every other tool advertises `readOnlyHint: false` and
  `destructiveHint: true`. The `medium` tier includes deletes and hard
  power-offs, so a tool is never advertised as non-destructive on the strength
  of its tier. `idempotentHint` only repeats an explicit declaration. The exact
  level is published in `_meta` under `io.github.AIops-tools/riskLevel`. These
  are hints for the client; audit and undo are unchanged.

## v0.10.4 — 2026-09-17

### Fixed
- The "confirm before anything disruptive" row promised a CLI double confirmation for
  seven traffic-affecting tools; only `scale_to_zero` has a CLI command. The rest are
  MCP-only, where there is no confirmation step, and the row sat in the table headed "do
  not waste prompt budget on these". Corrected, `scale_replicas_down` added to the list it
  omitted, and the copyable system prompt now asks the model to confirm them itself.
- `diagnose_low_utilization` no longer reports "Idle — no traffic" and recommends
  `scale_to_zero` for an engine whose counters could not be read. `metric_latest`
  correctly returns `None` for an absent metric; `or 0.0` at the call site turned that
  into a measured zero, so an engine exposing no vLLM counters was advised to shut down
  serving capacity. The refusal is scoped to the conclusion whose evidence is missing —
  a known `numRunning > 0` still yields the batching verdict even when the queue depth
  was not reported.
- `diagnose_latency_spike` no longer answers "No dominant bottleneck" when it measured
  nothing. With all three signals absent it says so and states that this is not evidence
  of health; with a partial reading it keeps the verdict and names what was not measured.
- Both now return `unreadableSignals`, and `signalsChecked` reports `null` rather than
  `0.0` for a counter the engine did not expose.

## v0.10.3 — 2026-09-15

### Fixed
- CLI commands that read the engine without calling an MCP tool now write an
  audit row, as every MCP call does: they run through the same `@governed_tool`
  harness, budget and runaway guard included. Before, an operator's CLI reads
  left no trace in `audit.db`, contrary to the documented guarantee that MCP
  and CLI are audited alike. A test fails if any engine command escapes it.

## v0.10.2 — 2026-09-12

### Changed
- **The ClawHub bundle plugin moved from `@aiops-tools/inference-aiops` to
  `@zw008/inference-aiops`**, matching the publisher the skill has always been under.
  ClawHub cannot move a package between scopes — the scope is the publisher
  identity — so this is a republish under the new name; the old name is
  withdrawn. Install with:
  `openclaw plugins install clawhub:@zw008/inference-aiops`. Nothing about the Python
  package, the CLI, the MCP server or the Claude Code plugin changes.

## v0.10.1 — 2026-09-12

### Added
- **The OpenClaw install path is documented.** The ClawHub bundle channel went
  live but neither the README nor this skill said how to install from it:
  `openclaw plugins install clawhub:@aiops-tools/inference-aiops`. States the `uvx`
  prerequisite (without it the skill installs but reports `Visible to model:
  no`) and that the MCP server is pinned to this exact release.
- **Where an exported master password lives** is now stated next to the
  instruction to export it: readable by every process the shell starts, and
  kept in shell history.

## v0.10.0 — 2026-09-12

### Added
- **Installable as a Claude Code plugin.** `.claude-plugin/plugin.json` plus a
  root `.mcp.json` make this repo a plugin, so `/plugin install inference-aiops@aiops-tools`
  delivers the skill and registers the MCP server in one step. The server is
  pinned to the exact package version the manifest declares, so an audit row
  stays traceable to the code that produced it. Nothing about the tool itself
  changed — the CLI and the standalone MCP server work exactly as before.
- **Installable from ClawHub as an OpenClaw bundle plugin** (`@aiops-tools/inference-aiops`): one install delivers the skill *and* its MCP
  server, pinned to this exact release. `clawhub.ai/plugins`.

### Fixed
- **The skill was invisible to the model in OpenClaw.** Its metadata
  declared `requires.config` (OpenClaw reads that as config *keys*, not file
  paths, so it can never be satisfied), `requires.env` and `requires.bins`
  naming our own CLI — which a plugin user never has on PATH — plus a
  `primaryEnv` that turned a config path into an API-key prompt. Measured on
  OpenClaw 2026.6.35: `Visible to model: no`. It now requires
  `anyBins: [inference-aiops, uvx]` — either one suffices — with every variable kept
  in `optional.env` (still declared, no longer a load gate), which the same
  command reports as `Visible to model: yes`.
## v0.9.0 — 2026-08-10

### Fixed
- **An undetermined outcome no longer exits as a plain failure.** A write whose response was lost carries *both* `error` and `outcomeUnknown`, and the harness deliberately judges unknown first when writing the audit row — the change may have taken effect, so a blind retry could apply it twice. The CLI guard judged `error` first, so the audit said "may have taken effect" while the exit status told a script it had not happened. The two layers now agree (exit 2, not 1), and a test pins the ordering so it cannot silently flip back.
- **The CLI reported a refused or failed governed write as a success.** 3 write call sites printed the governed twin's payload and exited **0** whatever it said — and `@tool_errors` flattens every refusal, guard rejection and upstream failure into `{"error": ...}` rather than raising, so nothing downstream of a `&&` chain or a CI step could tell a blocked write from a landed one. The dry-run path already exited non-zero, which made the asymmetry worse: the preview was stricter than the write it previews. Results now route through a `checked()` helper — exit 1 on an error payload, exit 2 on an undetermined outcome, unchanged on success. This defect class had been fixed repo-by-repo several times and kept coming back; an audit across the whole line found it live in **18 of the 24 tools at once (87 call sites)**, so each tool now carries an invariant test that fails if any future CLI command prints a governed result without checking it.

## v0.8.0 — 2026-08-03

### Fixed
- **`undo apply` replays against the target the original write ran on.** It dispatched the inverse against whatever target the *caller* named — in practice the config's first entry — while the write's own target sat unused in the undo record. On a multi-target config the inverse therefore ran against the wrong host; it only looks harmless because the resource usually is not there, but two hosts holding the same name and the inverse **succeeds on the wrong one, silently**. An explicitly named target still wins. Line-wide: all 24 copies had the identical defect. Caught live in container-host-aiops, where a stop recorded against a Podman target replayed against a Portainer one.

## v0.7.0 — 2026-08-02

### Changed (BREAKING)
- **Requires MCP SDK 2.0** (`mcp[cli]>=2.0,<3.0`). `mcp.server.fastmcp` no longer exists in 2.0; the server is now built with `MCPServer` and reports its package version in the stdio handshake.
- **`model_deploy` no longer takes `num_replicas`.** Ray derives replica counts from the application's own config, and the deployment names needed to set them are only known once the app materialises — use `serve scale` afterwards.
- **`drain_replica`, `restart_replica` and `update_routing_policy` now refuse with a teaching error** instead of calling endpoints that do not exist. Ray Serve's REST control plane has no per-replica or routing-policy surface; per-replica draining is a Python-API capability only. Scaling a deployment down lets the controller drain surplus replicas gracefully.

### Fixed
- **`undo apply` works from the CLI.** Every write tool is imported lazily inside its own CLI command, so a CLI-driven undo ran in a process where the inverse tool was never registered and failed with "inverse tool is not registered" — for every write tool. Only the MCP entry point, which imports the whole server, worked. Found while live-verifying against a real cluster.
- **An undetermined outcome is audited `unknown`, not `ok`.** The harness only classified a result as undetermined when the payload *also* carried an `error` key, so a write that looked successful but had not been confirmed was recorded as a success.
- **The entire Ray Serve control plane called endpoints Ray has never had.** Live-verified against Ray 2.56.1: the REST control plane is **declarative** — the only mutating endpoint is `PUT /api/serve/applications/` with the whole `ServeDeploySchema`. The per-deployment and per-replica paths this tool used 404 on every real cluster, so scale, scale-to-zero, autoscale, deploy, undeploy, redeploy, drain, restart and routing **could never have worked**. All rebuilt on the real API: fetch every app config, patch the target, PUT the whole set.
- A single-app change is now **refused** when another app was deployed imperatively (`serve.run`) rather than from a Serve config, because the whole-schema PUT would silently delete that bystander.
- `get_cluster_resources` read fields that no longer exist and returned all-null on every live cluster; it now reads `clusterStatus.loadMetricsReport.usageByNode`. A resource no node reports yields `null`, not a fabricated `0`.
- `get_gpu_utilization` used `/api/nodes`, which 404s; the route is `/nodes`.


## v0.6.0 — 2026-07-21

### Changed (BREAKING)
- **Removed the authorization layer** — read-only mode, the approver gate, and rules.yaml deny are gone. The skill no longer decides read vs write; that is the agent's judgement or the connecting account's permissions. `<PREFIX>_READ_ONLY` now has no effect (a startup warning is logged); `<PREFIX>_AUDIT_APPROVED_BY`/`_RATIONALE` are optional audit annotations.
- The retained guarantee is **unbypassable audit over MCP and CLI alike** — no unaudited entry point. Harness = audit + runaway safety guard + undo + sanitize; `risk_level` is a descriptive audit label, not a gate.

See RELEASE_NOTES.md for tool-specific changes.


## v0.5.0 — 2026-07-20

### Fixed
- **BREAKING: `hot_swap_model` is removed.** It POSTed to `/v1/hot_swap`, **an endpoint vLLM has never had.** The docstring named vLLM Sleep Mode, so the path appears to have been invented for it — and Sleep Mode suspends the same model rather than swapping base models, so the advertised capability does not exist on the platform at all.
- **Replaced by the real thing:** `model_sleep`, `model_wake` and `model_is_sleeping`, on vLLM's actual `/sleep`, `/wake_up` and `/is_sleeping`.
- Harness: a write whose response is lost is audited `status=unknown`, not `error` — it may have taken effect. Undo tokens gain `effectVerified` (undo.db migrated in place).
- Harness: a dry-run no longer records an undo token, and no longer requires a named approver. Guards now run on the preview path.
- Truncated strings end in an ellipsis instead of being cut silently; error messages are capped at 800 chars, not 300.

See RELEASE_NOTES.md for the full detail.

## v0.3.0 — 2026-07-17

### Added
- **New:** SGLang + TGI serving-engine platforms.
- **Undo executor**: `undo list` / `undo apply <id>` (CLI + MCP) — apply a recorded replayable inverse; the dispatched inverse is re-gated by its own risk tier; single-use, dry-run, double-confirm, both wrapper + inverse audited.

## v0.7.0 — 2026-08-02

### Added
- **SGLang and TGI serving engines** alongside vLLM + Ray. A target now declares an
  `engine` (`vllm` / `sglang` / `tgi`); `init` prompts for it, and `doctor` probes the
  right surface (vLLM: Ray + vLLM; SGLang/TGI: engine health + running-model inventory).
- **5 engine-agnostic MCP reads** (now 35 tools, 21 read / 14 write): `engine_health`,
  `engine_inventory`, `engine_request_metrics`, `engine_queue_depth`, and
  `diagnose_engine_latency` — each reads the target engine's own health path,
  running-model identity, and Prometheus `/metrics` (vLLM `vllm:*`, SGLang `sglang:*`,
  TGI `tgi_*`); signals an engine does not expose degrade to `null`.
- **Engine registry** (`inference_aiops.engines`) mapping each engine's paths + metric
  names; config accepts `engine` + `engine_port` (default ports vLLM 8000 / SGLang 30000
  / TGI 8080), validating the engine name at load.

### Changed
- The Ray-shaped write ops (scale / drain / autoscale / deploy / redeploy / routing /
  job-cancel / replica-restart) now raise `EngineCapabilityError` — a teaching error —
  when targeted at a single-process SGLang/TGI engine that has no control plane.

## v0.2.1 — 2026-07-16

### Fixed
- **`secrets.enc` now follows `INFERENCE_AIOPS_HOME`** (secretstore hardcoded the real
  home directory; config/audit/undo already relocated — found in live verification).
- **Audit fidelity**: failures sanitized into `{"error": ...}` results by the MCP error
  layer are now audited as `status=error` (they previously read as `ok`, hiding failed
  attempts from exception reports), and no undo is recorded for a call that failed.

### Tests
- `doctor` and the `init` wizard are now fully covered (previously ~10–20%); plus a
  regression test for the sanitized-failure audit status.

## v0.2.0 — 2026-07-13

Security-hardening release from a line-wide code review.

### Changed (behavior)
- **Secure by default**: with no `rules.yaml`, high/critical operations now require a
  named approver (`INFERENCE_AUDIT_APPROVED_BY`). A fresh install no longer allows
  destructive writes unattended; `init` seeds a starter `rules.yaml` you can edit,
  and an operator-authored rules file is honoured as-is.
- `__version__` is now single-sourced from package metadata (the previous release
  self-reported a stale version string).
- Sanitize docs no longer overstate scope: it strips control/format characters and
  truncates; semantic prompt-injection resistance must come from the consuming agent.

### Fixed
- Agent-supplied ids are percent-encoded in vLLM/Ray REST URL paths (path-traversal hardening).

### Tests
- Governance persistence is now tested against REAL `audit.db`/`undo.db` files
  (write → audit row + inverse undo row with captured prior state).
- The CLI confirmed-write path (dry-run / double-confirm / governed execution) is
  covered end-to-end.
- `pytest-cov` added to the dev dependencies.

## v0.1.1

- Fix: `INFERENCE_AIOPS_HOME` now also relocates `config.yaml` (was hardcoded to `~/.inference-aiops`).
- Fix: **CLI writes are now audited + undo-recorded** via the governance path — previously only the MCP tools recorded audit/undo; CLI `manage`/`remediate`/etc. writes now go through the same `@governed_tool` layer (they keep their dry-run + double-confirm). CLI write output is now the governed JSON result. No API/tool changes.


All notable changes to inference-aiops are documented here. This project adheres
to [Semantic Versioning](https://semver.org/).

## [0.1.0] — preview

Initial preview release: governed AI-ops for GPU inference clusters (vLLM + Ray
Serve / Ray Jobs) with a bundled governance harness. **Mock-validated only — not
yet verified against a live cluster.**

### Added

- **30 MCP tools** (16 read, 14 write), every one wrapped with the bundled
  `@governed_tool` harness (audit, policy, token/runaway budget, undo,
  risk-tiers):
  - **Metrics & RCA** — `request_metrics` (TTFT/TPOT/e2e latency + token
    totals), `queue_depth` (running vs waiting backpressure), `kv_cache_stats`
    (KV utilisation, prefix-cache hit rate, preemptions), and the flagship
    correlators `diagnose_latency_spike` and `diagnose_low_utilization` (fold
    queue depth + KV-cache pressure + prefix-cache locality into a ranked cause
    plus the specific knob to turn).
  - **Ray Serve** — reads `serve_deployment_list`, `deployment_status`,
    `replica_list`, `autoscale_config_get`; writes `scale_replicas_up` (med,
    undo), `scale_replicas_down` (high, dry-run, undo), `scale_to_zero` (high,
    dry-run, undo), `autoscale_config_update` (med, undo), `drain_replica`
    (high, dry-run, graceful — finishes in-flight requests).
  - **Models / vLLM** — `model_list`, `model_info` (read); `lora_load` (med),
    `lora_unload` (high, dry-run), `model_hot_swap` (high, dry-run — Sleep-Mode
    base swap, captures the prior model).
  - **Ray cluster / jobs / GPU** — `ray_cluster_resources` (CPU/GPU alloc),
    `ray_dashboard_status`, `ray_job_list`, `gpu_utilization` (per-node) as
    reads; `ray_job_cancel` (med) and `replica_restart` (high, dry-run) as writes.
  - **Deploy lifecycle** — `model_deploy` (med), `model_undeploy` (high,
    dry-run), `deployment_redeploy` (high, dry-run), `routing_policy_update`
    (med, undo — prefix-aware / session-affinity routing to fix cache locality).
  - **Cost** — `cost_per_token` (deterministic $/1M tokens from throughput ×
    GPU $/hr).
- **Prometheus-native metrics** — parses vLLM's `/metrics` endpoint directly; no
  Prometheus server required.
- **Optional encrypted secret store** — a bearer token is optional (many stacks
  run open); when required it is stored encrypted in
  `~/.inference-aiops/secrets.enc` (Fernet + scrypt), never plaintext on disk.
  Legacy `INFERENCE_<TARGET>_TOKEN` env var honoured as a fallback.
- **CLI** (`inference-aiops`) — `init` wizard, `overview`, `serve`
  (list/status/scale/scale-to-zero), `metrics` (requests/queue/diagnose),
  `secret` management, `mcp`, and a `doctor` that probes the Ray dashboard and
  vLLM independently.
- **Connection layer** over the Ray dashboard (Serve + Jobs) and the vLLM
  services with centralised teaching error translation.

### Known limitations

- Preview / mock-only: validated against mocked vLLM `/metrics`, vLLM OpenAI
  API, and Ray dashboard responses; needs live verification.
- Unverified against real hardware / topology: multi-GPU tensor-parallel /
  pipeline-parallel deployments, real GPU thermal/throttle telemetry, and
  multi-node drain / node-reboot orchestration.
