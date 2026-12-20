# Rusting Strata GUI

A native Rust control panel (egui/eframe) for the [RustingStrata](https://github.com/RustingStudio/RustingStrata)
inference engine. For WINDOWS!!

> **Disclaimer - vibecoded:** this entire project was written by Qwen4 (AI) with essentially
> no human review. It works for its author; treat it as experimental and read the code before
> trusting it anywhere that matters.

## Screenshots

| **Server** | **Calibrate / Tuning** |
|---|---|
| ![Server tab](screenshots/server.png) | ![Calibrate / Tuning tab](screenshots/calibrate.png) |

| **Bench** | **Downloads** |
|---|---|
| ![Bench tab](screenshots/bench.png) | ![Downloads tab](screenshots/downloads.png) |

| **Settings** | |
|---|---|
| ![Settings tab](screenshots/settings.png) | |

## Features

- **Server** - model picker (split shards grouped, size and shard count shown), alias field,
  vision projector (mmproj) picker; KV cache as one format or with K/V halves overridden
  independently ("Effective: K = q8 / V = turbo4" summary); sampling presets plus temp / top-k /
  top-p / presence / repeat and force-sampling; MTP speculative decoding (drafts per step +
  head-file picker) and ngram spec-decode types; ctx with the model's trained-context hint,
  backend / GPU / CPU threads, kv-to-RAM offload, prefill chunk, HIP RTC dll override;
  addr / parallel / auto-unload / api key; pretty log and warm-start prompt cache (stale caches
  pruned automatically); Start / Stop / Unload model / Open chat page with a live server log,
  running-server detection, engine version probe and one-click engine update.
- **Calibrate / Tuning** - runs the engine's `calibrate` tuning search (including its `spec`
  search) and the Vulkan pipeline `check`; lists the produced tuning files with size and date;
  opens the tuning folder; per-run ctx / kv / backend / device / cpu-frac / prefill-cpu controls.
- **Bench** - speed test with pp / tg / reps / ctx / backend / GPU plus MTP drafts, kv format,
  chunk, prefill-cpu / cpu-frac and kv-to-RAM for A/B runs; live log and progress bar.
- **Downloads** - search Hugging Face, pick a repo, filter by type and quant, see recommended
  quant sets with VRAM-fit marks (a running server supplies the GPU numbers), resumable
  downloads straight into the models folder.
- **Settings** - engine exe path (auto-found next to the GUI; refuses to point at itself),
  read-only models folder, data / cache homes: every engine launch gets `XDG_DATA_HOME` and
  `XDG_CACHE_HOME`, so tuning files, routing profiles and usage stats land in your folders
  instead of `%LOCALAPPDATA%`. Unsaved-changes indicator with an explicit save.
- **? Help** - built-in help page.
- **General** - dark egui UI on the glow renderer (UI buffers live in RAM, not VRAM),
  auto-restart after a render crash, engine-version gating so flags only newer engines accept
  are never passed to older ones.

## Data folders (why this exists)

The engine writes tuning files, routing profiles and usage stats to
`%LOCALAPPDATA%\rusting_strata` by default. This GUI sets `XDG_DATA_HOME` and `XDG_CACHE_HOME`
on every engine process it launches, so all of that lands in the folders configured in Settings
(default `F:\RustingStrata\data` and `F:\RustingStrata\data\cache`) instead of filling up C:.
The engine checks those variables first on Windows (see `src/main.rs` / `src/expert_cache.rs`
of the engine), so no patching is needed.

Models are only ever *read* from the models folder (default `F:\Strata-data\models`, the shared
library downloaded by regular Strata) and passed via `--models-dir` / `--model`.

## Build

```powershell
cd F:\RustingStrata\strata-gui
# needs the Rust MSVC toolchain + VS 2022 Build Tools (vcvars64)
cargo build --release
# exe: target\release\strata-gui.exe  (copy next to the engine exe to run)
```

## Run

Double-click `strata-gui.exe` (kept next to `rustingstrata-windows-x86_64.exe` in
`F:\RustingStrata\`). The engine exe is found automatically next to it, or set it in Settings.

## Engine flags at a glance

The GUI wraps four engine subcommands: `serve`, `calibrate`, `check` and `bench`. Every flag
they accept, and whether the GUI exposes it. "y (cond.)" means the flag is only passed when the
control holds a non-default value; version-gated flags are only passed to engines new enough to
accept them. The engine's other commands (`chat`, `generate`, `info`, `score`, `stats`,
`perplexity`, `rpc-worker`, `update`, `interface`) are not wrapped - CLI only.

The GUI also sets three environment variables on every engine launch:

| Env var | Control |
|---|---|
| `STRATA_API_KEY` | api key field (Server tab) |
| `STRATA_HIPRTC` | HIP RTC dll path (Server tab) |
| `STRATA_KV_HOST=all` | kv-to-RAM toggle (Server + Bench tabs) |

### serve

| Flag | GUI |
|---|---|
| `--model` | y - model picker |
| `--models-dir` | y - models folder field |
| `--router` | n |
| `--default-model` | n |
| `--addr` | y - Server tab |
| `--open` | n - the GUI has its own "Open chat page" button |
| `--api-key` | *** via `STRATA_API_KEY` env var |
| `--mcp` | n |
| `--api-keys` | n |
| `--usage-log` | n |
| `--max-waiting` | n |
| `--max-per-key` | n |
| `--allowed-hosts` | n |
| `--cors-origin` | n |
| `--no-webui` | n |
| `--max-tokens` | n |
| `--max-body` | n |
| `--parallel` | y (cond.) - only when > 1 |
| `--auto-unload` | y (cond.) - only when > 0 |
| `--alias` | y (cond.) - only when set |
| `--slot-save-path` | n |
| `--pretty` | y - checkbox |
| `--status-interval` | n |
| `--graph` | n |
| `--gpu` | y - toggle |
| `--fast-cpu` | n |
| `--arena` | n |
| `--pin` | n |
| `--prefill-cpu` | n - exposed on Calibrate / Bench only |
| `--cpu-frac` | n - exposed on Calibrate / Bench only |
| `--host-share` | n - CUDA-only flag |
| `--no-fused` | n |
| `--ctx` | y - dropdown with trained-context hint |
| `--chunk` | y (cond.) - unless "auto" |
| `--vram-margin` | n |
| `--mtp` | y - checkbox + drafts/step; head-file picker implies it |
| `--mtp-model` | y - sidecar picker under the models folder |
| `--draft-model` | n |
| `--spec-type` | y (cond.) - dropdown, passed unless "none" |
| `--spec-draft-n-max` | y (cond.) - with spec decoding on |
| `--spec-ngram-size-n` | n |
| `--spec-ngram-size-m` | n |
| `--spec-ngram-min-hits` | n |
| `--lookup-cache-static` | n |
| `--lookup-cache-dynamic` | n |
| `--prompt-cache` | y - "warm start" toggle, cache dir under the cache home |
| `--temp` | y (cond.) - temp / top-k / top-p sent as a group when temp > 0 |
| `--think-temp` | n |
| `--answer-temp` | n |
| `--top-k` | y (cond.) - with the temp group |
| `--top-p` | y (cond.) - with the temp group |
| `--min-p` | n |
| `--presence-penalty` | y (cond.) - only when > 0 |
| `--frequency-penalty` | n |
| `--repeat-penalty` | y (cond.) - only when != 1 |
| `--penalty-last-n` | n |
| `--dry-multiplier` | n |
| `--dry-base` | n |
| `--dry-allowed-length` | n |
| `--seed` | n |
| `--force-sampling` | y - checkbox |
| `--threads` | y (cond.) - only when > 0 |
| `--llama-numerics` | n |
| `--verbose` | n |
| `--fixed-experts` | n |
| `--tail-skip` | n |
| `--ple` | n |
| `--ram-margin` | n |
| `--max-ram` | n |
| `--cache-ram` | n |
| `--lora` | n |
| `--preserve-thinking` | n |
| `--think` | n |
| `--chat-template` | n |
| `--jinja` | y - engine >= 1.8.4 only |
| `--thinking-budget` | n |
| `--reasoning-effort` | n |
| `--kv` | y - unified KV format dropdown (omitted when both halves are overridden) |
| `--k` | y (cond.) - engine >= 1.4.0; passed when K is overridden |
| `--v` | y (cond.) - same for V |
| `--backend` | y - backend dropdown |
| `--device` | n - GPU index goes to calibrate / check only |
| `--split` | n |
| `--rpc` | n |
| `--short` | n |
| `--mmproj` | y - (auto) / (none) / explicit sidecar picker |
| `--preset` | n |

### calibrate

| Flag | GUI |
|---|---|
| `spec` subcommand | y - "spec search" toggle |
| `--model` | y - model picker |
| `--ctx` | y - Calibrate tab ctx field |
| `--kv` | y - Calibrate tab kv dropdown |
| `--backend` | y - shared with check |
| `--device` | y - GPU index field |
| `--threads` | y (cond.) - only when > 0 |
| `--cpu-frac` | y (cond.) - only when set |
| `--prefill-cpu` | y - toggle |
| `--pretty` | n |
| `--status-interval` | n |
| `--graph` | n |
| `--vram-margin` | n |
| `--split` | n |
| `--lora` | n |
| `--k` | n - only the unified `--kv` is passed here |
| `--v` | n |
| `--ple` | n |
| `--cache-ram` | n |
| `--ram-margin` | n |
| `--max-ram` | n |
| `--arena` | n |
| `--pin` | n |
| `--host-share` | n |
| `--mtp-model` | n |
| `--draft-model` | n |
| `--samples` | n |
| `--reps` | n |
| `--warmup` | n |
| `--pp` | n |
| `--tg` | n |
| `--chunk-values` | n |
| `--task` | n |
| `--seed` | n |
| `--dry-run` | n |
| `--timeout` | n |
| `--minutes` | n |
| `--out` | n |
| `--preset` | n |

### bench

| Flag | GUI |
|---|---|
| `--model` | y - model picker |
| `--pp` | y - prompt lengths field |
| `--tg` | y - decode tokens field |
| `--reps` | y - reps field |
| `--ctx` | y - Bench tab ctx dropdown |
| `--backend` | y - backend dropdown |
| `--gpu` | y - toggle |
| `--kv` | y - always passed (default f16) |
| `--chunk` | y (cond.) - unless empty / "auto" |
| `--mtp` | y (cond.) - draft count, or implied by the head-file picker |
| `--mtp-model` | y (cond.) - via the head-file picker |
| `--prefill-cpu` | y - toggle |
| `--cpu-frac` | y (cond.) - only when set |
| `--threads` | y (cond.) - only when > 0 |
| `--json-out` | n |
| `--prompt-file` | n |
| `--pretty` | n |
| `--status-interval` | n |
| `--graph` | n |
| `--fast-cpu` | n |
| `--arena` | n |
| `--pin` | n |
| `--host-share` | n |
| `--no-fused` | n |
| `--vram-margin` | n |
| `--draft-model` | n |
| `--spec-type` | n - spec decoding is a Server-tab feature here |
| `--spec-draft-n-max` | n |
| `--spec-ngram-size-n` | n |
| `--spec-ngram-size-m` | n |
| `--spec-ngram-min-hits` | n |
| `--lookup-cache-static` | n |
| `--lookup-cache-dynamic` | n |
| `--prompt-cache` | n |
| `--temp` | n - bench decodes greedily |
| `--think-temp` | n |
| `--answer-temp` | n |
| `--top-k` | n |
| `--top-p` | n |
| `--min-p` | n |
| `--presence-penalty` | n |
| `--frequency-penalty` | n |
| `--repeat-penalty` | n |
| `--penalty-last-n` | n |
| `--dry-multiplier` | n |
| `--dry-base` | n |
| `--dry-allowed-length` | n |
| `--seed` | n |
| `--force-sampling` | n |
| `--llama-numerics` | n |
| `--verbose` | n |
| `--fixed-experts` | n |
| `--tail-skip` | n |
| `--ple` | n |
| `--ram-margin` | n |
| `--max-ram` | n |
| `--cache-ram` | n |
| `--lora` | n |
| `--preserve-thinking` | n |
| `--think` | n |
| `--chat-template` | n |
| `--jinja` | n |
| `--thinking-budget` | n |
| `--reasoning-effort` | n |
| `--k` | n |
| `--v` | n |
| `--device` | n |
| `--split` | n |
| `--rpc` | n |
| `--short` | n |
| `--mmproj` | n |
| `--preset` | n |

### check

| Flag | GUI |
|---|---|
| `--model` | y - model picker |
| `--backend` | y - shared with calibrate |
| `--device` | y - GPU index field |
| `--preset` | n |