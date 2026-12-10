# Rusting Strata GUI

A native Rust control panel (egui/eframe) for the [RustingStrata](https://github.com/RustingStudio/RustingStrata)
inference engine. For WINDOWS!!

> **Disclaimer — vibecoded:** this entire project was written by Qwen4 (AI) with essentially
> no human review. It works for its author; treat it as experimental and read the code before
> trusting it anywhere that matters.

- **Server** tab — pick a GGUF model (split shards are grouped), set ctx / KV format / backend /
  GPU / parallel / address / sampling, then Start/Stop the OpenAI-compatible server with a live log
  and an "open chat page" button.
- **Calibrate** tab — run the engine's `calibrate` (the tuning search that writes the
  `strata-<model>-<backend>.json` tuning file), list the tuning files it produced, run the
  Vulkan pipeline `check`, and open the tuning folder.
- **Bench** tab — run the engine's `bench` speed test with a live log.
- **Settings** tab — engine exe path, models folder, and the data folders. Saved to
  `strata-gui.json` next to the exe.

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
