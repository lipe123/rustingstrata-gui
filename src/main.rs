#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Rusting Strata GUI — a native control panel for the RustingStrata inference engine.
//!
//! Wraps the rustingstrata CLI: pick a GGUF model, start/stop the OpenAI-compatible
//! server, run calibration (tuning) and bench, and keep all engine data (tuning
//! files, routing profiles, usage stats) in the configured data folders instead of
//! %LOCALAPPDATA% by setting XDG_DATA_HOME / XDG_CACHE_HOME on each child process.

use eframe::egui;
use egui_extras::{Column, TableBuilder};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const LOG_CAP: usize = 3000;
const LOG_SHOWN: usize = 500;

/// Bump in Cargo.toml with every release — shown in the title bar so the
/// running build is always identifiable.
const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// ---------------------------------------------------------------- settings

#[derive(PartialEq, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Settings {
    engine_path: String,
    models_dir: String,
    /// Last-used model (full path) — pre-selected on next launch.
    last_model: String,
    /// XDG_DATA_HOME for engine children: usage.json + default models folder root.
    data_home: String,
    /// XDG_CACHE_HOME for engine children: tuning files, routing profiles, calibrate/.
    cache_home: String,
    /// Persistent KV warm start (--prompt-cache): conversation KV survives restarts, model
    /// switches and idle unloads — no multi-minute cold re-prefill after those events.
    /// Stored in <cache_home>\prompt_cache (auto-created); delete the folder to clear it.
    #[serde(default = "default_true")]
    prompt_cache: bool,
    // server defaults
    ctx: u32,
    kv: String,
    /// K cache type override (--k); "(same as KV)" = follow the unified kv setting.
    #[serde(default = "default_kv_same")]
    kv_k: String,
    /// V cache type override (--v); same semantics as kv_k. Engine --k/--v since 1.4.0.
    #[serde(default = "default_kv_same")]
    kv_v: String,
    backend: String,
    gpu: bool,
    parallel: u32,
    /// CPU threads for expert work (engine `--threads`); 0 = engine default
    /// (all logical cores). Lower it to keep cores free for the rest of the PC.
    #[serde(default)]
    threads: u32,
    addr: String,
    alias: String,
    auto_unload: u32,
    api_key: String,
    pretty: bool,
    temp: f32,
    top_k: u32,
    top_p: f32,
    /// Anti-loop sampling — the engine requires temp > 0 for these to apply.
    presence_penalty: f32,
    repeat_penalty: f32,
    force_sampling: bool,
    /// Name of the last-chosen sampling preset ("" = never chosen).
    sampling_preset: String,
    /// MTP speculative decoding via the model's built-in draft head (--mtp).
    #[serde(default)]
    mtp: bool,
    /// Drafts per step for --mtp; 0 = engine default (its calibrated value).
    #[serde(default)]
    mtp_drafts: u32,
    /// Context-lookup speculative decoding (--spec-type): none / suffix / ngram-simple /
    /// ngram-map-k / ngram-map-k4v / ngram-mod / ngram-cache. Empty or "none" = off.
    #[serde(default)]
    spec_type: String,
    /// Max draft tokens verified per step (--spec-draft-n-max); 0 = engine default (16).
    /// Lower it when acceptance is poor — long drafts waste verification steps.
    #[serde(default)]
    spec_draft_n_max: u32,
    /// Prefill chunk size (--chunk): "auto"/empty = engine default; "dynamic" or a token count.
    #[serde(default)]
    chunk: String,
    /// Build prompts with the model's own Jinja chat template (--jinja); needs engine >= 1.8.4.
    #[serde(default)]
    jinja: bool,
    /// CPU share of missing prefill experts (0.0–1.0). None = engine default (adapts).
    #[serde(default)]
    cal_cpu_frac: Option<f64>,
    /// Compute missing experts on CPU during prefill (can change numerics).
    #[serde(default)]
    cal_prefill_cpu: bool,
    /// Keep KV cache in host RAM instead of VRAM (STRATA_KV_HOST=all env var).
    #[serde(default)]
    kv_host: bool,
    /// Full path to a hiprtc*.dll override (STRATA_HIPRTC) for ROCm/TheRock dists
    /// newer than the engine's built-in probe list. Empty = engine default probing.
    #[serde(default)]
    hiprtc_path: String,
    // calibrate defaults
    cal_ctx: u32,
    cal_kv: String,
    cal_backend: String,
    cal_device: String,
    cal_spec: bool,
    // bench defaults
    bench_pp: String,
    bench_tg: u32,
    bench_reps: u32,
    bench_ctx: u32,
    bench_backend: String,
    bench_gpu: bool,
    /// MTP drafts per step for bench runs (--mtp N). None = engine default; Some(0) = force off.
    #[serde(default)]
    bench_mtp: Option<u32>,
    /// KV cache format for bench runs (--kv); empty normalizes to f16 (engine default).
    #[serde(default)]
    bench_kv: String,
    /// Prefill chunk override for bench runs (--chunk); empty/"auto" = engine default.
    #[serde(default)]
    bench_chunk: String,
    /// Compute missing experts on CPU during prefill in bench runs (--prefill-cpu).
    #[serde(default)]
    bench_prefill_cpu: bool,
    /// Fixed CPU share of missing prefill experts for bench (0.0–1.0); None = engine adapts.
    #[serde(default)]
    bench_cpu_frac: Option<f64>,
    // Downloads tab
    dl_query: String,
    dl_repo_sel: String,
    dl_quant: String,
    dl_kind: String,
    dl_family: String,
    // Server-tab sidecar pickers (values are paths relative to models_dir)
    mmproj_file: String,
    mtp_head_file: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            engine_path: String::new(),
            models_dir: r"F:\Strata-data\models".into(),
            last_model: String::new(),
            data_home: r"F:\RustingStrata\data".into(),
            cache_home: r"F:\RustingStrata\data".into(),
        prompt_cache: true,
            ctx: 131072,
            kv: "q8".into(),
            kv_k: KV_SAME.into(),
            kv_v: KV_SAME.into(),
            backend: "vulkan".into(),
            gpu: true,
            parallel: 1,
            threads: 0,
            addr: "127.0.0.1:8080".into(),
            alias: String::new(),
            auto_unload: 0,
            api_key: String::new(),
            pretty: false,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            repeat_penalty: 1.0,
            force_sampling: false,
            sampling_preset: String::new(),
            mtp: false,
            mtp_drafts: 0,
            spec_type: String::new(),
            spec_draft_n_max: 0,
            chunk: String::new(),
            jinja: false,
            cal_cpu_frac: None,
            cal_prefill_cpu: false,
            kv_host: false,
            hiprtc_path: String::new(),
            cal_ctx: 4096,
            cal_kv: "q8".into(),
            cal_backend: "vulkan".into(),
            cal_device: "0".into(),
            cal_spec: false,
            bench_pp: "512,4096".into(),
            bench_tg: 128,
            bench_reps: 3,
            bench_ctx: 8192,
            bench_backend: "vulkan".into(),
            bench_gpu: true,
            bench_mtp: None,
            bench_kv: "f16".into(),
            bench_chunk: String::new(),
            bench_prefill_cpu: false,
            bench_cpu_frac: None,
            dl_query: "Qwen4-35B-A3B".into(),
            dl_repo_sel: String::new(),
            dl_quant: "(all)".into(),
            dl_kind: "(all)".into(),
            dl_family: "Qwen4-35B-A3B".into(),
            mmproj_file: "(auto)".into(),
            mtp_head_file: "(off)".into(),
        }
    }
}

/// Sampling presets for the server tab. Engine note: every repetition penalty
/// requires --temp > 0, and Qwen recommends presence-penalty 1.5 against loops.
const SAMPLING_PRESETS: [&str; 4] = ["custom", "balanced", "coding", "creative writing"];

fn apply_sampling_preset(s: &mut Settings, preset: &str) {
    s.sampling_preset = preset.to_string();
    match preset {
        // Focused and accurate; penalties still strong enough to not loop.
        "coding" => {
            s.temp = 0.2;
            s.top_k = 0;
            s.top_p = 0.8;
            s.presence_penalty = 1.5;
            s.repeat_penalty = 1.05;
            s.force_sampling = true;
        }
        // Hot sampling for variety; lighter penalties so style can flow without
        // sliding into repetition loops.
        "creative writing" => {
            s.temp = 0.9;
            s.top_k = 0;
            s.top_p = 0.95;
            s.presence_penalty = 1.0;
            s.repeat_penalty = 1.0;
            s.force_sampling = true;
        }
        // General purpose — Qwen chat defaults (temp 0.7 + loop fix).
        "balanced" => {
            s.temp = 0.7;
            s.top_k = 0;
            s.top_p = 0.9;
            s.presence_penalty = 1.5;
            s.repeat_penalty = 1.0;
            s.force_sampling = true;
        }
        // "custom" leaves the fields exactly as the user set them.
        _ => {}
    }
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn settings_path() -> PathBuf {
    exe_dir().join("strata-gui.json")
}

/// Anti-recursion guard: skip candidates that are this app's own binary family
/// ("strata-gui*.exe"). Spawning one as an "engine" opens another full GUI
/// window that repeats the same startup probe/update-check — with engine_path
/// pointing at it, that is infinite self-spawning (the 2026-12-14 incident: a
/// corrupted strata-gui.json had engine_path = strata-gui.exe). Such a
/// candidate falls through to the real engine next door instead.
fn is_gui_binary(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.starts_with("strata-gui"))
        .unwrap_or(false)
}

fn resolve_engine(s: &Settings) -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(s.engine_path.trim()),
        exe_dir().join("rustingstrata-windows-x86_64.exe"),
        exe_dir().join("..").join("rustingstrata-windows-x86_64.exe"),
        PathBuf::from(r"F:\RustingStrata\rustingstrata-windows-x86_64.exe"),
    ];
    candidates
        .into_iter()
        .filter(|p| !is_gui_binary(p))
        .find(|p| !p.as_os_str().is_empty() && p.is_file())
}

/// Point the engine's data at the configured folders (it checks these before
/// %LOCALAPPDATA% on Windows) and keep the API key out of the process list.
fn apply_env(cmd: &mut Command, s: &Settings) {
    if !s.data_home.trim().is_empty() {
        cmd.env("XDG_DATA_HOME", s.data_home.trim());
    }
    if !s.cache_home.trim().is_empty() {
        cmd.env("XDG_CACHE_HOME", s.cache_home.trim());
    }
    if !s.api_key.trim().is_empty() {
        cmd.env("STRATA_API_KEY", s.api_key.trim());
    }
    if !s.hiprtc_path.trim().is_empty() {
        cmd.env("STRATA_HIPRTC", s.hiprtc_path.trim());
    }
}

// ---------------------------------------------------------------- models

#[derive(Clone)]
struct ModelEntry {
    name: String,
    path: PathBuf,
    total_bytes: u64,
    shards: usize,
}

impl ModelEntry {
    fn display(&self) -> String {
        let gib = self.total_bytes as f64 / (1u64 << 30) as f64;
        if self.shards > 1 {
            format!("{}  ·  {:.1} GiB · {} shards", self.name, gib, self.shards)
        } else {
            format!("{}  ·  {:.1} GiB", self.name, gib)
        }
    }
}

/// "Qwen4-...-00001-of-00002" -> ("Qwen4-...", 1); plain names -> (name, 0).
fn shard_split(file_name: &str) -> (String, u32) {
    let stem = file_name.rsplit_once('.').map_or(file_name, |(s, _)| s);
    if let Some((head, _tail)) = stem.rsplit_once("-of-") {
        if let Some((prefix, idx_s)) = head.rsplit_once('-') {
            if let Ok(idx) = idx_s.parse::<u32>() {
                return (prefix.to_string(), idx);
            }
        }
    }
    (stem.to_string(), 0)
}

/// Recursively list *.gguf (skipping mmproj projectors, n-gram/MTP/DFlash
/// sidecars and Strata PLE adapter patches), grouping split shards into one
/// entry per model, like the engine's chat page does.
fn scan_models(dir: &Path) -> Vec<ModelEntry> {
    let mut files: Vec<(PathBuf, u64)> = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let ext = p
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if ext != "gguf" {
                continue;
            }
            let lower = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if lower.starts_with("mmproj") {
                continue;
            }
            // Skip sidecar GGUFs that aren't standalone models: n-gram tables
            // (shard-2 material — they belong next to the model renamed as
            // -00002-of-00002.gguf) and MTP/DFlash draft heads.
            if lower.contains("ngram")
                || lower.starts_with("mtp")
                || lower.contains("-mtp-")
                || lower.contains("dflash")
            {
                continue;
            }
            // Skip Strata PLE adapter patches — single-tensor sidecar files the
            // engine can't load as models on their own.
            if gguf_probe(&p).map(|m| m.ple_adapter).unwrap_or(false) {
                continue;
            }
            if let Ok(m) = ent.metadata() {
                files.push((p, m.len()));
            }
        }
    }
    let mut groups: std::collections::BTreeMap<String, (PathBuf, u32, u64, usize)> =
        Default::default();
    for (p, size) in files {
        let fname = p
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let (key, idx) = shard_split(&fname);
        let e = groups.entry(key).or_insert((p.clone(), idx, 0, 0));
        e.2 += size;
        e.3 += 1;
        if idx < e.1 {
            e.0 = p;
            e.1 = idx;
        }
    }
    groups
        .into_iter()
        .map(|(name, (path, _, bytes, shards))| ModelEntry {
            name,
            path,
            total_bytes: bytes,
            shards,
        })
        .collect()
}

/// strata-*.json tuning files in <cache_home>\rusting_strata, newest first.
fn scan_tuning_files(cache_home: &str) -> Vec<(PathBuf, u64, SystemTime)> {
    let dir = Path::new(cache_home.trim()).join("rusting_strata");
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            let is_json = p.extension().map_or(false, |e| e == "json");
            let is_strata = p
                .file_name()
                .map_or(false, |n| n.to_string_lossy().starts_with("strata-"));
            if is_json && is_strata {
                if let Ok(m) = ent.metadata() {
                    out.push((p, m.len(), m.modified().unwrap_or(UNIX_EPOCH)));
                }
            }
        }
    }
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

fn fmt_time(t: &SystemTime) -> String {
    match t.duration_since(UNIX_EPOCH) {
        Ok(d) => {
            let st = UNIX_EPOCH + Duration::from_secs(d.as_secs());
            chrono::DateTime::<chrono::Local>::from(st)
                .format("%Y-%m-%d %H:%M")
                .to_string()
        }
        Err(_) => "?".into(),
    }
}

// ---------------------------------------------------------------- child processes

/// Normalize a configured address into a SocketAddr (0.0.0.0/[::] → loopback,
/// missing port → 8080). None when unparseable.
fn normalize_addr(addr: &str) -> Option<SocketAddr> {
    let mut target = addr.trim().to_string();
    if let Some(rest) = target.strip_prefix("0.0.0.0:") {
        target = format!("127.0.0.1:{rest}");
    } else if let Some(rest) = target.strip_prefix("[::]:") {
        target = format!("127.0.0.1:{rest}");
    }
    if !target.contains(':') {
        target = format!("{target}:8080");
    }
    target.parse::<SocketAddr>().ok()
}

/// Returns true if something is already listening on `addr` (an engine server).
fn is_server_listening(addr: &str) -> bool {
    match normalize_addr(addr) {
        Some(sa) => TcpStream::connect_timeout(&sa, Duration::from_millis(400))
            .ok()
            .is_some(),
        None => false,
    }
}

// ---------------------------------------------------------------- help mode
// Shared via statics so any UI closure can read/toggle them without fighting
// the &mut self.settings borrows inside the tab grids.

/// True while "? Help" mode is on: setting labels become clickable and open
/// the popup with their description.
static HELP_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// (setting name, description) queued by a clicked label; drained into the popup.
static HELP_CLICK: std::sync::Mutex<Option<(String, String)>> = std::sync::Mutex::new(None);

fn help_click_set(name: &str, desc: &str) {
    if let Ok(mut g) = HELP_CLICK.lock() {
        *g = Some((name.to_string(), desc.to_string()));
    }
}

/// A settings label with built-in help-mode support. `desc` is the single
/// source for both the hover tooltip and the help popup. In help mode the
/// label also gets a help cursor and opens the popup when clicked.
fn help_label(ui: &mut egui::Ui, name: &str, desc: &str) {
    let mut r = ui.label(name).on_hover_text(desc);
    if HELP_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        r = r.on_hover_cursor(egui::CursorIcon::Help).interact(egui::Sense::click());
        if r.clicked() {
            help_click_set(name, desc);
        }
    }
}

/// Common context-window sizes offered by the ctx dropdowns.
const CTX_CHOICES: [u64; 9] = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

/// `--kv turbo3` (real 3-bit K/V layout) exists from engine 1.8.1 on; older
/// engines reject the value, so it is only offered when the probed version
/// says so. Unknown/failed version probe = don't offer it.
fn engine_ver_at_least(v: &str, major: u32, minor: u32, patch: u32) -> bool {
    let Some(rest) = v.split_whitespace().nth(1) else { return false };
    let mut parts = rest.split('.').filter_map(|p| p.parse::<u32>().ok());
    match (parts.next(), parts.next(), parts.next()) {
        (Some(a), Some(b), Some(c)) => (a, b, c) >= (major, minor, patch),
        _ => false,
    }
}

fn kv_options(engine_version: &str) -> Vec<&'static str> {
    // Ordered best → worst expected quality (≈ memory footprint descending; a
    // TurboQuant variant sits above the naive q* of equal size — that is the
    // point of TurboQuant). Gating unchanged: turbo3 needs engine 1.8.1+, the
    // wider family 1.8.2+; unknown/failed probe = base list only.
    if engine_ver_at_least(engine_version, 1, 8, 2) {
        return vec![
            "f16", "q8", "turbo4", "q4", "turbo4-3", "turbo4-2", "turbo3", "q2", "turbo3-2", "turbo2",
        ];
    }
    if engine_ver_at_least(engine_version, 1, 8, 1) {
        return vec!["f16", "q8", "q4", "turbo3", "q2"];
    }
    vec!["f16", "q8", "q4", "q2"]
}

/// Sentinel for "no override" in the K/V half dropdowns. Stored literally so a
/// closed combo always shows something meaningful, and configs saved before the
/// fields existed deserialize to it via `default_kv_same` (no phantom unsaved
/// changes on first launch).
const KV_SAME: &str = "(same as KV)";

fn default_kv_same() -> String {
    KV_SAME.to_string()
}

/// Single-half types for --k / --v. The engine takes single types only here —
/// composite K-V names (turbo4-3 & co.) belong to --kv alone. Supported since
/// engine 1.4.0 ("--k/--v to give K and V their own types", release notes).
fn kv_half_options() -> Vec<&'static str> {
    // Best → worst expected quality, same rule as kv_options; single types only.
    let mut v = vec![KV_SAME];
    v.extend(["f16", "q8", "turbo4", "q4", "turbo3", "q2", "turbo2"]);
    v
}

fn default_true() -> bool {
    true
}

/// "131072" -> "128k", "1048576" -> "1M"; anything else stays a plain number.
fn fmt_ctx(n: u64) -> String {
    if n >= 1_048_576 && n % 1_048_576 == 0 {
        format!("{}M", n / 1_048_576)
    } else if n >= 1024 && n % 1024 == 0 {
        format!("{}k", n / 1024)
    } else {
        n.to_string()
    }
}

/// What a GGUF v3 header tells us about a model file.
struct GgufMeta {
    /// `<arch>.context_length` — trained context window, when present.
    context_length: Option<u64>,
    /// True for Strata PLE adapter patches: single-tensor sidecar files that
    /// can't be loaded as models on their own (the model picker skips them).
    ple_adapter: bool,
}

/// Parse a GGUF v3 header with pure std file reads — no server, no subprocess.
/// None when the file isn't a readable v3 GGUF; callers decide how to degrade.
fn gguf_probe(path: &std::path::Path) -> Option<GgufMeta> {
    use std::io::Read;

    fn read_str(f: &mut impl Read) -> Option<String> {
        let mut b = [0u8; 8];
        f.read_exact(&mut b).ok()?;
        let len = u64::from_le_bytes(b);
        if len > 1_000_000 {
            return None; // sanity bound — metadata strings are tiny
        }
        let mut s = vec![0u8; len as usize];
        f.read_exact(&mut s).ok()?;
        String::from_utf8(s).ok()
    }

    fn scalar_size(t: u32) -> Option<usize> {
        match t {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        }
    }

    let mut f = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let mut b4 = [0u8; 4];
    f.read_exact(&mut b4).ok()?;
    if u32::from_le_bytes(b4) != 3 {
        return None; // only the v3 layout is handled
    }
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b8).ok()?;
    let n_tensors = u64::from_le_bytes(b8);
    if n_tensors > 1_000_000 {
        return None; // sanity bound
    }
    f.read_exact(&mut b8).ok()?;
    let n_kv = u64::from_le_bytes(b8);
    if n_kv > 100_000 {
        return None;
    }

    for _ in 0..n_kv {
        let Some(key) = read_str(&mut f) else { return None };
        if key.starts_with("strata.ple.") {
            // PLE adapter patch — not a loadable model; no need to walk further.
            return Some(GgufMeta { context_length: None, ple_adapter: true });
        }
        f.read_exact(&mut b4).ok()?;
        let typ = u32::from_le_bytes(b4);
        match typ {
            8 => {
                // string value — skip it
                let _ = read_str(&mut f)?;
            }
            9 => {
                // array: element type + count, then the elements (metadata arrays are flat)
                f.read_exact(&mut b4).ok()?;
                let etyp = u32::from_le_bytes(b4);
                f.read_exact(&mut b8).ok()?;
                let n = u64::from_le_bytes(b8);
                if n > 10_000_000 {
                    return None;
                }
                match etyp {
                    8 => {
                        for _ in 0..n {
                            let _ = read_str(&mut f)?;
                        }
                    }
                    9 => return None, // nested arrays don't occur where we care
                    other => {
                        let sz = scalar_size(other)? as u64;
                        if sz * n > 64 * 1024 * 1024 {
                            return None;
                        }
                        let mut chunk = vec![0u8; (sz * n) as usize];
                        f.read_exact(&mut chunk).ok()?;
                    }
                }
            }
            4 | 10 => {
                // u32 / u64 — the context_length candidates
                let sz = if typ == 4 { 4 } else { 8 };
                let mut b = vec![0u8; sz];
                f.read_exact(&mut b).ok()?;
                if key.ends_with(".context_length") || key == "context_length" {
                    return Some(GgufMeta {
                        context_length: Some(if typ == 4 {
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
                        } else {
                            let mut a = [0u8; 8];
                            a.copy_from_slice(&b);
                            u64::from_le_bytes(a)
                        }),
                        ple_adapter: false,
                    });
                }
            }
            other => {
                let sz = scalar_size(other)?;
                let mut b = vec![0u8; sz];
                f.read_exact(&mut b).ok()?;
            }
        }
    }
    Some(GgufMeta { context_length: None, ple_adapter: false })
}

/// Trained context length of a model file (None = unknown / not a v3 GGUF).
fn gguf_context_length(path: &std::path::Path) -> Option<u64> {
    gguf_probe(path)?.context_length
}

/// Snapshot of the engine's live state, from GET /api/stats.
#[derive(Clone)]
struct StatsSnap {
    busy: u64,
    loading: bool,
    ctx: u64,
    /// Tokens occupying the context window after the latest request
    /// (prompt + completion of the newest recent[] entry).
    ctx_used: u64,
    model: String,
    uptime_s: u64,
    requests: u64,
    /// Per-request averages from the newest `recent` entry.
    last_decode_tps: f64,
    last_prefill_tps: f64,
    /// Live decode rate from the poller's live_tokens delta (0 when idle).
    live_decode: f64,
    /// Largest single-device VRAM total in bytes (0 = unknown / no server).
    vram_total: u64,
    /// GPU name as the engine reports it ("AMD Radeon RX 9070 XT").
    device: String,
    /// System RAM total in bytes (context for AI advice).
    ram_total: u64,
    /// Completed requests newest-first — one row each in the performance table.
    recent_reqs: Vec<ReqRow>,
}

/// One completed request from the engine's `recent[]` ring (it keeps the last 40).
/// Rates are derived at render time with the same guards as the poller's
/// last-request figures, so a row and the summary above can never disagree.
#[derive(Clone)]
struct ReqRow {
    /// Unix seconds when the request finished.
    at: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    decode_ms: f64,
    prefill_ms: f64,
    /// Speculative-draft acceptance for this request (accepted/proposed %), derived by the
    /// poller from cumulative-counter deltas — None when unknown or nothing was proposed.
    hit_pct: Option<f64>,
}

fn json_u64(v: &serde_json::Value, k: &str) -> u64 {
    v.get(k).and_then(|x| x.as_u64()).unwrap_or(0)
}

/// Minimal HTTP/1.1 GET — enough for the engine's local /api/stats endpoint.
fn http_get_stats(addr: &str) -> Option<serde_json::Value> {
    use std::io::{Read, Write};
    let sa = normalize_addr(addr)?;
    let mut stream = TcpStream::connect_timeout(&sa, Duration::from_millis(300)).ok()?;
    stream.set_read_timeout(Some(Duration::from_millis(800))).ok()?;
    let req = format!("GET /api/stats HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or(raw);
    serde_json::from_str(&body).ok()
}

/// Minimal HTTP/1.1 POST that fires `/api/unload` (engine 1.6.1+) and does NOT
/// wait for the reply: the engine finishes running requests first, which can
/// take a while — the request is queued server-side either way.
fn http_post_unload(addr: &str) -> bool {
    use std::io::Write;
    let Some(sa) = normalize_addr(addr) else { return false };
    let Ok(mut stream) = TcpStream::connect_timeout(&sa, Duration::from_millis(500)) else {
        return false;
    };
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!(
        "POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).is_ok()
}

/// Runs `engine --version`; e.g. "rustingstrata 1.6.0" (empty on failure).
fn fetch_engine_version(engine: &Path) -> String {
    let mut cmd = Command::new(engine);
    cmd.arg("--version");
    #[cfg(windows)]
    {
        // Without CREATE_NO_WINDOW the child gets its own console window — a
        // visible popup flash on every probe (Windows Terminal hosts it on Win11).
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// Background poller thread body: GET /api/stats ~1x/second, send snapshots over
/// `tx`. All socket work lives here so a sick or slow engine can never stall the
/// UI thread — worst case this thread blocks on its own read timeout.
fn stats_poll_loop(addr: Arc<Mutex<String>>, tx: Sender<Option<StatsSnap>>) {
    let mut prev: Option<(Instant, u64)> = None;
    // Per-request draft-hit attribution state. /api/stats exposes only the cumulative
    // (proposed, accepted) drafts pair; serve.rs derives per-request numbers from deltas of
    // those counters around each request — same trick here. Exact while one request runs at a
    // time (parallel=1); with higher parallelism a window's delta is the blended rate of all
    // requests that completed inside it. Keyed by (at, prompt_tokens, completion_tokens).
    let mut hit_by_key: std::collections::HashMap<(u64, u64, u64), f64> = Default::default();
    let mut prev_newest: Option<(u64, u64, u64)> = None;
    let mut base_drafts: Option<(u64, u64)> = None;
    loop {
        let target = addr.lock().map(|a| a.clone()).unwrap_or_default();
        let Some(v) = http_get_stats(&target) else {
            if tx.send(None).is_err() {
                return; // GUI gone — stop polling.
            }
            prev = None;
            thread::sleep(Duration::from_millis(1000));
            continue;
        };
        let busy = json_u64(&v, "busy");
        let live = json_u64(&v, "live_tokens");
        let mut ctx_used = 0u64;
        let (mut dec_tps, mut pre_tps) = (0.0f64, 0.0f64);
        if let Some(last) = v.get("recent").and_then(|r| r.as_array()).and_then(|a| a.last()) {
            // Context occupancy after the latest request: prompt + completion
            // tokens stay resident in the KV cache until compaction/unload.
            // (live_tokens is per-active-request and drops to 0 when idle —
            // wrong thing to show as "context fill".)
            ctx_used = json_u64(last, "prompt_tokens") + json_u64(last, "completion_tokens");
            let dec_ms = last.get("decode_ms").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let pre_ms = last.get("prefill_ms").and_then(|x| x.as_f64()).unwrap_or(0.0);
            if dec_ms > 1.0 {
                dec_tps = json_u64(last, "completion_tokens") as f64 / (dec_ms / 1000.0);
            }
            if pre_ms >= 5.0 {
                // Only count tokens actually processed — a KV-cache hit makes
                // prefill_ms ~0 and the raw rate nonsense (tens of thousands).
                let prompt = json_u64(last, "prompt_tokens") as f64;
                let cached = json_u64(last, "cached_tokens") as f64;
                let uncached = prompt - cached;
                if uncached >= 16.0 {
                    let rate = uncached / (pre_ms / 1000.0);
                    // Plausibility bound — real prefill here is a few thousand tok/s.
                    if rate <= 20_000.0 {
                        pre_tps = rate;
                    }
                }
            }
        }
        // Per-request rows for the performance table, newest first (engine order is oldest-first).
        let arr = v.get("recent").and_then(|r| r.as_array()).cloned().unwrap_or_default();
        let key_of = |e: &serde_json::Value| {
            (json_u64(e, "at"), json_u64(e, "prompt_tokens"), json_u64(e, "completion_tokens"))
        };
        // Draft-hit attribution: a new completion since the last poll means the cumulative
        // drafts delta since then belongs to that request; re-baseline either way. A counter
        // decrease (engine restart / model reload) skips attribution and just re-baselines.
        if let Some(newest) = arr.last() {
            let key = key_of(newest);
            let cur: Option<(u64, u64)> = v
                .get("drafts")
                .and_then(|d| d.as_array())
                .and_then(|a| Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?)));
            let pk = prev_newest; // tuples of u64 are Copy — no borrow across the match
            match (pk, cur) {
                (None, _) => base_drafts = cur,
                (Some(k0), _) if k0 != key => {
                    if let (Some(base), Some(c)) = (base_drafts, cur) {
                        if c.0 >= base.0 && c.1 <= c.0 {
                            let dp = c.0 - base.0;
                            let da = c.1.saturating_sub(base.1);
                            if dp > 0 && da <= dp {
                                hit_by_key.insert(key, da as f64 * 100.0 / dp as f64);
                            }
                        }
                    }
                    base_drafts = cur;
                }
                (Some(_), _) => {}
            }
            prev_newest = Some(key);
        }
        let live_keys: std::collections::HashSet<(u64, u64, u64)> = arr.iter().map(key_of).collect();
        hit_by_key.retain(|k, _| live_keys.contains(k));
        let recent_reqs: Vec<ReqRow> = arr
            .iter()
            .rev()
            .map(|e| ReqRow {
                at: json_u64(e, "at"),
                prompt_tokens: json_u64(e, "prompt_tokens"),
                cached_tokens: json_u64(e, "cached_tokens"),
                completion_tokens: json_u64(e, "completion_tokens"),
                decode_ms: e.get("decode_ms").and_then(|x| x.as_f64()).unwrap_or(0.0),
                prefill_ms: e.get("prefill_ms").and_then(|x| x.as_f64()).unwrap_or(0.0),
                hit_pct: hit_by_key.get(&key_of(e)).copied(),
            })
            .collect();
        // Live decode rate: delta of live_tokens between samples while busy.
        let mut live_decode = 0.0f64;
        if busy > 0 {
            if let Some((t, p)) = prev {
                let dt = t.elapsed().as_secs_f64();
                if dt >= 0.7 && live >= p {
                    let rate = (live - p) as f64 / dt;
                    // A huge jump is a prompt-prefill burst, not decoding — ignore it.
                    if rate < 3_000.0 {
                        live_decode = rate;
                    }
                }
            }
            prev = Some((Instant::now(), live));
        } else {
            prev = None;
        }
        let mut vram_total = 0u64;
        if let Some(arr) = v.get("vram").and_then(|x| x.as_array()) {
            vram_total = arr.iter().filter_map(|x| x.as_u64()).max().unwrap_or(0);
        }
        let device = v
            .get("device")
            .and_then(|x| x.as_str())
            .unwrap_or_default()
            .to_string();
        let ram_total = v
            .get("system")
            .and_then(|s| s.get("ram_total"))
            .and_then(|x| x.as_u64())
            .unwrap_or(0);
        let snap = StatsSnap {
            busy,
            loading: v.get("loading").and_then(|x| x.as_bool()).unwrap_or(false),
            ctx: json_u64(&v, "ctx"),
            ctx_used,
            model: v.get("model").and_then(|x| x.as_str()).unwrap_or_default().to_string(),
            uptime_s: json_u64(&v, "uptime_s"),
            requests: json_u64(&v, "requests"),
            last_decode_tps: dec_tps,
            last_prefill_tps: pre_tps,
            live_decode,
            vram_total,
            device,
            ram_total,
            recent_reqs,
        };
        if tx.send(Some(snap)).is_err() {
            return; // GUI gone — stop polling.
        }
        thread::sleep(Duration::from_millis(1000));
    }
}

/// Rotate the previous server log to a timestamped archive before this start
/// truncates it, so crash evidence survives restarts (v0.3.24). Keeps the 5
/// newest `strata-server-*.log` archives; best-effort — a failed rename just
/// means this run truncates as before and never blocks the server.
fn rotate_server_log(path: &Path) {
    const KEEP: usize = 5;
    let Ok(md) = std::fs::metadata(path) else { return };
    if md.len() == 0 {
        return; // nothing worth keeping
    }
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
    let mut dest = path.with_file_name(format!("strata-server-{stamp}.log"));
    for n in 1.. {
        if !dest.exists() {
            break;
        }
        dest = path.with_file_name(format!("strata-server-{stamp}-{n}.log"));
    }
    if std::fs::rename(path, &dest).is_err() {
        return;
    }
    let mut archives: Vec<PathBuf> = std::fs::read_dir(exe_dir())
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("strata-server-") && n.ends_with(".log"))
        })
        .collect();
    archives.sort(); // fixed-width timestamp names sort chronologically
    while archives.len() > KEEP {
        let _ = std::fs::remove_file(archives.remove(0));
    }
}

/// `"prog.exe" "arg one" arg2` — the server log header's command line.
fn cmd_line_str(cmd: &Command) -> String {
    let mut s = cmd.get_program().to_string_lossy().into_owned();
    for a in cmd.get_args() {
        let t = a.to_string_lossy();
        if t.contains(' ') {
            s.push_str(&format!(" \"{t}\""));
        } else {
            s.push(' ');
            s.push_str(&t);
        }
    }
    s
}

struct ProcRunner {
    child: Option<Child>,
    log: Arc<Mutex<VecDeque<String>>>,
    running: bool,
    note: String,
    /// Server runs redirect stdout/stderr to this file (crash diagnosis);
    /// None for piped runners (calibrate/bench/update).
    file_log: Option<PathBuf>,
}

impl ProcRunner {
    fn idle() -> Self {
        Self {
            child: None,
            log: Arc::new(Mutex::new(VecDeque::new())),
            running: false,
            note: String::new(),
            file_log: None,
        }
    }

    /// `pipe_io` false detaches the child's stdio (used for the server): when
    /// this GUI process dies, a piped reader vanishes and the engine's next
    /// stdout write fails on a broken pipe — Rust panics there, which is how
    /// the server used to die seconds after a GUI crash. The server's output
    /// goes to strata-server.log next to the exe instead — the previous run
    /// is rotated to a timestamped strata-server-*.log archive first (5 kept),
    /// so startup errors and crashes survive restarts; like null stdio,
    /// a file handle keeps the server independent of this GUI's lifetime.
    fn spawn(mut cmd: Command, pipe_io: bool) -> std::io::Result<Self> {
        let log: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        #[cfg(windows)]
        {
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut file_log: Option<PathBuf> = None;
        if pipe_io {
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        } else {
            let log_path = exe_dir().join("strata-server.log");
            rotate_server_log(&log_path);
            match std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&log_path)
            {
                Ok(mut f) => {
                    // Header identifies this run: when + the full command line.
                    // The child's inherited handles share this file's offset,
                    // so its output appends after the header (probe-verified).
                    let hdr = format!(
                        "=== server start {} ===\n{}\n",
                        chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
                        cmd_line_str(&cmd)
                    );
                    let _ = f.write_all(hdr.as_bytes());
                    let _ = f.flush();
                    match f.try_clone() {
                        Ok(o) => {
                            cmd.stdout(Stdio::from(o));
                            cmd.stderr(Stdio::from(f));
                            file_log = Some(log_path);
                        }
                        Err(_) => {
                            cmd.stdout(Stdio::null()).stderr(Stdio::null());
                        }
                    }
                }
                Err(_) => {
                    // A log that cannot be opened must not block the server.
                    cmd.stdout(Stdio::null()).stderr(Stdio::null());
                }
            }
        }
        let mut child = cmd.spawn()?;
        if pipe_io {
            if let Some(o) = child.stdout.take() {
                pump(o, log.clone());
            }
            if let Some(e) = child.stderr.take() {
                pump(e, log.clone());
            }
        }
        Ok(Self {
            child: Some(child),
            log,
            running: true,
            note: "running".into(),
            file_log,
        })
    }

    /// Returns true exactly once — on the frame the process exited. The child is
    /// dropped after reaping so completion handlers can't re-fire: a reaped Win32
    /// handle can keep reporting "exited", which would otherwise trigger them every
    /// frame (that was the update-button popup storm).
    fn tick(&mut self) -> bool {
        let exited = match self.child.as_mut() {
            Some(c) => c.try_wait().ok().flatten(),
            None => None,
        };
        let Some(st) = exited else {
            return false;
        };
        self.child = None;
        self.running = false;
        self.note = match st.code() {
            Some(0) => "finished".into(),
            Some(c) => format!("exited with code {c}"),
            None => "terminated".into(),
        };
        true
    }

    fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.running = false;
        self.note = "stopped by user".into();
    }

    fn lines(&self, n: usize) -> Vec<String> {
        let q = self.log.lock().unwrap_or_else(|e| e.into_inner());
        q.iter().rev().take(n).rev().cloned().collect()
    }
}

fn pump(r: impl std::io::Read + Send + 'static, log: Arc<Mutex<VecDeque<String>>>) {
    thread::spawn(move || {
        let mut reader = BufReader::new(r);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let mut q = log.lock().unwrap_or_else(|e| e.into_inner());
                    q.push_back(line.trim_end().to_string());
                    while q.len() > LOG_CAP {
                        q.pop_front();
                    }
                }
                Err(_) => break,
            }
        }
    });
}

/// One file entry from a HuggingFace repo listing (Downloads tab).
#[derive(Clone)]
struct DlFile {
    /// Repo-relative path, e.g. "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf".
    path: String,
    size: u64,
}

/// Human byte size ("1.9 GiB", "850.0 MiB").
fn fmt_size(n: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let x = n as f64;
    if x >= GIB {
        format!("{:.2} GiB", x / GIB)
    } else if x >= MIB {
        format!("{:.1} MiB", x / MIB)
    } else {
        format!("{n} B")
    }
}

/// One repo hit from a HuggingFace search (Downloads tab).
#[derive(Clone)]
struct RepoHit {
    id: String,
    downloads: u64,
}

/// Background job result for the Downloads tab channel.
enum DlJob {
    Search(Vec<RepoHit>),
    Tree(Vec<DlFile>),
    /// Assistant text from the local model's /v1/chat/completions (AI advice).
    Ai(String),
}

/// GET a URL with curl.exe (no window flash); shared by search and tree listing.
fn curl_get(url: &str) -> Result<String, String> {
    let mut cmd = Command::new("curl.exe");
    cmd.args(["-s", "-L", "-m", "60", url]);
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.output() {
        Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).to_string()),
        Ok(o) => Err(format!(
            "curl exited {:?}: {}",
            o.status.code(),
            String::from_utf8_lossy(&o.stderr).trim()
        )),
        Err(e) => Err(format!("could not run curl.exe: {e}")),
    }
}

/// Parse an HF tree API response into file entries (paths are repo-relative,
/// even for recursive listings of subfolders).
fn parse_hf_tree(txt: &str) -> Result<Vec<DlFile>, String> {
    let v: Vec<serde_json::Value> = serde_json::from_str(txt)
        .map_err(|e| format!("bad JSON from huggingface.co: {e}"))?;
    Ok(v.iter()
        .filter(|e| e.get("type").and_then(|t| t.as_str()) == Some("file"))
        .filter_map(|e| {
            let path = e.get("path")?.as_str()?.to_string();
            let size = e.get("size").and_then(|s| s.as_u64()).unwrap_or(0);
            Some(DlFile { path, size })
        })
        .collect())
}

/// Quant tags found in a file name: "Q4_K_M", "UD-Q4_K_XL" → "Q4_K_XL",
/// "IQ4_XS", "BF16"… Used to build the Downloads-tab quant filter.
fn quant_tags(name: &str) -> Vec<String> {
    let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(name);
    let mut out = Vec::new();
    for tok in stem.split(['-', ' ']) {
        let b = tok.as_bytes();
        let hit = (b.len() >= 2 && b[0] == b'Q' && b[1].is_ascii_digit())
            || (b.len() >= 3 && b[0] == b'I' && b[1] == b'Q' && b[2].is_ascii_digit())
            || matches!(tok, "BF16" | "F16" | "FP16");
        if hit {
            let t = tok.to_string();
            if !out.contains(&t) {
                out.push(t);
            }
        }
    }
    out
}

/// Downloads-tab file category from its repo path/name. The engine loads main
/// GGUFs (plus the n-gram table renamed as shard 2), auto-detects mmproj*.gguf
/// next to the model, and MTP/DFlash files are draft heads — not standalone models.
fn file_kind_label(path: &str) -> &'static str {
    let lower = path.to_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(lower.as_str());
    if name.contains("mmproj") {
        "Vision (mmproj)"
    } else if name.contains("ngram") || lower.starts_with("ngram/") {
        "N-gram table"
    } else if name.starts_with("mtp")
        || name.contains("-mtp-")
        || name.contains("dflash")
        || lower.contains("mtp-patch")
    {
        "MTP / draft"
    } else if name.ends_with(".gguf") {
        "Engine"
    } else {
        "Other"
    }
}

/// One downloadable "quant set": every engine shard of one quantization plus
/// the best vision projector and MTP draft head found in the repo listing.
#[derive(Clone)]
struct QuantSet {
    quant: String,
    /// Full download list (shards + mmproj + mtp head), repo order.
    files: Vec<DlFile>,
    /// Total bytes of everything in the set (shards + mmproj + mtp head).
    total_bytes: u64,
    /// Bytes that must sit in VRAM (excludes an engram/n-gram table shard).
    vram_bytes: u64,
    /// True when the group's second shard is the RAM/SSD-resident engram table.
    engram: bool,
}

/// Group a repo's file listing into quant sets, smallest VRAM footprint first.
fn build_quant_sets(files: &[DlFile]) -> Vec<QuantSet> {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<String, Vec<DlFile>> = BTreeMap::new();
    let mut mmproj: Option<&DlFile> = None;
    let mut mtp_best: Option<&DlFile> = None;
    for f in files {
        match file_kind_label(&f.path) {
            "Engine" => {
                let name = f.path.rsplit('/').next().unwrap_or(f.path.as_str());
                let q = quant_tags(name)
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "misc".into());
                groups.entry(q).or_default().push(f.clone());
            }
            "Vision (mmproj)" => {
                // Prefer F16/BF16 projectors over lower-precision ones.
                let prec = |d: &DlFile| -> u8 {
                    let n = d.path.to_lowercase();
                    if n.contains("f16") || n.contains("bf16") { 0 } else { 1 }
                };
                if mmproj.map_or(true, |c| prec(f) < prec(c)) {
                    mmproj = Some(f);
                }
            }
            "MTP / draft" => {
                // Prefer a real mtp-* head over dflash; among equals the smallest.
                let is_mtp = |d: &DlFile| {
                    let n = d.path.rsplit('/').next().unwrap_or("").to_lowercase();
                    n.starts_with("mtp") && !n.contains("dflash")
                };
                let better = match mtp_best {
                    None => is_mtp(f),
                    Some(c) => {
                        if is_mtp(f) != is_mtp(c) {
                            is_mtp(f)
                        } else {
                            f.size < c.size
                        }
                    }
                };
                if better {
                    mtp_best = Some(f);
                }
            }
            _ => {}
        }
    }
    let mut out: Vec<QuantSet> = Vec::new();
    for (q, mut eng) in groups {
        if eng.is_empty() {
            continue;
        }
        eng.sort_by(|a, b| a.path.cmp(&b.path));
        // Qwen4-style repos ship the engram/n-gram table as "-00002-of-00002":
        // it stays in RAM/SSD and never occupies VRAM, so exclude it from the
        // fit math when a 2-file group's second shard is that table.
        let engram = eng.len() == 2
            && eng[1]
                .path
                .rsplit('/')
                .next()
                .unwrap_or("")
                .contains("-00002-of-");
        let engine_bytes: u64 = eng.iter().map(|f| f.size).sum();
        let vram_bytes = if engram { eng[0].size } else { engine_bytes };
        let mut all = eng;
        if let Some(m) = mmproj {
            all.push(m.clone());
        }
        if let Some(h) = mtp_best {
            all.push(h.clone());
        }
        let total_bytes: u64 = all.iter().map(|f| f.size).sum();
        out.push(QuantSet {
            quant: q,
            files: all,
            total_bytes,
            vram_bytes,
            engram,
        });
    }
    // Smallest VRAM footprint first — that's the speed ranking.
    out.sort_by_key(|s| s.vram_bytes);
    out
}

/// VRAM fit verdict for a set's VRAM-resident bytes.
fn vram_fit(vram_bytes: u64, vram_total: u64) -> (&'static str, egui::Color32) {
    if vram_total == 0 {
        return ("VRAM unknown — start the server to detect", egui::Color32::GRAY);
    }
    let t = vram_total as f64;
    if vram_bytes <= (t * 0.92) as u64 {
        ("fits fully in VRAM — fastest", egui::Color32::from_rgb(90, 200, 120))
    } else if vram_bytes <= (t * 2.0) as u64 {
        ("partial expert spill to RAM", egui::Color32::from_rgb(235, 170, 60))
    } else {
        ("mostly runs from system RAM — slowest", egui::Color32::from_rgb(220, 100, 90))
    }
}

/// Minimal HTTP/1.1 request against the local engine; returns the response body.
fn http_local(addr: &str, target: &str, post_body: Option<&str>) -> Result<String, String> {
    use std::io::{Read, Write};
    let sa = normalize_addr(addr).ok_or_else(|| "bad server address".to_string())?;
    let mut stream = TcpStream::connect_timeout(&sa, Duration::from_millis(500))
        .map_err(|e| format!("cannot reach {addr}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .ok();
    let head = match post_body {
        None => format!("GET {target} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
        Some(b) => format!(
            "POST {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
    };
    stream
        .write_all(head.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;
    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("read failed: {e}"))?;
    Ok(raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or(raw))
}

/// Two-step chat with the local engine: GET /v1/models for the loaded id, then
/// POST /v1/chat/completions. Returns the assistant text.
fn ai_recommend(addr: &str, prompt: &str) -> Result<String, String> {
    let models_txt = http_local(addr, "/v1/models", None)?;
    let mv: serde_json::Value =
        serde_json::from_str(&models_txt).map_err(|e| format!("bad /v1/models JSON: {e}"))?;
    let model = mv
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first())
        .and_then(|m| m.get("id"))
        .and_then(|x| x.as_str())
        .ok_or_else(|| "no loaded model in /v1/models".to_string())?;
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a local-LLM hardware advisor. Be concrete and brief."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 400,
        "temperature": 0.3,
        "stream": false
    })
    .to_string();
    let out = http_local(addr, "/v1/chat/completions", Some(&body))?;
    let v: serde_json::Value =
        serde_json::from_str(&out).map_err(|e| format!("bad chat JSON: {e}"))?;
    v.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|x| x.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            format!("empty reply: {}", &out.chars().take(160).collect::<String>())
        })
}

/// Downloads-tab destination for a repo file:
/// `<models_dir>/<family>/<group>/<filename>` where group = the repo's own
/// subfolder when there is one (UD-Q4_K_XL, MTP, ngram…), else the first quant
/// tag in the filename, else "misc". Keeps different quants side by side for
/// A/B tests instead of piling everything into the models root.
fn download_rel_path(dest_dir: &Path, family: &str, f: &DlFile) -> PathBuf {
    let clean = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') {
                    '_'
                } else {
                    c
                }
            })
            .collect()
    };
    let fam = clean(family.trim());
    let fam = if fam.is_empty() { "misc".to_string() } else { fam };
    let name = f.path.rsplit('/').next().unwrap_or(f.path.as_str());
    let group = match f.path.find('/') {
        Some(_) => {
            let g = clean(f.path.split('/').next().unwrap_or("misc"));
            if g.is_empty() { "misc".to_string() } else { g }
        }
        None => quant_tags(name)
            .first()
            .cloned()
            .unwrap_or_else(|| "misc".to_string()),
    };
    dest_dir.join(fam).join(group).join(name)
}

/// Sidecar GGUFs under models_dir for the Server-tab pickers: vision projectors
/// (mmproj*) and MTP/DFlash draft heads, as paths relative to models_dir.
fn scan_sidecars(models_dir: &str) -> (Vec<String>, Vec<String>) {
    let root = Path::new(models_dir);
    let mut mm = Vec::new();
    let mut mtp = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if !name.ends_with(".gguf") {
                continue;
            }
            let rel = p
                .strip_prefix(root)
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| name.clone());
            if name.contains("mmproj") {
                mm.push(rel);
            } else if name.starts_with("mtp") || name.contains("-mtp-") || name.contains("dflash") {
                mtp.push(rel);
            }
        }
    }
    mm.sort();
    mtp.sort();
    (mm, mtp)
}

/// Locate a local n-gram table usable as shard 2: first the repo's canonical
/// `ngram/` folder under models_dir/<family>, then any `-00002-of-*.gguf` already
/// placed next to another quant of the same family. BF16/F16 preferred (exact
/// checkpoint copy), then Q8_0, then anything else; ties broken by path.
fn find_ngram_table(models_dir: &Path, family: &str, exclude_dir: &Path) -> Option<PathBuf> {
    let fam_clean: String = family
        .trim()
        .chars()
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let fam = models_dir.join(if fam_clean.is_empty() {
        "misc"
    } else {
        fam_clean.as_str()
    });
    let rank = |p: &Path| -> u8 {
        let n = p
            .file_name()
            .map(|x| x.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if n.contains("bf16") || n.contains("f16") {
            0
        } else if n.contains("q8") {
            1
        } else {
            2
        }
    };
    let mut cands: Vec<(u8, PathBuf)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(fam.join("ngram")) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() && p.extension().map(|e| e == "gguf").unwrap_or(false) {
                cands.push((rank(&p), p));
            }
        }
    }
    let mut stack = vec![fam];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                let skip = p == exclude_dir
                    || p.file_name().map(|x| x == "ngram").unwrap_or(false);
                if !skip {
                    stack.push(p);
                }
                continue;
            }
            let name = p
                .file_name()
                .map(|x| x.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if name.ends_with(".gguf") && name.contains("-00002-of-") {
                cands.push((rank(&p), p));
            }
        }
    }
    cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    cands.into_iter().map(|(_, p)| p).next()
}

// ---------------------------------------------------------------- app

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Server,
    Calibrate,
    Bench,
    Downloads,
    Settings,
}

struct StrataApp {
    settings: Settings,
    /// Snapshot of the settings as last written to disk. Divergence from
    /// `settings` drives the "unsaved changes" warning in the status bar —
    /// catches every control on every tab with no per-control wiring.
    saved_settings: Settings,
    settings_path: PathBuf,
    models: Vec<ModelEntry>,
    selected: usize,
    tab: Tab,
    server: ProcRunner,
    calib: ProcRunner,
    bench: ProcRunner,
    status: String,
    tuning_files: Vec<(PathBuf, u64, SystemTime)>,
    server_probe: String,
    upd: ProcRunner,
    upd_is_check: bool,
    engine_version: String,
    /// True when the last `update --check` found a release newer than ours.
    update_available: bool,
    stats: Option<StatsSnap>,
    /// Latest snapshot from the background /api/stats poller thread.
    stats_rx: Receiver<Option<StatsSnap>>,
    /// Address the poller watches, kept in sync with settings each frame.
    stats_addr: Arc<Mutex<String>>,
    /// Path already probed for the trained context limit ("" = none yet).
    ctx_probe_path: String,
    /// Trained context length of the selected model (None = probe failed/unknown).
    ctx_probe_val: Option<u64>,
    /// Cached result of the last "Check for running server" click. Never probed
    /// per frame: on this machine a TCP connect to a closed port hangs ~400 ms,
    /// so any automatic probe stalls the UI thread (v0.3.16 lesson).
    server_listening: bool,
    /// Sidecar GGUF lists for the Vision/MTP pickers; refreshed only by the
    /// ⟳ Refresh button or a models-folder change — never re-walked per frame.
    side_mm: Vec<String>,
    side_mtp: Vec<String>,
    /// True after clicking "Unload model" until stats confirm completion.
    unload_pending: bool,
    /// Instant when unload was requested (for timeout safety net).
    unload_requested_at: Option<std::time::Instant>,
    /// Downloads tab: HF search results + repo listing + active download state.
    dl_results: Vec<RepoHit>,
    dl_files: Vec<DlFile>,
    dl_searching: bool,
    dl_listing: bool,
    dl_rx: Option<Receiver<Result<DlJob, String>>>,
    dl_child: Option<std::process::Child>,
    /// (target path, expected bytes) of the in-flight/last download.
    dl_target: Option<(PathBuf, u64)>,
    /// Queued "full set" downloads waiting for the current curl to finish.
    dl_queue: Vec<DlFile>,
    dl_ai_busy: bool,
    dl_ai_advice: String,
}

impl StrataApp {
    fn load() -> Self {
        let path = settings_path();
        let mut settings = std::fs::read_to_string(&path)
            .ok()
            .and_then(|t| serde_json::from_str::<Settings>(&t).ok())
            .unwrap_or_default();
        // One-time migration: settings saved before anti-loop sampling existed
        // have an empty preset name — give them "balanced" instead of greedy.
        let mut migrated = false;
        if settings.sampling_preset.trim().is_empty() {
            apply_sampling_preset(&mut settings, "balanced");
            migrated = true;
        }
        let models = scan_models(Path::new(&settings.models_dir));
        let (side_mm, side_mtp) = scan_sidecars(&settings.models_dir);
        let tuning_files = scan_tuning_files(&settings.cache_home);
        // Restore the last-used model (matched by path, so rescan order doesn't matter).
        let last_sel = models
            .iter()
            .position(|m| m.path.to_string_lossy() == settings.last_model)
            .unwrap_or(0);
        let engine_version = resolve_engine(&settings)
            .map(|p| fetch_engine_version(&p))
            .unwrap_or_default();
        // Background stats poller — all socket I/O stays off the UI thread.
        let (stats_tx, stats_rx) = std::sync::mpsc::channel();
        let stats_addr = Arc::new(Mutex::new(settings.addr.trim().to_string()));
        {
            let a = stats_addr.clone();
            thread::spawn(move || stats_poll_loop(a, stats_tx));
        }
        let saved = settings.clone();
        let mut app = Self {
            settings,
            saved_settings: saved,
            settings_path: path,
            models,
            selected: last_sel,
            tab: Tab::Server,
            server: ProcRunner::idle(),
            calib: ProcRunner::idle(),
            bench: ProcRunner::idle(),
            status: String::new(),
            tuning_files,
            server_probe: String::new(),
            upd: ProcRunner::idle(),
            upd_is_check: false,
            update_available: false,
            engine_version,
            stats: None,
            stats_rx,
            unload_pending: false,
            unload_requested_at: None,
            dl_results: Vec::new(),
            dl_files: Vec::new(),
            dl_searching: false,
            dl_listing: false,
            dl_rx: None,
            dl_child: None,
            dl_target: None,
            dl_queue: Vec::new(),
            dl_ai_busy: false,
            dl_ai_advice: String::new(),
            stats_addr,
            ctx_probe_path: String::new(),
            ctx_probe_val: None,
            server_listening: false,
            side_mm,
            side_mtp,
        };
        if migrated {
            app.save_settings();
        }
        // No automatic server probe at launch — a connect to a closed port hangs
        // ~400 ms on this machine; probing happens only on the ⟳ Check button.
        // One-time update check (v0.3.25): runs `engine update --check` in the
        // background; its completion handler sets `update_available`, which tints
        // the Update engine button green. Silent when no engine is configured.
        if resolve_engine(&app.settings).is_some() {
            app.start_update(false);
        }
        app
    }

    fn save_settings(&mut self) {
        if let Ok(t) = serde_json::to_string_pretty(&self.settings) {
            if std::fs::write(&self.settings_path, t).is_ok() {
                // The snapshot advances only on a successful write — a failed
                // disk write keeps the "unsaved changes" warning up.
                self.saved_settings = self.settings.clone();
            }
        }
    }

    fn refresh_models(&mut self) {
        self.models = scan_models(Path::new(&self.settings.models_dir));
        if self.selected >= self.models.len() {
            self.selected = 0;
        }
        let (mm, mtp) = scan_sidecars(&self.settings.models_dir);
        self.side_mm = mm;
        self.side_mtp = mtp;
    }

    fn selected_model(&self) -> Option<&ModelEntry> {
        self.models.get(self.selected)
    }

    /// Where Downloads-tab files land: the configured models folder.
    fn download_dest_dir(&self) -> PathBuf {
        Path::new(&self.settings.models_dir).to_path_buf()
    }

    /// Search HuggingFace for model repos (background thread + curl.exe, like
    /// the stats poller — no socket I/O on the UI thread).
    fn start_search(&mut self) {
        if self.dl_searching || self.dl_listing {
            return;
        }
        let q = self.settings.dl_query.trim().to_string();
        if q.is_empty() {
            self.status = "type a search first (e.g. Qwen4-35B-A3B)".into();
            return;
        }
        self.save_settings(); // persist query edits
        self.dl_searching = true;
        let (tx, rx) = std::sync::mpsc::channel();
        self.dl_rx = Some(rx);
        thread::spawn(move || {
            let url = format!(
                "https://huggingface.co/api/models?search={}&limit=25",
                q.replace(' ', "%20")
            );
            let res: Result<Vec<RepoHit>, String> = curl_get(&url)
                .and_then(|txt| {
                    serde_json::from_str::<Vec<serde_json::Value>>(&txt)
                        .map_err(|e| format!("bad JSON from huggingface.co: {e}"))
                })
                .map(|v| {
                    let mut hits: Vec<RepoHit> = v
                        .iter()
                        .filter_map(|e| {
                            let id = e.get("id")?.as_str()?.to_string();
                            let downloads =
                                e.get("downloads").and_then(|d| d.as_u64()).unwrap_or(0);
                            Some(RepoHit { id, downloads })
                        })
                        .collect();
                    hits.sort_by(|a, b| b.downloads.cmp(&a.downloads));
                    hits.truncate(25);
                    hits
                });
            let _ = tx.send(res.map(DlJob::Search));
        });
    }

    /// List every file of a repo (recursive tree API — one call covers all
    /// quant subfolders, e.g. unsloth's UD-Q4_K_XL/ and MTP/ dirs).
    fn start_tree(&mut self, repo: &str) {
        if self.dl_searching || self.dl_listing {
            return;
        }
        let repo = repo.trim().to_string();
        if repo.is_empty() || !repo.contains('/') {
            self.status = "pick a repo from the search results first".into();
            return;
        }
        self.settings.dl_repo_sel = repo.clone();
        self.save_settings();
        self.dl_listing = true;
        let (tx, rx) = std::sync::mpsc::channel();
        self.dl_rx = Some(rx);
        thread::spawn(move || {
            let url =
                format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
            let res: Result<Vec<DlFile>, String> = curl_get(&url).and_then(|t| parse_hf_tree(&t));
            let _ = tx.send(res.map(DlJob::Tree));
        });
    }

    /// Download one listed file next to the selected model (curl with resume;
    /// progress comes from polling the target's size in update()).
    fn start_download(&mut self, f: &DlFile) {
        if self.dl_child.is_some() {
            self.status = "a download is already running".into();
            return;
        }
        let name = f.path.rsplit('/').next().unwrap_or(f.path.as_str()).to_string();
        let dest_dir = self.download_dest_dir();
        let target = download_rel_path(&dest_dir, &self.settings.dl_family, f);
        if f.size > 0 {
            if let Ok(m) = std::fs::metadata(&target) {
                if m.len() >= f.size {
                    self.status = format!("{name} is already fully downloaded");
                    return;
                }
            }
        }
        if let Some(parent) = target.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                self.status = format!("cannot create {}: {e}", parent.display());
                return;
            }
        }
        self.save_settings(); // persist family/repo edits alongside the download
        let repo = self.settings.dl_repo_sel.trim().to_string();
        if repo.is_empty() {
            self.status = "no repo selected — search and pick one first".into();
            return;
        }
        let url = format!("https://huggingface.co/{repo}/resolve/main/{}", f.path);
        let mut cmd = Command::new("curl.exe");
        cmd.args(["-L", "-C", "-", "-s", "-o"]);
        cmd.arg(&target);
        cmd.arg(&url);
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::null());
        #[cfg(windows)]
        {
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        match cmd.spawn() {
            Ok(child) => {
                self.dl_child = Some(child);
                self.dl_target = Some((target, f.size));
                self.status = format!("downloading {name} …");
            }
            Err(e) => self.status = format!("could not start curl: {e}"),
        }
    }

    /// Queue a whole quant set (shards + mmproj + MTP head), skipping files
    /// that are already fully local; files download one after another.
    fn start_set_download(&mut self, s: &QuantSet) {
        if self.dl_child.is_some() || !self.dl_queue.is_empty() {
            self.status = "a download is already running".into();
            return;
        }
        let dest = self.download_dest_dir();
        let fam = self.settings.dl_family.clone();
        let mut pending: Vec<DlFile> = Vec::new();
        for f in &s.files {
            let target = download_rel_path(&dest, &fam, f);
            if let Ok(m) = std::fs::metadata(&target) {
                if f.size > 0 && m.len() >= f.size {
                    continue; // already local
                }
            }
            pending.push(f.clone());
        }
        if pending.is_empty() {
            self.status = format!("{} set is already fully downloaded", s.quant);
            // Everything local — still make sure each engine-shard folder has
            // its n-gram table linked in as shard 2 (the manual copy, automated).
            for f in &s.files {
                if file_kind_label(&f.path) == "Engine" && f.path.contains("-00001-of-") {
                    let target = download_rel_path(&dest, &fam, f);
                    if let Some(dir) = target.parent() {
                        if let Some(msg) = self.ensure_ngram_link(dir) {
                            self.status = msg;
                        }
                    }
                }
            }
            return;
        }
        self.dl_queue = pending;
        self.pump_dl_queue();
    }

    /// Start queued downloads one at a time (curl child per file, resume-safe).
    fn pump_dl_queue(&mut self) {
        while self.dl_child.is_none() && !self.dl_queue.is_empty() {
            let next = self.dl_queue.remove(0);
            let name = next
                .path
                .rsplit('/')
                .next()
                .unwrap_or(next.path.as_str())
                .to_string();
            self.start_download(&next);
            if self.dl_child.is_some() {
                let more = self.dl_queue.len();
                if more > 0 {
                    self.status = format!("downloading {name} — {more} more queued");
                }
            }
            // start_download may refuse (already local / no repo): the loop pops the next.
        }
    }

    /// Split-model folders need their n-gram table as `-00002-of-00002` next to
    /// shard 1. When the folder has shard 1 but no shard 2 and a table exists
    /// somewhere under models_dir/<family>, hard-link it in — Windows symlinks
    /// need admin/dev-mode, hard links need neither and cost no extra disk.
    /// Returns a status message when it acted or failed; None = nothing to do.
    fn ensure_ngram_link(&mut self, quant_dir: &Path) -> Option<String> {
        let rd = std::fs::read_dir(quant_dir).ok()?;
        let mut shard1: Option<PathBuf> = None;
        let mut has_two = false;
        for ent in rd.flatten() {
            let n = ent.file_name().to_string_lossy().to_lowercase();
            if !n.ends_with(".gguf") {
                continue;
            }
            if n.contains("-00002-of-") {
                has_two = true;
            } else if n.contains("-00001-of-") && shard1.is_none() {
                shard1 = Some(ent.path());
            }
        }
        let shard1 = shard1?;
        if has_two {
            return None;
        }
        let name1 = shard1.file_name()?.to_string_lossy().to_string();
        let link_name = name1.replace("-00001-of-", "-00002-of-");
        let target = quant_dir.join(&link_name);
        let src = find_ngram_table(
            &self.download_dest_dir(),
            &self.settings.dl_family,
            quant_dir,
        )?;
        match std::fs::hard_link(&src, &target) {
            Ok(()) => Some(format!(
                "linked {} in as {link_name} (hardlink — no extra disk)",
                src.file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default()
            )),
            Err(e) => Some(format!("could not hard-link {link_name}: {e}")),
        }
    }

    /// Ask the running local model which quant set fits this machine best.
    fn start_ai_advice(&mut self, prompt: String) {
        if self.dl_ai_busy || self.dl_searching || self.dl_listing {
            return;
        }
        let addr = self.settings.addr.trim().to_string();
        if !is_server_listening(&addr) {
            self.status = "start the server first — AI advice comes from your local model".into();
            return;
        }
        self.dl_ai_busy = true;
        self.dl_ai_advice.clear();
        let (tx, rx) = std::sync::mpsc::channel();
        self.dl_rx = Some(rx);
        thread::spawn(move || {
            let res = ai_recommend(&addr, &prompt);
            let _ = tx.send(res.map(DlJob::Ai));
        });
    }


    /// Runs the engine's own updater: `update --check` only reports whether a newer
    /// release exists; `do_update` runs the full `update` (replaces the binary,
    /// keeps the old one as <name>.old).
    fn start_update(&mut self, do_update: bool) {
        if self.upd.running {
            return;
        }
        let Some(engine) = resolve_engine(&self.settings) else {
            self.status = "Engine exe not found — set it in Settings".into();
            return;
        };
        let mut cmd = Command::new(&engine);
        cmd.arg("update");
        if !do_update {
            cmd.arg("--check");
        }
        apply_env(&mut cmd, &self.settings);
        match ProcRunner::spawn(cmd, true) {
            Ok(r) => {
                self.upd = r;
                self.upd_is_check = !do_update;
                self.status = if do_update {
                    "updating engine — replacing the binary…".into()
                } else {
                    "checking for updates…".into()
                };
            }
            Err(e) => self.status = format!("could not start update: {e}"),
        }
    }

    /// Check whether an engine server is already listening on the configured address.
    fn probe_server(&mut self) {
        let addr = self.settings.addr.trim().to_string();
        let running = is_server_listening(&addr);
        self.server_listening = running;
        self.server_probe = if running {
            format!("A server is already listening at {addr}")
        } else {
            format!("No server detected at {addr}")
        };
    }

    // ---- actions

    fn start_server(&mut self) {
        if self.server.running {
            return;
        }
        // Bench/calibrate hog the GPU — a server started alongside would exhaust VRAM.
        if self.bench.running || self.calib.running {
            self.status = "Bench or calibrate is still running — stop it before starting the server".into();
            return;
        }
        // Same for a server started outside the GUI : a second
        // engine would load the model into VRAM that is already occupied.
        let addr = self.settings.addr.trim().to_string();
        if is_server_listening(&addr) {
            self.status = format!("A server is already listening at {addr} — stop it before starting another");
            return;
        }
        let Some(engine) = resolve_engine(&self.settings) else {
            self.status = "Engine exe not found — set it in Settings".into();
            return;
        };
        let Some(model) = self.selected_model().cloned() else {
            self.status = "No model selected".into();
            return;
        };
        // Remember this as the last-used model so it's pre-selected next launch.
        let mp = model.path.to_string_lossy().to_string();
        if mp != self.settings.last_model {
            self.settings.last_model = mp;
            self.save_settings();
        }
        let cmd = {
            let s = &self.settings;
            let mut cmd = Command::new(&engine);
            cmd.arg("serve")
                .arg("--model")
                .arg(&model.path)
                .arg("--models-dir")
                .arg(&s.models_dir)
                .arg("--ctx")
                .arg(s.ctx.to_string());
            // K/V half overrides (engine >= 1.4.0): passed only when set to a real
            // type. When BOTH halves are overridden the unified --kv is dead weight —
            // omitted entirely so the command line shows exactly what is in use.
            let split_ok = engine_ver_at_least(&self.engine_version, 1, 4, 0);
            let k_real = split_ok && !s.kv_k.trim().is_empty() && s.kv_k.trim() != KV_SAME;
            let v_real = split_ok && !s.kv_v.trim().is_empty() && s.kv_v.trim() != KV_SAME;
            if !(k_real && v_real) {
                cmd.arg("--kv").arg(&s.kv);
            }
            cmd.arg("--backend")
                .arg(&s.backend)
                .arg("--addr")
                .arg(&s.addr);
            if k_real {
                cmd.arg("--k").arg(s.kv_k.trim());
            }
            if v_real {
                cmd.arg("--v").arg(s.kv_v.trim());
            }
            if s.gpu {
                cmd.arg("--gpu");
            }
            if s.parallel > 1 {
                cmd.arg("--parallel").arg(s.parallel.to_string());
            }
            if s.threads > 0 {
                cmd.arg("--threads").arg(s.threads.to_string());
            }
            let spec = s.spec_type.trim();
            if !spec.is_empty() && spec != "none" {
                cmd.arg("--spec-type").arg(spec);
                if s.spec_draft_n_max > 0 {
                    cmd.arg("--spec-draft-n-max").arg(s.spec_draft_n_max.to_string());
                }
            }
            if !s.alias.trim().is_empty() {
                cmd.arg("--alias").arg(s.alias.trim());
            }
            if s.auto_unload > 0 {
                cmd.arg("--auto-unload").arg(s.auto_unload.to_string());
            }
            if s.prompt_cache && !s.cache_home.trim().is_empty() {
                let dir = Path::new(s.cache_home.trim()).join("prompt_cache");
                if std::fs::create_dir_all(&dir).is_ok() {
                    cmd.arg("--prompt-cache").arg(format!("{}/", dir.display()));
                }
            }
            let chunk = s.chunk.trim();
            if !chunk.is_empty() && chunk != "auto" {
                cmd.arg("--chunk").arg(chunk);
            }
            // Jinja prompt building needs engine >= 1.8.4; older engines reject the flag at startup.
            if s.jinja && engine_ver_at_least(&self.engine_version, 1, 8, 4) {
                cmd.arg("--jinja");
            }
            if s.pretty {
                cmd.arg("--pretty");
            }
            if s.temp > 0.0 {
                cmd.arg("--temp")
                    .arg(s.temp.to_string())
                    .arg("--top-k")
                    .arg(s.top_k.to_string())
                    .arg("--top-p")
                    .arg(s.top_p.to_string());
            }
            if s.presence_penalty > 0.0 {
                cmd.arg("--presence-penalty").arg(s.presence_penalty.to_string());
            }
            if (s.repeat_penalty - 1.0).abs() > 1e-6 {
                cmd.arg("--repeat-penalty").arg(s.repeat_penalty.to_string());
            }
            if s.force_sampling {
                cmd.arg("--force-sampling");
            }
            // MTP head: checkbox, or an explicitly picked sidecar file (implies --mtp)
            let head_rel = s.mtp_head_file.trim();
            let head_path = if head_rel.is_empty() || head_rel == "(off)" {
                None
            } else {
                let p = std::path::Path::new(&s.models_dir).join(head_rel);
                if p.is_file() { Some(p) } else { None }
            };
            if s.mtp || head_path.is_some() {
                cmd.arg("--mtp");
                if s.mtp_drafts > 0 {
                    cmd.arg(s.mtp_drafts.to_string());
                }
            }
            if let Some(hp) = &head_path {
                cmd.arg("--mtp-model");
                cmd.arg(hp);
            }
            // Vision projector: "(auto)" = engine default (mmproj*.gguf next to the
            // model), "(none)" = disable, otherwise an explicit relative path.
            let mm = s.mmproj_file.trim();
            if !mm.is_empty() && mm != "(auto)" {
                if mm == "(none)" {
                    cmd.arg("--mmproj");
                    cmd.arg("none");
                } else {
                    let p = std::path::Path::new(&s.models_dir).join(mm);
                    if p.is_file() {
                        cmd.arg("--mmproj");
                        cmd.arg(&p);
                    }
                }
            }
            if s.kv_host {
                // KV cache layers live in host RAM; the freed VRAM goes to expert slots.
                cmd.env("STRATA_KV_HOST", "all");
            }
            apply_env(&mut cmd, s);
            cmd
        };
        // pipe_io=false: the server must survive this GUI dying (broken-pipe
        // writes would panic the engine — see ProcRunner::spawn).
        match ProcRunner::spawn(cmd, false) {
            Ok(r) => {
                self.server = r;
                let kv_note = if self.settings.kv_host { " — STRATA_KV_HOST=all" } else { "" };
                self.status = format!(
                    "server starting: {} ({}{}) — logging to strata-server.log",
                    model.name, engine.display(), kv_note
                );
            }
            Err(e) => self.status = format!("failed to start server: {e}"),
        }
    }

    fn start_calibrate(&mut self) {
        if self.calib.running {
            return;
        }
        // Calibration loads the model onto the GPU too — don't fight a running server for VRAM.
        if self.server.running || is_server_listening(&self.settings.addr) {
            self.status = "Server is still running — stop it before calibrating (both would fight for GPU memory)".into();
            return;
        }
        let Some(engine) = resolve_engine(&self.settings) else {
            self.status = "Engine exe not found — set it in Settings".into();
            return;
        };
        let Some(model) = self.selected_model().cloned() else {
            self.status = "No model selected".into();
            return;
        };
        let cmd = {
            let s = &self.settings;
            let mut cmd = Command::new(&engine);
            cmd.arg("calibrate");
            if s.cal_spec {
                cmd.arg("spec");
            }
            cmd.arg("--model")
                .arg(&model.path)
                .arg("--ctx")
                .arg(s.cal_ctx.to_string())
                .arg("--kv")
                .arg(&s.cal_kv)
                .arg("--backend")
                .arg(&s.cal_backend)
                .arg("--device")
                .arg(&s.cal_device);
            if s.threads > 0 {
                cmd.arg("--threads").arg(s.threads.to_string());
            }
            if let Some(frac) = s.cal_cpu_frac {
                cmd.arg("--cpu-frac").arg(frac.to_string());
            }
            if s.cal_prefill_cpu {
                cmd.arg("--prefill-cpu");
            }
            apply_env(&mut cmd, s);
            cmd
        };
        let flag_note = {
            let s = &self.settings;
            let mut v: Vec<String> = Vec::new();
            if s.cal_prefill_cpu {
                v.push("--prefill-cpu".into());
            }
            if let Some(f) = s.cal_cpu_frac {
                v.push(format!("--cpu-frac {f:.2}"));
            }
            if v.is_empty() {
                String::new()
            } else {
                format!(" [{}]", v.join(", "))
            }
        };
        match ProcRunner::spawn(cmd, true) {
            Ok(r) => {
                self.calib = r;
                self.status = format!("calibrating {}{flag_note} — this benchmarks the model, it can take minutes", model.name);
            }
            Err(e) => self.status = format!("failed to start calibration: {e}"),
        }
    }

    fn start_check(&mut self) {
        if self.calib.running {
            return;
        }
        let Some(engine) = resolve_engine(&self.settings) else {
            self.status = "Engine exe not found — set it in Settings".into();
            return;
        };
        let Some(model) = self.selected_model().cloned() else {
            self.status = "No model selected".into();
            return;
        };
        let cmd = {
            let s = &self.settings;
            let mut cmd = Command::new(&engine);
            cmd.arg("check")
                .arg("--model")
                .arg(&model.path)
                .arg("--backend")
                .arg(&s.cal_backend)
                .arg("--device")
                .arg(&s.cal_device);
            apply_env(&mut cmd, s);
            cmd
        };
        match ProcRunner::spawn(cmd, true) {
            Ok(r) => {
                self.calib = r;
                self.status = "checking Vulkan pipelines…".into();
            }
            Err(e) => self.status = format!("failed to start check: {e}"),
        }
    }

    fn start_bench(&mut self) {
        if self.bench.running {
            return;
        }
        // Bench loads the model onto the GPU. If a server already holds it,
        // VRAM gets exhausted and the driver (and with it the GUI) can crash.
        if self.server.running || is_server_listening(&self.settings.addr) {
            self.status = "Server is still running — stop it before benchmarking (both would fight for GPU memory)".into();
            return;
        }
        let Some(engine) = resolve_engine(&self.settings) else {
            self.status = "Engine exe not found — set it in Settings".into();
            return;
        };
        let Some(model) = self.selected_model().cloned() else {
            self.status = "No model selected".into();
            return;
        };
        let cmd = {
            let s = &self.settings;
            let mut cmd = Command::new(&engine);
            cmd.arg("bench")
                .arg("--model")
                .arg(&model.path)
                .arg("--pp")
                .arg(&s.bench_pp)
                .arg("--tg")
                .arg(s.bench_tg.to_string())
                .arg("--reps")
                .arg(s.bench_reps.to_string())
                .arg("--ctx")
                .arg(s.bench_ctx.to_string())
                .arg("--backend")
                .arg(&s.bench_backend);
            if s.bench_gpu {
                cmd.arg("--gpu");
            }
            // MTP: explicit draft count from the Bench tab (0 = force off), or a picked
            // head file implying --mtp — same resolution as the server tab.
            let head_rel = s.mtp_head_file.trim();
            let head_path = if head_rel.is_empty() || head_rel == "(off)" {
                None
            } else {
                let p = std::path::Path::new(&s.models_dir).join(head_rel);
                if p.is_file() { Some(p) } else { None }
            };
            if let Some(n) = s.bench_mtp {
                cmd.arg("--mtp").arg(n.to_string());
            } else if head_path.is_some() {
                cmd.arg("--mtp");
            }
            if let Some(hp) = &head_path {
                cmd.arg("--mtp-model").arg(hp);
            }
            let kv = s.bench_kv.trim();
            let kv = if kv.is_empty() { "f16" } else { kv };
            cmd.arg("--kv").arg(kv);
            let chunk = s.bench_chunk.trim();
            if !chunk.is_empty() && chunk != "auto" {
                cmd.arg("--chunk").arg(chunk);
            }
            if s.bench_prefill_cpu {
                cmd.arg("--prefill-cpu");
            }
            if let Some(f) = s.bench_cpu_frac {
                cmd.arg("--cpu-frac").arg(format!("{f:.2}"));
            }
            if s.kv_host {
                // Same KV→RAM offload switch as the Server tab — shared state, so a
                // bench A/B here also changes what a server start would do.
                cmd.env("STRATA_KV_HOST", "all");
            }
            if s.threads > 0 {
                cmd.arg("--threads").arg(s.threads.to_string());
            }
            apply_env(&mut cmd, s);
            cmd
        };
        let flag_note = {
            let s = &self.settings;
            let mut v: Vec<String> = Vec::new();
            if let Some(n) = s.bench_mtp {
                v.push(format!("--mtp {n}"));
            } else if !s.mtp_head_file.trim().is_empty() && s.mtp_head_file.trim() != "(off)" {
                v.push("--mtp (head file)".into());
            }
            let kv = s.bench_kv.trim();
            if !kv.is_empty() && kv != "f16" {
                v.push(format!("kv {kv}"));
            }
            let chunk = s.bench_chunk.trim();
            if !chunk.is_empty() && chunk != "auto" {
                v.push(format!("chunk {chunk}"));
            }
            if s.bench_prefill_cpu {
                v.push("--prefill-cpu".into());
            }
            if let Some(f) = s.bench_cpu_frac {
                v.push(format!("--cpu-frac {f:.2}"));
            }
            if s.kv_host {
                v.push("kv→RAM".into());
            }
            if v.is_empty() {
                String::new()
            } else {
                format!(" [{}]", v.join(", "))
            }
        };
        match ProcRunner::spawn(cmd, true) {
            Ok(r) => {
                self.bench = r;
                self.status = format!("benching {}{flag_note}…", model.name);
            }
            Err(e) => self.status = format!("failed to start bench: {e}"),
        }
    }

    fn open_chat(&self) {
        let addr = self.settings.addr.trim();
        let addr = if addr.is_empty() { "127.0.0.1:8080" } else { addr };
        let host_port = if let Some(rest) = addr.strip_prefix("0.0.0.0:") {
            rest.to_string()
        } else if let Some(rest) = addr.strip_prefix("[::]:") {
            rest.to_string()
        } else {
            addr.to_string()
        };
        let url = if host_port.contains(':') {
            format!("http://{host_port}")
        } else {
            format!("http://{host_port}:8080")
        };
        let _ = Command::new("cmd").args(["/C", "start", "", &url]).spawn();
    }

    fn open_tuning_folder(&self) {
        let dir = Path::new(self.settings.cache_home.trim()).join("rusting_strata");
        let _ = std::fs::create_dir_all(&dir);
        let _ = Command::new("explorer").arg(&dir).spawn();
    }

    // ---- UI helpers

    fn model_picker(&mut self, ui: &mut egui::Ui, id: &str) {
        if self.models.is_empty() {
            ui.colored_label(
                egui::Color32::YELLOW,
                format!(
                    "No .gguf models found in {} — set the models folder in Settings.",
                    self.settings.models_dir
                ),
            );
            return;
        }
        if self.selected >= self.models.len() {
            self.selected = 0;
        }
        let names: Vec<String> = self.models.iter().map(|m| m.display()).collect();
        let mut new_sel = self.selected;
        egui::ComboBox::from_id_salt(id)
            .selected_text(names[self.selected].clone())
            .show_ui(ui, |ui| {
                egui::ScrollArea::vertical()
                    .max_height(320.0)
                    .show(ui, |ui| {
                        for (i, n) in names.iter().enumerate() {
                            if ui.selectable_label(i == new_sel, n).clicked() {
                                new_sel = i;
                            }
                        }
                    });
            });
        if new_sel != self.selected && !self.models.is_empty() {
            // Persist the choice so it's pre-selected on next launch.
            self.settings.last_model = self.models[new_sel].path.to_string_lossy().to_string();
            self.save_settings();
        }
        self.selected = new_sel;
    }

    fn combo_choice(ui: &mut egui::Ui, id: &str, current: &mut String, options: &[&str]) {
        let mut new = current.clone();
        egui::ComboBox::from_id_salt(id)
            .selected_text(current.as_str())
            .show_ui(ui, |ui| {
                for o in options {
                    if ui.selectable_value(&mut new, o.to_string(), *o).clicked() {}
                }
            });
        *current = new;
    }

    /// Trained context limit of the currently selected model, probed from its
    /// GGUF header once per selection and cached (pure file read — no server,
    /// no subprocess; the metadata region is tiny and we stop at the first
    /// `<arch>.context_length` pair).
    fn selected_ctx_limit(&mut self) -> Option<u64> {
        let (path_str, model_path) = match self.selected_model() {
            Some(m) => (m.path.to_string_lossy().to_string(), m.path.clone()),
            None => return None,
        };
        if path_str != self.ctx_probe_path {
            self.ctx_probe_path = path_str;
            self.ctx_probe_val = gguf_context_length(&model_path);
        }
        self.ctx_probe_val
    }

    /// ctx as a dropdown of common sizes (plus the current value when it's
    /// unusual), with the selected model's trained limit beside it — amber
    /// warning when the configured window exceeds what the model was trained on.
    fn ctx_combo(ui: &mut egui::Ui, id: &str, cur: &mut u32, model_max: Option<u64>) {
        ui.horizontal(|ui| {
            let mut opts: Vec<u32> = CTX_CHOICES.iter().map(|v| *v as u32).collect();
            if !opts.contains(cur) {
                opts.push(*cur);
            }
            let labels: Vec<String> = opts.iter().map(|v| format!("{v} ({})", fmt_ctx(*v as u64))).collect();
            let pos = opts.iter().position(|v| v == cur).unwrap_or(0);
            let mut sel = labels[pos].clone();
            let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
            Self::combo_choice(ui, id, &mut sel, &refs);
            if let Some(i) = labels.iter().position(|l| *l == sel) {
                *cur = opts[i];
            }
            if let Some(m) = model_max {
                let over = *cur as u64 > m;
                ui.label(
                    egui::RichText::new(if over {
                        format!("⚠ exceeds trained {}", fmt_ctx(m))
                    } else {
                        format!("trained {}", fmt_ctx(m))
                    })
                    .small()
                    .color(if over {
                        egui::Color32::from_rgb(235, 170, 60)
                    } else {
                        egui::Color32::GRAY
                    }),
                );
            }
        });
    }

}

impl eframe::App for StrataApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let calib_finished = self.calib.tick();
        let srv_finished = self.server.tick();
        if srv_finished
            && (self.server.note.starts_with("exited") || self.server.note.starts_with("terminated"))
        {
            // The server died on its own: surface why — tail of its log file.
            let tail = self.server.file_log.as_ref().and_then(|p| {
                std::fs::read_to_string(p).ok().map(|t| {
                    t.lines()
                        .rev()
                        .filter(|l| !l.trim().is_empty())
                        .take(3)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join(" · ")
                })
            });
            self.status = match tail {
                Some(s) if !s.is_empty() => format!(
                    "server {} — log: {}",
                    self.server.note,
                    s.chars().take(300).collect::<String>()
                ),
                _ => format!(
                    "server {} — see strata-server.log next to the exe",
                    self.server.note
                ),
            };
        }
        self.bench.tick();
        let upd_finished = self.upd.tick();
        if upd_finished {
            let last = self.upd.lines(1).pop().unwrap_or_else(|| self.upd.note.clone());
            if self.upd_is_check {
                self.status = format!("update check: {last}");
                // v0.3.25: remember availability so the Update engine button can glow
                // green. The behind-case message carries both versions ("RustingStrata
                // v1.8.5 is out (this is 1.8.4)"), the up-to-date one ours — compare
                // against any version token found in the line.
                let vers = |s: &str| -> Vec<(u32, u32, u32)> {
                    s.split(|c: char| !(c.is_ascii_digit() || c == '.'))
                        .filter_map(|tok| {
                            let mut it = tok.split('.');
                            match (it.next(), it.next(), it.next(), it.next()) {
                                (Some(a), Some(b), Some(c), None) => Some((
                                    a.parse().ok()?,
                                    b.parse().ok()?,
                                    c.parse().ok()?,
                                )),
                                _ => None,
                            }
                        })
                        .collect()
                };
                let local = vers(&self.engine_version);
                self.update_available = match local.first() {
                    Some(v) => vers(&last).iter().any(|x| x > v),
                    None => last.contains("is out ("),
                };
            } else {
                self.status = format!("engine update: {last}");
                if let Some(engine) = resolve_engine(&self.settings) {
                    self.engine_version = fetch_engine_version(&engine);
                }
            }
        }
        if calib_finished {
            self.tuning_files = scan_tuning_files(&self.settings.cache_home);
            self.status = format!(
                "calibration finished — {} tuning file(s) in {}",
                self.tuning_files.len(),
                self.settings.cache_home
            );
        }
        if self.server.running
            || self.calib.running
            || self.bench.running
            || self.upd.running
        {
            ui.ctx().request_repaint_after(Duration::from_millis(200));
        }
        // Live stats come from the background poller thread (stats_poll_loop):
        // keep its target address in sync and drain whatever it sent this frame.
        if let Ok(mut a) = self.stats_addr.lock() {
            *a = self.settings.addr.trim().to_string();
        }
        while let Ok(snap) = self.stats_rx.try_recv() {
            // Detect unload completion before moving snap
            if self.unload_pending {
                if let Some(ref s) = snap {
                    if s.model.is_empty() {
                        self.status = "model unloaded ✓".into();
                        self.unload_pending = false;
                        self.unload_requested_at = None;
                    }
                }
            }
            self.stats = snap;
        }
        // Timeout safety net: if no confirmation after 60s, assume done
        if self.unload_pending {
            if let Some(t) = self.unload_requested_at {
                if t.elapsed() > Duration::from_secs(60) {
                    self.status = "unload likely complete (no confirmation received)".into();
                    self.unload_pending = false;
                    self.unload_requested_at = None;
                }
            }
        }
        if self.tab == Tab::Server {
            ui.ctx().request_repaint_after(Duration::from_millis(700));
        }
        // Downloads tab: drain search/tree results, poll the active download.
        if let Some(rx) = self.dl_rx.take() {
            match rx.try_recv() {
                Ok(Ok(DlJob::Search(hits))) => {
                    self.status = format!("{} repo(s) found", hits.len());
                    self.dl_results = hits;
                    self.dl_searching = false;
                }
                Ok(Ok(DlJob::Tree(files))) => {
                    let n = files.len();
                    self.dl_files = files;
                    self.settings.dl_quant = "(all)".into();
                    self.status = format!("{n} file(s) listed");
                    self.dl_listing = false;
                }
                Ok(Ok(DlJob::Ai(text))) => {
                    self.dl_ai_advice = text;
                    self.dl_ai_busy = false;
                    self.status = "AI recommendation ready".into();
                }
                Ok(Err(e)) => {
                    self.status = format!("listing failed: {e}");
                    self.dl_searching = false;
                    self.dl_listing = false;
                    self.dl_ai_busy = false;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => self.dl_rx = Some(rx),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.dl_searching = false;
                    self.dl_listing = false;
                    self.dl_ai_busy = false;
                }
            }
        }
        let dl_done = match self.dl_child.as_mut() {
            Some(c) => c.try_wait().ok().flatten(),
            None => None,
        };
        if let Some(status) = dl_done {
            self.dl_child = None;
            match (status.success(), self.dl_target.take()) {
                (true, Some((p, expect))) => {
                    let got = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                    let name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    if expect > 0 && got >= expect {
                        self.status = format!("downloaded {name} ({})", fmt_size(got));
                        // Shard 1 of a split model just landed — make sure its
                        // folder gets the n-gram table linked in as shard 2.
                        if name.to_lowercase().contains("-00001-of-") {
                            if let Some(dir) = p.parent() {
                                if let Some(msg) = self.ensure_ngram_link(dir) {
                                    self.status = msg;
                                }
                            }
                        }
                    } else {
                        self.status = format!(
                            "{name}: ended at {} of {} — click Download again to resume",
                            fmt_size(got),
                            fmt_size(expect)
                        );
                    }
                }
                (true, None) => self.status = "download finished".into(),
                (_, _) => {
                    self.status = "download failed — click Download again to retry/resume".into()
                }
            }
        }
        if !self.dl_queue.is_empty() && self.dl_child.is_none() {
            self.pump_dl_queue();
        }
        if self.tab == Tab::Downloads
            && (self.dl_searching
                || self.dl_listing
                || self.dl_child.is_some()
                || !self.dl_queue.is_empty()
                || self.dl_ai_busy)
        {
            ui.ctx().request_repaint_after(Duration::from_millis(400));
        }

        // top bar: title + tabs
        egui::Panel::top("tabs").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("RustingStrata");
                ui.label(
                    egui::RichText::new(format!("v{APP_VERSION}"))
                        .small()
                        .color(egui::Color32::GRAY),
                );
                ui.separator();
                if ui.selectable_label(self.tab == Tab::Server, "Server").clicked() {
                    self.tab = Tab::Server;
                }
                if ui.selectable_label(self.tab == Tab::Calibrate, "Calibrate / Tuning").clicked() {
                    self.tab = Tab::Calibrate;
                }
                if ui.selectable_label(self.tab == Tab::Bench, "Bench").clicked() {
                    self.tab = Tab::Bench;
                }
                if ui.selectable_label(self.tab == Tab::Downloads, "Downloads").clicked() {
                    self.tab = Tab::Downloads;
                }
                if ui.selectable_label(self.tab == Tab::Settings, "Settings").clicked() {
                    self.tab = Tab::Settings;
                }
                ui.separator();
                let hm = HELP_MODE.load(std::sync::atomic::Ordering::Relaxed);
                if ui
                    .selectable_label(hm, "? Help")
                    .on_hover_text("Help mode: click any setting's label to see what it does.")
                    .clicked()
                {
                    HELP_MODE.store(!hm, std::sync::atomic::Ordering::Relaxed);
                    if !hm {
                        if let Ok(mut g) = HELP_CLICK.lock() {
                            *g = None;
                        }
                    }
                }
            });
        });

        // Unsaved-settings warning: dropdowns and other grid controls change
        // settings in memory only; compare against the last-saved snapshot and
        // let the user decide when to write. Clicking saves immediately.
        let settings_dirty = self.settings != self.saved_settings;
        // bottom status bar
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if settings_dirty {
                    let resp = ui.add(egui::Button::new(
                        egui::RichText::new("⚠ unsaved changes — click to save")
                            .color(egui::Color32::from_rgb(235, 170, 60)),
                    )).on_hover_text(
                        "Settings were changed since the last save (dropdowns and other controls don't auto-save). Click to write them to strata-gui.json now.",
                    );
                    if resp.clicked() {
                        self.save_settings();
                        self.status = "settings saved".into();
                    }
                }
                ui.label(&self.status);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(engine) = resolve_engine(&self.settings) {
                        ui.label(
                            egui::RichText::new(format!("engine: {}", engine.display()))
                                .small()
                                .color(egui::Color32::GRAY),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("engine exe not found")
                                .small()
                                .color(egui::Color32::RED),
                        );
                    }
                });
            });
        });

        // central panel per tab
        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Server => {
                egui::ScrollArea::vertical().show(ui, |ui| self.server_tab(ui));
            }
            Tab::Calibrate => self.calibrate_tab(ui),
            Tab::Bench => self.bench_tab(ui),
            Tab::Downloads => self.downloads_tab(ui),
            Tab::Settings => self.settings_tab(ui),
        });

        // help-mode popup (opened by clicking a setting label while "? Help" is on)
        let queued = HELP_CLICK.lock().map(|g| g.clone()).unwrap_or(None);
        if let Some((name, desc)) = queued {
            let mut open = true;
            egui::Window::new("Help")
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .resizable(false)
                .collapsible(false)
                .default_width(430.0)
                .open(&mut open)
                .show(ui.ctx(), |ui| {
                    ui.heading(&name);
                    ui.separator();
                    ui.label(&desc);
                });
            if !open {
                if let Ok(mut g) = HELP_CLICK.lock() {
                    *g = None;
                }
            }
        }
    }
}

impl StrataApp {
    fn server_tab(&mut self, ui: &mut egui::Ui) {
        // models folder row
        ui.horizontal(|ui| {
            ui.label("Models folder:");
            let mut dir = self.settings.models_dir.clone();
            ui.add_enabled(false, egui::TextEdit::singleline(&mut dir).desired_width(360.0));
            ui.label(egui::RichText::new(&self.settings.models_dir).monospace());
            if ui.button("Change…").clicked() {
                if let Some(d) = rfd::FileDialog::new()
                    .set_title("Choose models folder")
                    .pick_folder()
                {
                    self.settings.models_dir = d.to_string_lossy().to_string();
                    self.refresh_models();
                    self.save_settings();
                    self.status = format!("models folder → {}", self.settings.models_dir);
                }
            }
            if ui.button("⟳ Refresh").clicked() {
                self.refresh_models();
            }
            ui.label(format!("{} model(s)", self.models.len()));
        });
        ui.add_space(4.0);

        // model picker
        ui.horizontal(|ui| {
            ui.label("Model:");
            self.model_picker(ui, "srv_model");
        });
        // alias + vision sidecar live with the model picker so every framed section
        // below tiles two-per-row (v0.3.29).
        ui.horizontal(|ui| {
            help_label(ui, "alias", "Model name reported in /v1/models and in replies (--alias), whatever file is loaded — clients keep working when you swap models. Empty = use the file name.");
            ui.text_edit_singleline(&mut self.settings.alias);
            ui.add_space(16.0);
            help_label(ui, "Vision (mmproj)", "--mmproj: the projector for image support. '(auto)' = engine default — an mmproj*.gguf sitting next to the model file. Pick one explicitly if it lives in another folder.");
            let mm_list = self.side_mm.clone();
            let mut mopts: Vec<String> = vec!["(auto)".into(), "(none)".into()];
            for r in &mm_list {
                if !mopts.contains(r) {
                    mopts.push(r.clone());
                }
            }
            let mrefs: Vec<&str> = mopts.iter().map(|o| o.as_str()).collect();
            Self::combo_choice(ui, "srv_mmproj", &mut self.settings.mmproj_file, &mrefs);
        });
        ui.add_space(6.0);

        // ---- v0.3.29 tiling: every section is a framed box, two per row --------
        let model_max = self.selected_ctx_limit();
        let kv_opts = kv_options(&self.engine_version);
        // K/V split overrides (engine >= 1.4.0): each half may deviate from the
        // unified kv setting; "(same as KV)" passes no --k/--v flag.
        let kv_split_ok = engine_ver_at_least(&self.engine_version, 1, 4, 0);
        let jinja_ok = engine_ver_at_least(&self.engine_version, 1, 8, 4);
        let kv_half_opts = kv_half_options();
        // Sidecar lists are cached state, refreshed only by ⟳ Refresh / folder change.
        let side_mtp = self.side_mtp.clone();

        // Row 1 — KV cache: unified setting | per-half overrides -----------------
        let kv_help = "KV-cache quantization (--kv): q8 ≈ half the memory of f16 with negligible quality loss; q4/q2 and the turbo modes save more memory but trade quality at depth. turbo3 needs engine 1.8.1+; the wider turbo set (turbo2, turbo3-2, turbo4, turbo4-2, turbo4-3) needs 1.8.2+. All CUDA/Vulkan. Composite names pair a K and a V half — the group on the right overrides each half on its own.";
        let k_real = kv_split_ok && !self.settings.kv_k.trim().is_empty() && self.settings.kv_k.trim() != KV_SAME;
        let v_real = kv_split_ok && !self.settings.kv_v.trim().is_empty() && self.settings.kv_v.trim() != KV_SAME;
        {
            let s = &mut self.settings;
            ui.columns(2, |cols| {
                // LEFT — unified setting for both halves
                cols[0].group(|ui| {
                    ui.strong("KV cache (both halves)").on_hover_text(kv_help);
                    if k_real && v_real {
                        ui.label(egui::RichText::new("not in use — K and V are overridden on the right").color(egui::Color32::GRAY));
                    } else {
                        ui.label(egui::RichText::new(format!("In use: {}", s.kv.trim())).strong());
                    }
                    ui.add_enabled_ui(!(k_real && v_real), |ui| {
                        Self::combo_choice(ui, "srv_kv", &mut s.kv, &kv_opts);
                    });
                });
                // RIGHT — per-half overrides
                cols[1].group(|ui| {
                    ui.strong("K / V override (per half)").on_hover_text("Type for just the K (key) and/or V (value) half of the KV cache (--k/--v, engine 1.4.0+): e.g. q8 keys with turbo4 values. \"(same as KV)\" = follow the left group; composite names like turbo4-3 stay in the unified dropdown.");
                    if kv_split_ok {
                        let k_eff = if k_real { s.kv_k.trim().to_string() } else { s.kv.trim().to_string() };
                        let v_eff = if v_real { s.kv_v.trim().to_string() } else { s.kv.trim().to_string() };
                        ui.label(egui::RichText::new(format!("Effective: K = {} · V = {}", k_eff, v_eff)).strong());
                        ui.horizontal(|ui| {
                            ui.label("K:");
                            Self::combo_choice(ui, "srv_kv_k", &mut s.kv_k, &kv_half_opts);
                            ui.label("V:");
                            Self::combo_choice(ui, "srv_kv_v", &mut s.kv_v, &kv_half_opts);
                        });
                    } else {
                        ui.label(egui::RichText::new("requires engine ≥ 1.4.0").color(egui::Color32::GRAY));
                    }
                });
            });
        }
        ui.add_space(6.0);

        // Row 2 — Sampling | Speculative decoding ---------------------------------
        let mut chosen_preset: Option<&'static str> = None;
        {
            let s = &mut self.settings;
            ui.columns(2, |cols| {
                cols[0].group(|ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Sampling — model performance").on_hover_text(
                            "How the model picks its next token. The preset fills every field below in one click.");
                        ui.add_space(16.0);
                        ui.label("Preset:");
                        let cur = s.sampling_preset.clone();
                        egui::ComboBox::from_id_salt("srv_preset")
                            .selected_text(if cur.is_empty() { "custom" } else { cur.as_str() })
                            .show_ui(ui, |ui| {
                                for p in SAMPLING_PRESETS {
                                    if ui.selectable_label(cur == p, p).clicked() {
                                        chosen_preset = Some(p);
                                    }
                                }
                            });
                    });
                    egui::Grid::new("srv_sampling")
                        .num_columns(4)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            help_label(ui, "temp", "Sampling temperature. Lower = focused and repeatable (coding), higher = varied and creative.");
                            ui.add(egui::DragValue::new(&mut s.temp).range(0.0..=2.0).speed(0.05));
                            help_label(ui, "top-k", "Only sample from the k most likely tokens each step; 0 = disabled.");
                            ui.add(egui::DragValue::new(&mut s.top_k).range(0..=200));
                            ui.end_row();

                            help_label(ui, "top-p", "Nucleus sampling: keep only enough top tokens to reach cumulative probability p; 1.0 = no cutoff.");
                            ui.add(egui::DragValue::new(&mut s.top_p).range(0.0..=1.0).speed(0.01));
                            help_label(ui, "presence", "Penalizes tokens already used in the reply — Qwen recommends 1.5 against loops. Needs temp > 0.");
                            ui.add(egui::DragValue::new(&mut s.presence_penalty).range(0.0..=3.0).speed(0.05));
                            ui.end_row();

                            help_label(ui, "repeat", "llama.cpp repeat_penalty: 1 = off, ~1.05-1.1 is typical. Needs temp > 0.");
                            ui.add(egui::DragValue::new(&mut s.repeat_penalty).range(0.5..=2.0).speed(0.01));
                            help_label(ui, "force sampling", "Pass --force-sampling: these settings win even when a client sends its own temperature or penalties.");
                            ui.checkbox(&mut s.force_sampling, "");
                            ui.end_row();
                        });
                });
                cols[1].group(|ui| {
                    ui.strong("Speculative decoding").on_hover_text(
                        "Two lossless decode speed-ups: MTP drafts from the model's draft head (--mtp), and context-lookup ngram drafts from your own conversation text (--spec-type). Output stays identical — only faster.");
                    ui.horizontal(|ui| {
                        help_label(ui, "MTP spec decode", "--mtp: speculative decoding with the model's MTP draft head — faster decode, identical output. Built-in head, or pick a sidecar GGUF below.");
                        ui.checkbox(&mut s.mtp, "");
                        ui.add_space(20.0);
                        help_label(ui, "drafts/step (0 = auto)", "Tokens --mtp drafts per step; 0 lets the engine use its calibrated default.");
                        ui.add(egui::DragValue::new(&mut s.mtp_drafts).range(0..=16));
                    });
                    ui.horizontal(|ui| {
                        help_label(ui, "MTP head file", "--mtp-model: standalone MTP/DFlash draft-head GGUF (e.g. downloaded via the Downloads tab). Picking one implies --mtp; '(off)' passes nothing.");
                        let mut hopts: Vec<String> = vec!["(off)".into()];
                        for r in &side_mtp {
                            if !hopts.contains(r) {
                                hopts.push(r.clone());
                            }
                        }
                        let hrefs: Vec<&str> = hopts.iter().map(|o| o.as_str()).collect();
                        Self::combo_choice(ui, "srv_mtp_head", &mut s.mtp_head_file, &hrefs);
                    });
                    ui.horizontal(|ui| {
                        help_label(ui, "spec decode", "--spec-type: context-lookup speculative decoding — drafts from your own conversation text, no draft model, no extra VRAM, lossless output. 'ngram-mod' won your spec calibration (~2.5x decode on the test corpus). none = off.");
                        Self::combo_choice(ui, "srv_spec", &mut s.spec_type, &["none", "suffix", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"]);
                        ui.add_space(20.0);
                        help_label(ui, "spec drafts/step (0 = 16)", "--spec-draft-n-max: max tokens drafted & verified per step. Real-traffic acceptance was ~28% at 16 — lower values waste fewer verification steps when drafts miss; raise toward 16 on repetitive content where hits are frequent.");
                        ui.add(egui::DragValue::new(&mut s.spec_draft_n_max).range(0..=16));
                    });
                });
            });
        }
        if let Some(p) = chosen_preset {
            if p != self.settings.sampling_preset {
                apply_sampling_preset(&mut self.settings, p);
                self.save_settings();
                self.status = format!("sampling preset → {p}");
            }
        }
        ui.add_space(6.0);

        // Row 3 — Runtime & resources (+ HIP RTC dll) | Server / API --------------
        let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0);
        let mut jinja_changed = false;
        let mut hip_pick = false;
        {
            let s = &mut self.settings;
            ui.columns(2, |cols| {
                cols[0].group(|ui| {
                    ui.strong("Runtime & resources").on_hover_text(
                        "How the engine uses this PC: backend, GPU offload, threads, memory placement and the ROCm runtime dll.");
                    egui::Grid::new("srv_runtime")
                        .num_columns(4)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            help_label(ui, "ctx", "Maximum context window in tokens (--ctx). Bigger windows hold more conversation, but the KV cache grows with them — at 262144 with q4 kv that's already a serious memory commitment.");
                            Self::ctx_combo(ui, "srv_ctx", &mut s.ctx, model_max);
                            help_label(ui, "backend", "Compute backend (--backend). vulkan is what works on your RX 9070 XT; cuda/hip need those SDKs; auto picks the best available.");
                            Self::combo_choice(ui, "srv_backend", &mut s.backend, &["auto", "cuda", "vulkan", "hip"]);
                            ui.end_row();

                            help_label(ui, "GPU", "Offload the model to the GPU (--gpu). Without it everything runs on CPU — dramatically slower.");
                            ui.checkbox(&mut s.gpu, "");
                            help_label(ui, "cpu threads", &format!(
                                "--threads: CPU threads for expert work (this PC has {ncpu} logical cores). 0 = engine default (all cores). Lower it to leave cores free for the rest of the PC — e.g. {} leaves 2.",
                                ncpu.saturating_sub(2)
                            ));
                            ui.add(egui::DragValue::new(&mut s.threads).range(0..=256));
                            ui.end_row();

                            help_label(ui, "kv → RAM", "Keep the KV cache of every attention layer in host RAM instead of VRAM (STRATA_KV_HOST=all); the freed VRAM goes to expert slots. The engine's docs tie this to its CUDA path — on Vulkan it may be ignored; toggle it and compare speeds to test.");
                            ui.checkbox(&mut s.kv_host, "");
                            help_label(ui, "prefill chunk", "Prefill chunk size in tokens (engine --chunk). Larger chunks improve GPU utilization during prompt processing; 'dynamic' uses the prompt's own buffer in the expert arena. Empty/auto = engine default (calibrated, else 4096).");
                            Self::combo_choice(ui, "srv_chunk", &mut s.chunk, &["auto", "dynamic", "2048", "4096", "8192", "16384"]);
                            ui.end_row();
                        });
                    // HIP RTC dll — moved into this box (v0.3.29); the folder pick
                    // itself runs after the borrow scope via the hip_pick flag.
                    ui.horizontal(|ui| {
                        help_label(ui, "HIP RTC dll", "Full path to a hiprtc*.dll when your ROCm/TheRock dist is newer than the engine's built-in probe list (TheRock 10.x ships hiprtc0717.dll, the engine probes ≤0702). Passed as STRATA_HIPRTC to every engine launch. Empty = engine default probing.");
                        ui.add(egui::TextEdit::singleline(&mut s.hiprtc_path).desired_width(240.0));
                        if ui.button("Browse…").clicked() {
                            hip_pick = true;
                        }
                    });
                });
                cols[1].group(|ui| {
                    ui.strong("Server / API").on_hover_text(
                        "The OpenAI-compatible endpoint: address, slots, lifecycle and auth.");
                    ui.horizontal(|ui| {
                        help_label(ui, "addr", "Address:port the OpenAI-compatible server listens on (--addr).");
                        ui.add(egui::TextEdit::singleline(&mut s.addr).desired_width(200.0));
                    });
                    egui::Grid::new("srv_server")
                        .num_columns(4)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            help_label(ui, "parallel", "Simultaneous request slots (--parallel). Each slot gets its own slice of ctx tokens plus extra KV memory; 1 is right for single-user.");
                            ui.add(egui::DragValue::new(&mut s.parallel).range(1..=64));
                            help_label(ui, "auto-unload (s)", "Free the model from VRAM/RAM after this many seconds without a chat request; the next request reloads it automatically. 0 = never unload.");
                            ui.add(egui::DragValue::new(&mut s.auto_unload).range(0..=86_400));
                            ui.end_row();

                            help_label(ui, "pretty log", "Render the engine's inline progress panel and live metrics instead of plain timestamped speed logs (--pretty).");
                            ui.checkbox(&mut s.pretty, "");
                            help_label(ui, "warm start", "Persistent disk cache (--prompt-cache) so long conversations skip the multi-minute cold re-prefill after restarts, model switches or idle unload. Stored under Cache home; delete that folder to clear it.");
                            ui.checkbox(&mut s.prompt_cache, "");
                            ui.end_row();

                            help_label(ui, "api key", "Passed to the engine as STRATA_API_KEY — if set, API clients must present it. Leave empty for local no-auth use.");
                            ui.add(egui::TextEdit::singleline(&mut s.api_key).desired_width(140.0));
                            help_label(ui, "alias", "Model name reported in /v1/models and in replies (--alias), whatever file is loaded — clients keep working when you swap models. Empty = use the file name.");
                            ui.add(egui::TextEdit::singleline(&mut s.alias).desired_width(140.0));
                            ui.end_row();
                        });
                    if s.prompt_cache && !s.cache_home.trim().is_empty() {
                        ui.label(egui::RichText::new(format!("  cache -> {}/prompt_cache", s.cache_home.trim())).small().weak());
                    }
                    if jinja_ok {
                        ui.horizontal(|ui| {
                            help_label(ui, "jinja template", "--jinja: build prompts with the model's own Jinja chat template exactly as written in the GGUF, through the Jinja engine instead of the built-in renderer. Tool calls and thinking still follow the model family's format. Off = built-in renderer.");
                            if ui.checkbox(&mut s.jinja, "").changed() {
                                jinja_changed = true;
                            }
                        });
                    }
                });
            });
        }
        if jinja_changed {
            self.save_settings();
            self.status = format!(
                "jinja template -> {}",
                if self.settings.jinja { "on" } else { "off" }
            );
        }
        if hip_pick {
            if let Some(d) = rfd::FileDialog::new()
                .set_title("Choose the ROCm/TheRock bin folder (contains hiprtc*.dll)")
                .pick_folder()
            {
                // auto-detect: highest-versioned hiprtc*.dll in the folder, builtins excluded
                let mut best: Option<(u64, std::path::PathBuf)> = None;
                if let Ok(rd) = std::fs::read_dir(&d) {
                    for e in rd.flatten() {
                        let p = e.path();
                        let name = p
                            .file_name()
                            .map(|n| n.to_string_lossy().to_lowercase())
                            .unwrap_or_default();
                        if !name.starts_with("hiprtc")
                            || !name.ends_with(".dll")
                            || name.contains("builtins")
                        {
                            continue;
                        }
                        let v: u64 = name[6..name.len() - 4].parse().unwrap_or(0);
                        if best.as_ref().map(|(bv, _)| v > *bv).unwrap_or(true) {
                            best = Some((v, p));
                        }
                    }
                }
                match best {
                    Some((_, p)) => {
                        self.settings.hiprtc_path = p.to_string_lossy().to_string();
                        self.save_settings();
                        self.status = format!("HIP RTC dll → {}", self.settings.hiprtc_path);
                    }
                    None => self.status = format!("no hiprtc*.dll found in {}", d.display()),
                }
            }
        }
        ui.add_space(6.0);

        // action buttons
        ui.horizontal(|ui| {
            let running = self.server.running;
            if ui
                .add_enabled(!running, egui::Button::new("▶ Start server"))
                .clicked()
            {
                self.start_server();
            }
            if ui
                .add_enabled(running, egui::Button::new("■ Stop"))
                .clicked()
            {
                self.server.stop();
                self.status = "server stopped".into();
            }
            // Unload works via HTTP even when Stop is greyed out (e.g. after a
            // crash-restart left the GUI without the engine's process handle).
            let reachable = self.stats.is_some();
            let unload_btn = ui.add_enabled(reachable, egui::Button::new("⏏ Unload model"));
            if unload_btn.on_hover_text(
                "Frees the loaded model from RAM/VRAM (POST /api/unload, engine 1.6.1+). The server keeps running; the next chat reloads it.",
            ).clicked() {
                let addr = self.settings.addr.trim().to_string();
                if http_post_unload(&addr) {
                    self.unload_pending = true;
                    self.unload_requested_at = Some(std::time::Instant::now());
                    self.status = "unload requested — waiting for confirmation…".into();
                } else {
                    self.status = "could not reach the server to unload".into();
                }
            }
            if ui.button("Open chat page").clicked() {
                self.open_chat();
            }
            ui.separator();
            ui.colored_label(
                if running {
                    egui::Color32::from_rgb(90, 200, 120)
                } else {
                    egui::Color32::GRAY
                },
                if running { "● running" } else { "○ stopped" },
            );
            if !self.server.note.is_empty() && !running {
                ui.label(&self.server.note);
            }
        });
        ui.add_space(6.0);

        // existing-server detection
        ui.horizontal(|ui| {
            if ui.button("⟳ Check for running server").clicked() {
                self.probe_server();
            }
            let color = if self.server_probe.starts_with("A server") {
                egui::Color32::from_rgb(90, 200, 120)
            } else {
                egui::Color32::GRAY
            };
            ui.colored_label(color, self.server_probe.as_str());
        });
        ui.add_space(6.0);

        // live engine stats — polled from the running server's /api/stats endpoint
        if let Some(st) = self.stats.clone() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Context:");
                    let frac = if st.ctx > 0 {
                        (st.ctx_used as f32 / st.ctx as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(260.0)
                            .text(format!("{} / {} tok", st.ctx_used, st.ctx)),
                    );
                    if st.loading {
                        ui.colored_label(egui::Color32::YELLOW, "loading model…");
                    } else if st.busy > 0 {
                        ui.colored_label(egui::Color32::from_rgb(90, 200, 120), "generating…");
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("model: {}", st.model))
                                .small()
                                .color(egui::Color32::GRAY),
                        );
                    });
                });
                ui.horizontal(|ui| {
                    let dec = if st.live_decode > 0.5 {
                        format!("{:.1} tok/s", st.live_decode)
                    } else if st.last_decode_tps > 0.5 {
                        format!("{:.1} tok/s (last request)", st.last_decode_tps)
                    } else {
                        "—".to_string()
                    };
                    ui.label(format!("Decode: {dec}"));
                    ui.separator();
                    let pre = if st.last_prefill_tps > 0.5 {
                        format!("{:.0} tok/s (last request)", st.last_prefill_tps)
                    } else {
                        "—".to_string()
                    };
                    ui.label(format!("Prefill: {pre}"));
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{} req · up {} min",
                            st.requests,
                            st.uptime_s / 60
                        ))
                        .small()
                        .color(egui::Color32::GRAY),
                    );
                });
                // PER-REQUEST TABLE (owner, 2026-12-12; Excel-style grid v0.3.25): one row per
                // completed request with its tokens in/out and both rates. egui_extras'
                // TableBuilder puts header and body on ONE shared column layout — no more drift
                // when the scrollbar appears (the old fixed-width cells shifted by the scrollbar
                // width) — plus striped rows for a proper grid look. Same plausibility guards as
                // before: a KV-cache hit makes prefill_ms ~0 and the raw rate nonsense, so those
                // cells show "—".
                if !st.recent_reqs.is_empty() {
                    ui.add_space(4.0);
                    TableBuilder::new(ui)
                        .striped(true)
                        .max_scroll_height(235.0)
                        .column(Column::exact(62.0)) // time
                        .column(Column::initial(150.0)) // in (incl. "+N new" suffix)
                        .column(Column::exact(48.0)) // out
                        .column(Column::initial(92.0)) // decode tok/s
                        .column(Column::initial(97.0)) // prefill tok/s
                        .column(Column::remainder()) // hit % — absorbs leftover width
                        .header(18.0, |mut header| {
                            for h in ["time", "in", "out", "decode tok/s", "prefill tok/s", "hit %"] {
                                header.col(|ui| {
                                    ui.colored_label(
                                        egui::Color32::GRAY,
                                        egui::RichText::new(h).small(),
                                    );
                                });
                            }
                        })
                        .body(|mut body| {
                            for r in st.recent_reqs.iter() {
                                let when = chrono::DateTime::<chrono::Local>::from(
                                    std::time::UNIX_EPOCH + Duration::from_secs(r.at),
                                )
                                .format("%H:%M:%S")
                                .to_string();
                                // IN: the whole prompt; when part of it was a cache hit, name
                                // the new tokens the prefill rate is computed from.
                                let uncached = r.prompt_tokens.saturating_sub(r.cached_tokens);
                                let inp = if uncached < r.prompt_tokens {
                                    format!("{} (+{} new)", r.prompt_tokens, uncached)
                                } else {
                                    format!("{}", r.prompt_tokens)
                                };
                                let out_s = format!("{}", r.completion_tokens);
                                let dec = if r.decode_ms > 1.0 {
                                    format!(
                                        "{:.1}",
                                        r.completion_tokens as f64 / (r.decode_ms / 1000.0)
                                    )
                                } else {
                                    "—".to_string()
                                };
                                let pre = if r.prefill_ms >= 5.0 && uncached >= 16 {
                                    let rate = uncached as f64 / (r.prefill_ms / 1000.0);
                                    if rate <= 20_000.0 {
                                        format!("{:.0}", rate)
                                    } else {
                                        "—".to_string()
                                    }
                                } else {
                                    "—".to_string()
                                };
                                // Draft-hit % for this request (poller-derived; "—" when the
                                // row predates the GUI connecting or nothing was proposed).
                                let hit = match r.hit_pct {
                                    Some(h) => format!("{:.0}%", h),
                                    None => "—".to_string(),
                                };
                                body.row(19.0, |mut row| {
                                    row.col(|ui| { ui.label(&when); });
                                    row.col(|ui| { ui.label(&inp); });
                                    row.col(|ui| { ui.label(&out_s); });
                                    row.col(|ui| { ui.label(&dec); });
                                    row.col(|ui| { ui.label(&pre); });
                                    row.col(|ui| { ui.label(&hit); });
                                });
                            }
                        });
                }
            });
            ui.add_space(6.0);
        }

        // engine update (GitHub releases): --check only reports; update replaces
        // the binary and keeps the old one as <name>.old
        ui.horizontal(|ui| {
            ui.label("Engine:");
            let ver = if self.engine_version.is_empty() {
                "?".to_string()
            } else {
                self.engine_version.clone()
            };
            ui.label(&ver);
            // No live TCP probe per frame: stats.is_some() reflects the background
            // poller's reachability (free), server_listening is the cached result
            // of the last "Check for running server" click.
            let engines_busy = self.server.running
                || self.calib.running
                || self.bench.running
                || self.stats.is_some()
                || self.server_listening;
            if ui
                .add_enabled(!self.upd.running, egui::Button::new("Check for updates"))
                .clicked()
            {
                self.start_update(false);
            }
            // Green when a check found a newer release (v0.3.25).
            let upd_btn = if self.update_available {
                egui::Button::new(egui::RichText::new("Update engine").strong())
                    .fill(egui::Color32::from_rgb(35, 134, 54))
            } else {
                egui::Button::new("Update engine")
            };
            let mut upd_resp = ui.add_enabled(!self.upd.running && !engines_busy, upd_btn);
            upd_resp = if engines_busy {
                upd_resp.on_hover_text(
                    "Stop the server / bench / calibration first — the engine exe is in use.",
                )
            } else if self.update_available {
                upd_resp.on_hover_text("A newer engine release is available — click to update.")
            } else {
                upd_resp.on_hover_text(
                    "Replaces the engine binary with the newest GitHub release (old one kept as .old).",
                )
            };
            if upd_resp.clicked() {
                self.start_update(true);
            }
            if self.upd.running {
                ui.colored_label(egui::Color32::YELLOW, "working…");
            }
        });
        ui.add_space(6.0);

        // (The server log panel used to live here. Removed in v0.3.6: since the
        // crash-isolation fix the server spawns with null stdio, so it could never
        // show anything — it rendered as a stray empty box at the bottom of the tab.)
    }

    fn calibrate_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Model:");
            self.model_picker(ui, "cal_model");
        });
        ui.add_space(6.0);

        let model_max = self.selected_ctx_limit();
        let kv_opts = kv_options(&self.engine_version);
        let s = &mut self.settings;
        egui::Grid::new("cal_opts")
            .num_columns(6)
            .spacing([14.0, 6.0])
            .show(ui, |ui| {
                help_label(ui, "ctx", "GPU context length used while measuring, and assumed for the results (--ctx — same idea as the server tab, but for calibration runs).");
                Self::ctx_combo(ui, "cal_ctx", &mut s.cal_ctx, model_max);
                help_label(ui, "kv", "KV-cache quantization (--kv): q8 ≈ half the memory of f16 with negligible quality loss; q4/q2 and the turbo modes save more memory but trade quality at depth. turbo3 needs engine 1.8.1+; the wider turbo set (turbo2, turbo3-2, turbo4, turbo4-2, turbo4-3) needs 1.8.2+. All CUDA/Vulkan.");
                Self::combo_choice(ui, "cal_kv", &mut s.cal_kv, &kv_opts);
                help_label(ui, "backend", "Compute backend (--backend). vulkan is what works on your RX 9070 XT; cuda/hip need those SDKs; auto picks the best available.");
                Self::combo_choice(ui, "cal_backend", &mut s.cal_backend, &["auto", "cuda", "vulkan", "hip"]);
                ui.end_row();

                help_label(ui, "device", "GPU index for calibration — or several comma-separated (0,1) to calibrate the layer split across those GPUs.");
                ui.text_edit_singleline(&mut s.cal_device);
                help_label(ui, "spec search", "Runs `calibrate spec`: measures every combination of spec type, draft count and n-gram size on each task corpus and stores the best per task in the tuning file. This is how 'ngram-mod' was picked for your model.");
                ui.checkbox(&mut s.cal_spec, "");
                ui.label("");
                ui.label("");
                ui.end_row();
            });


        // Expert RAM/VRAM split testing controls
        egui::Grid::new("cal_expert_split")
            .num_columns(4)
            .spacing([14.0, 6.0])
            .show(ui, |ui| {
                help_label(ui, "cpu frac", "CPU share of missing prefill experts (0.0–1.0). Lower = more GPU work, higher = offload more to CPU threads. Empty = engine adapts automatically.");
                ui.label(":");
                let mut frac_str = s.cal_cpu_frac.map(|f| format!("{:.2}", f)).unwrap_or_default();
                if ui.add(egui::TextEdit::singleline(&mut frac_str).desired_width(60.0)).changed() {
                    s.cal_cpu_frac = frac_str.trim().parse::<f64>().ok();
                }
                ui.end_row();

                help_label(ui, "prefill cpu", "Compute missing experts on CPU during prefill. Can change prompt numerics but may improve throughput when VRAM is tight.");
                ui.label(":");
                ui.checkbox(&mut s.cal_prefill_cpu, "");
                ui.end_row();
            });
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            let running = self.calib.running;
            if ui
                .add_enabled(!running, egui::Button::new("▶ Run calibration"))
                .clicked()
            {
                self.start_calibrate();
            }
            if ui
                .add_enabled(running, egui::Button::new("■ Stop"))
                .clicked()
            {
                self.calib.stop();
                self.status = "calibration stopped".into();
            }
            if ui
                .add_enabled(!running, egui::Button::new("Check Vulkan pipelines"))
                .clicked()
            {
                self.start_check();
            }
            if ui.button("Open tuning folder").clicked() {
                self.open_tuning_folder();
            }
            if ui.button("⟳ Refresh list").clicked() {
                self.tuning_files = scan_tuning_files(&self.settings.cache_home);
            }
            ui.separator();
            ui.colored_label(
                if running {
                    egui::Color32::from_rgb(90, 200, 120)
                } else {
                    egui::Color32::GRAY
                },
                if running { "● running" } else { "○ idle" },
            );
        });
        ui.add_space(6.0);

        // tuning files
        ui.heading("Tuning files");
        if self.tuning_files.is_empty() {
            ui.label("None yet — run a calibration to generate one.");
        } else {
            for (p, size, mt) in &self.tuning_files {
                ui.horizontal(|ui| {
                    ui.label(
                        p.file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_default(),
                    );
                    ui.label(
                        egui::RichText::new(format!("{:.0} KiB", *size as f64 / 1024.0))
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                    ui.label(
                        egui::RichText::new(fmt_time(mt)).small().color(egui::Color32::GRAY),
                    );
                });
            }
        }
        ui.add_space(6.0);

        // log
        let lines = self.calib.lines(LOG_SHOWN);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .show_rows(ui, 15.0, lines.len(), |ui, range| {
                    for line in &lines[range] {
                        ui.monospace(line);
                    }
                });
        });
    }

    fn bench_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Model:");
            self.model_picker(ui, "bench_model");
        });
        ui.add_space(6.0);

        let model_max = self.selected_ctx_limit();
        let kv_opts = kv_options(&self.engine_version);
        let s = &mut self.settings;
        // Older configs predate this field — normalize so the combo always has a valid pick.
        if s.bench_kv.trim().is_empty() {
            s.bench_kv = "f16".into();
        }
        egui::Grid::new("bench_opts")
            .num_columns(6)
            .spacing([14.0, 6.0])
            .show(ui, |ui| {
                help_label(ui, "prompt lens (pp)", "Comma-separated prompt lengths to measure prefill (prompt-processing) speed at, e.g. 512,4096.");
                ui.text_edit_singleline(&mut s.bench_pp);
                help_label(ui, "decode (tg)", "Tokens generated per decode measurement (--tg).");
                ui.add(egui::DragValue::new(&mut s.bench_tg).range(1..=4096));
                help_label(ui, "reps", "How many times each measurement is repeated — more reps = steadier numbers, longer run.");
                ui.add(egui::DragValue::new(&mut s.bench_reps).range(1..=20));
                ui.end_row();

                help_label(ui, "ctx", "Context length the bench runs at (the KV cache size for the measurement).");
                Self::ctx_combo(ui, "bench_ctx", &mut s.bench_ctx, model_max);
                help_label(ui, "backend", "Compute backend (--backend). vulkan is what works on your RX 9070 XT; cuda/hip need those SDKs; auto picks the best available.");
                Self::combo_choice(ui, "bench_backend", &mut s.bench_backend, &["auto", "cuda", "vulkan", "hip"]);
                help_label(ui, "GPU", "Offload the model to the GPU (--gpu). Without it everything runs on CPU — dramatically slower.");
                ui.checkbox(&mut s.bench_gpu, "");
                ui.end_row();

                help_label(ui, "MTP drafts", "--mtp N: speculative decoding with the model's MTP head, N drafts per step. Empty = engine default (calibrated, else off); 0 = force off for a clean baseline. A picked MTP head file (Server tab) is passed as --mtp-model automatically.");
                let mut mtp_str = s.bench_mtp.map(|n| n.to_string()).unwrap_or_default();
                if ui.add(egui::TextEdit::singleline(&mut mtp_str).desired_width(60.0)).changed() {
                    let t = mtp_str.trim().to_string();
                    s.bench_mtp = if t.is_empty() { None } else { t.parse::<u32>().ok() };
                }
                help_label(ui, "kv cache", "KV-cache quantization for the run (--kv): q8 ≈ half the memory of f16; q4/q2 and the turbo modes save more but trade quality. Compare speed across formats.");
                Self::combo_choice(ui, "bench_kv", &mut s.bench_kv, &kv_opts);
                help_label(ui, "chunk", "Prefill chunk in tokens (--chunk). Empty/auto = engine default (calibrated, else 4096); 'dynamic' or a count like 2048.");
                ui.add(egui::TextEdit::singleline(&mut s.bench_chunk).desired_width(80.0));
                ui.end_row();

                help_label(ui, "prefill cpu", "--prefill-cpu: compute experts missing from VRAM on CPU during prefill. Can change prompt numerics.");
                ui.checkbox(&mut s.bench_prefill_cpu, "");
                help_label(ui, "cpu frac", "Fixed CPU share of missing prefill experts 0.0–1.0 (--cpu-frac). Empty = engine adapts automatically.");
                let mut cf_str = s.bench_cpu_frac.map(|f| format!("{:.2}", f)).unwrap_or_default();
                if ui.add(egui::TextEdit::singleline(&mut cf_str).desired_width(60.0)).changed() {
                    s.bench_cpu_frac = cf_str.trim().parse::<f64>().ok();
                }
                help_label(ui, "kv → RAM", "Same switch as the Server tab (STRATA_KV_HOST=all): KV cache lives in host RAM, freed VRAM goes to expert slots. Shared state — toggling here also affects server starts.");
                ui.checkbox(&mut s.kv_host, "");
                ui.end_row();
            });
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            let running = self.bench.running;
            if ui
                .add_enabled(!running, egui::Button::new("▶ Run bench"))
                .clicked()
            {
                self.start_bench();
            }
            if ui
                .add_enabled(running, egui::Button::new("■ Stop"))
                .clicked()
            {
                self.bench.stop();
                self.status = "bench stopped".into();
            }
            ui.separator();
            ui.colored_label(
                if running {
                    egui::Color32::from_rgb(90, 200, 120)
                } else {
                    egui::Color32::GRAY
                },
                if running { "● running" } else { "○ idle" },
            );
        });
        ui.add_space(6.0);

        let lines = self.bench.lines(LOG_SHOWN);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .show_rows(ui, 15.0, lines.len(), |ui, range| {
                    for line in &lines[range] {
                        ui.monospace(line);
                    }
                });
        });
    }

    fn downloads_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Download models from Hugging Face");
        ui.label(
            egui::RichText::new(
                "Search HF for a repo (e.g. Qwen4-35B-A3B), pick one, filter by file type and \
                 quant, then download. Files land in your models folder.",
            )
            .small()
            .color(egui::Color32::GRAY),
        );

        // active download: progress + cancel (full width, always visible)
        let mut do_cancel = false;
        if self.dl_child.is_some() {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let (name, cur, expect) = match &self.dl_target {
                    Some((pth, e)) => (
                        pth.file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_default(),
                        std::fs::metadata(pth).map(|m| m.len()).unwrap_or(0),
                        *e,
                    ),
                    None => (String::new(), 0, 0),
                };
                ui.label(format!("Downloading {name}"));
                let frac = if expect > 0 {
                    (cur as f32 / expect as f32).min(1.0)
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(260.0)
                        .text(format!("{} / {}", fmt_size(cur), fmt_size(expect))),
                );
                if ui.button("Cancel").clicked() {
                    do_cancel = true;
                }
            });
        }
        if do_cancel {
            if let Some(mut c) = self.dl_child.take() {
                let _ = c.kill();
            }
            self.status = "download cancelled — partial file kept; Download resumes it".into();
        }

        ui.add_space(6.0);
        let folder_disp = self.download_dest_dir();
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!("Download folder: {}", folder_disp.display()))
                    .small()
                    .color(egui::Color32::GRAY),
            );
            ui.add_space(10.0);
            ui.label(egui::RichText::new("Family").small());
            ui.add(
                egui::TextEdit::singleline(&mut self.settings.dl_family)
                    .desired_width(160.0)
                    .hint_text("e.g. Qwen4-35B-A3B"),
            );
        });
        ui.label(
            egui::RichText::new(
                "Saved as <family>\\<quant or repo subfolder>\\<file> so quants stay side by side.",
            )
            .small()
            .color(egui::Color32::GRAY),
        );
        ui.add_space(4.0);

        // ---- left panel: search + results; right area: repo files
        let mut do_search = false;
        let mut sel_idx: Option<usize> = None;
        let mut do_refresh = false;
        let mut dl_idx: Option<usize> = None;

        egui::Panel::left("dl_search_panel")
            .resizable(true)
            .default_size(380.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Search");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.dl_query)
                            .desired_width(170.0)
                            .hint_text("Qwen4-35B-A3B"),
                    );
                    let busy = self.dl_searching || self.dl_listing;
                    if ui
                        .add_enabled(
                            !busy,
                            egui::Button::new(if self.dl_searching { "⟳ …" } else { "🔍 Search" }),
                        )
                        .clicked()
                    {
                        do_search = true;
                    }
                });
                ui.add_space(4.0);
                if self.dl_results.is_empty() && !self.dl_searching {
                    ui.label(
                        egui::RichText::new("Search Hugging Face for model repos.")
                            .italics()
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for (i, hit) in self.dl_results.iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(&hit.id).on_hover_text(&hit.id);
                            ui.label(
                                egui::RichText::new(format!("↓{}", hit.downloads))
                                    .small()
                                    .color(egui::Color32::GRAY),
                            );
                            if ui.small_button("Select").clicked() {
                                sel_idx = Some(i);
                            }
                        });
                    }
                });
            });

        // RIGHT: selected repo + filters + file list (remaining area)
        let repo = self.settings.dl_repo_sel.clone();
        if repo.is_empty() {
            ui.label(
                egui::RichText::new(
                    "No repo selected yet — search on the left and hit \"Select\".",
                )
                .italics()
                .color(egui::Color32::GRAY),
            );
        } else {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&repo).monospace().strong());
                let busy = self.dl_searching || self.dl_listing;
                if ui
                    .add_enabled(
                        !busy,
                        egui::Button::new(
                            if self.dl_listing { "⟳ listing…" } else { "⟳ Refresh" },
                        ),
                    )
                    .clicked()
                {
                    do_refresh = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Type");
                let kinds = [
                    "(all)",
                    "Engine",
                    "Vision (mmproj)",
                    "N-gram table",
                    "MTP / draft",
                    "Other",
                ];
                Self::combo_choice(ui, "dl_kind", &mut self.settings.dl_kind, &kinds);
                ui.add_space(8.0);
                ui.label("Quant");
                let mut quants: Vec<String> = vec!["(all)".into()];
                for f in &self.dl_files {
                    let name = f.path.rsplit('/').next().unwrap_or(f.path.as_str());
                    for q in quant_tags(name) {
                        if !quants.contains(&q) {
                            quants.push(q);
                        }
                    }
                }
                quants.sort();
                let refs: Vec<&str> = quants.iter().map(|s| s.as_str()).collect();
                Self::combo_choice(ui, "dl_quant", &mut self.settings.dl_quant, &refs);
            });

            let has_ngram = self
                .dl_files
                .iter()
                .any(|f| file_kind_label(&f.path) == "N-gram table");
            if has_ngram {
                ui.colored_label(
                    egui::Color32::from_rgb(235, 170, 60),
                    "ℹ N-gram table = shard 2. The GUI hard-links a local table into each \
                     quant folder automatically on download; otherwise rename to \
                     <model>-00002-of-00002.gguf and copy it next to that quant's shard 1.",
                );
            }

            // ---- recommended quant sets, sized against the detected GPU
            let mut set_idx: Option<usize> = None;
            let mut ask_ai = false;
            let mut clear_ai = false;
            let sets = build_quant_sets(&self.dl_files);
            let (vram, device) = self
                .stats
                .as_ref()
                .map(|s| (s.vram_total, s.device.clone()))
                .unwrap_or((0, String::new()));
            if !sets.is_empty() {
                ui.add_space(6.0);
                ui.separator();
                let gib = 1024.0 * 1024.0 * 1024.0;
                let vram_lbl = if vram > 0 {
                    format!("{:.0} GB", vram as f64 / gib)
                } else {
                    "?".to_string()
                };
                ui.label(
                    egui::RichText::new(if device.is_empty() {
                        "Recommended sets — start the server to detect your GPU".to_string()
                    } else {
                        format!("Recommended sets for {device} · {vram_lbl} VRAM")
                    })
                    .strong(),
                );
                // ★ = biggest set that still fits fully in VRAM (best quality/speed).
                let trophy = if vram > 0 {
                    let cap = (vram as f64 * 0.92) as u64;
                    sets.iter().rposition(|s| s.vram_bytes <= cap).unwrap_or(usize::MAX)
                } else {
                    usize::MAX
                };
                for (si, s) in sets.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if si == trophy {
                            ui.colored_label(egui::Color32::from_rgb(255, 200, 60), "★");
                        } else {
                            ui.label(" ");
                        }
                        ui.strong(&s.quant);
                        let mut sub = format!("{} on disk", fmt_size(s.total_bytes));
                        if s.engram {
                            sub += " · engram table stays in RAM";
                        }
                        ui.label(
                            egui::RichText::new(sub)
                                .small()
                                .color(egui::Color32::GRAY),
                        );
                        let (fit, col) = vram_fit(s.vram_bytes, vram);
                        ui.colored_label(col, fit);
                        let busy = self.dl_child.is_some() || !self.dl_queue.is_empty();
                        if ui
                            .add_enabled(
                                !busy && !self.dl_ai_busy,
                                egui::Button::new("⬇ Full set"),
                            )
                            .on_hover_text(format!(
                                "{} files: engine shards + mmproj + MTP head",
                                s.files.len()
                            ))
                            .clicked()
                        {
                            set_idx = Some(si);
                        }
                    });
                }
                ui.add_space(2.0);
                let ai_ready = self
                    .stats
                    .as_ref()
                    .map(|s| !s.device.is_empty())
                    .unwrap_or(false);
                if ui
                    .add_enabled(
                        ai_ready && !self.dl_ai_busy,
                        egui::Button::new(if self.dl_ai_busy {
                            "asking the model…"
                        } else {
                            "Ask AI which to pick"
                        }),
                    )
                    .on_hover_text(
                        "Ranks these sets for this machine using your running local model",
                    )
                    .clicked()
                {
                    ask_ai = true;
                }
                if !self.dl_ai_advice.is_empty() {
                    egui::CollapsingHeader::new("AI recommendation")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.label(&self.dl_ai_advice);
                            if ui.small_button("✕ clear").clicked() {
                                clear_ai = true;
                            }
                        });
                }
            }
            if let Some(si) = set_idx {
                if si < sets.len() {
                    self.start_set_download(&sets[si]);
                }
            }
            if ask_ai {
                let gib = 1024.0 * 1024.0 * 1024.0;
                let hw = match &self.stats {
                    Some(s) => format!(
                        "GPU: {} with {:.0} GB VRAM; system RAM {:.0} GB.",
                        s.device,
                        s.vram_total as f64 / gib,
                        s.ram_total as f64 / gib
                    ),
                    None => "Hardware unknown.".to_string(),
                };
                let mut lines = vec![format!(
                    "{hw} I want to download one quant set from the repo {} for general assistant + coding use.",
                    self.settings.dl_repo_sel
                )];
                for s in &sets {
                    let (fit, _) = vram_fit(s.vram_bytes, vram);
                    lines.push(format!(
                        "- {}: {} on disk, {} must sit in VRAM ({})",
                        s.quant,
                        fmt_size(s.total_bytes),
                        fmt_size(s.vram_bytes),
                        fit
                    ));
                }
                lines.push(
                    "Which set should I pick for this machine? Weigh speed vs quality and name the quant explicitly. 2-4 sentences.".to_string(),
                );
                self.start_ai_advice(lines.join("\n"));
            }
            if clear_ai {
                self.dl_ai_advice.clear();
            }

            ui.add_space(2.0);
            let ksel = self.settings.dl_kind.clone();
            let qsel = self.settings.dl_quant.clone();
            let fam = self.settings.dl_family.clone();
            let dest = self.download_dest_dir();
            egui::ScrollArea::vertical().show(ui, |ui| {
                for (i, f) in self.dl_files.iter().enumerate() {
                    let name = f.path.rsplit('/').next().unwrap_or(f.path.as_str());
                    if ksel != "(all)" && file_kind_label(&f.path) != ksel {
                        continue;
                    }
                    if qsel != "(all)" && !quant_tags(name).iter().any(|q| *q == qsel) {
                        continue;
                    }
                    ui.horizontal(|ui| {
                        ui.label(name).on_hover_text(&f.path);
                        ui.label(
                            egui::RichText::new(fmt_size(f.size))
                                .small()
                                .color(egui::Color32::GRAY),
                        );
                        let target = download_rel_path(&dest, &fam, f);
                        let local = std::fs::metadata(&target).ok();
                        let already = local
                            .as_ref()
                            .map_or(false, |m| f.size > 0 && m.len() >= f.size);
                        if let Some(m) = &local {
                            if already {
                                ui.colored_label(
                                    egui::Color32::from_rgb(90, 200, 120),
                                    "✓ local",
                                );
                            } else if m.len() > 0 {
                                ui.colored_label(
                                    egui::Color32::from_rgb(235, 170, 60),
                                    format!("{} so far", fmt_size(m.len())),
                                );
                            }
                        }
                        let busy = self.dl_child.is_some();
                        if ui
                            .add_enabled(
                                !busy && !already,
                                egui::Button::new(
                                    if already { "Downloaded" } else { "⬇ Download" },
                                ),
                            )
                            .clicked()
                        {
                            dl_idx = Some(i);
                        }
                    });
                }
            });
        }

        if do_search {
            self.start_search();
        }
        if let Some(i) = sel_idx {
            if i < self.dl_results.len() {
                let repo = self.dl_results[i].id.clone();
                self.start_tree(&repo);
            }
        }
        if do_refresh {
            let r = self.settings.dl_repo_sel.clone();
            self.start_tree(&r);
        }
        if let Some(i) = dl_idx {
            if i < self.dl_files.len() {
                let f = self.dl_files[i].clone();
                self.start_download(&f);
            }
        }
    }

    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        let mut dirty = false;
        ui.heading("Paths");
        ui.add_space(4.0);

        // engine exe
        ui.horizontal(|ui| {
            ui.label("Engine exe:");
            ui.text_edit_singleline(&mut self.settings.engine_path);
            if ui.button("Browse…").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .set_title("Choose the rustingstrata engine exe")
                    .add_filter("Executable", &["exe"])
                    .pick_file()
                {
                    // Refuse this app's own binary as the "engine": spawning it opens
                    // another GUI window (the 2026-12-14 recursion incident). The
                    // resolver guard already ignores such paths at runtime; refuse here
                    // too so the field never holds a silently-ignored value.
                    let running = std::env::current_exe().ok();
                    if is_gui_binary(&p) || running.as_deref() == Some(p.as_path()) {
                        self.status =
                            "that's the GUI itself — pick the rustingstrata engine exe".into();
                    } else {
                        self.settings.engine_path = p.to_string_lossy().to_string();
                        dirty = true;
                    }
                }
            }
        });
        let (engine_status, engine_color) = match resolve_engine(&self.settings) {
            Some(p) => (
                format!("✓ using {}", p.display()),
                egui::Color32::from_rgb(90, 200, 120),
            ),
            None => (
                "✗ engine exe not found — pick it above".to_string(),
                egui::Color32::RED,
            ),
        };
        ui.label(egui::RichText::new(engine_status).small().color(engine_color));
        ui.add_space(8.0);

        // models dir
        ui.horizontal(|ui| {
            ui.label("Models folder (read-only):");
            ui.text_edit_singleline(&mut self.settings.models_dir);
            if ui.button("Browse…").clicked() {
                if let Some(d) = rfd::FileDialog::new()
                    .set_title("Choose models folder")
                    .pick_folder()
                {
                    self.settings.models_dir = d.to_string_lossy().to_string();
                    dirty = true;
                }
            }
            if ui.button("⟳").clicked() {
                self.refresh_models();
            }
        });
        ui.add_space(8.0);

        // data home
        ui.horizontal(|ui| {
            ui.label("Data home (XDG_DATA_HOME):");
            ui.text_edit_singleline(&mut self.settings.data_home);
            if ui.button("Browse…").clicked() {
                if let Some(d) = rfd::FileDialog::new()
                    .set_title("Choose data folder")
                    .pick_folder()
                {
                    self.settings.data_home = d.to_string_lossy().to_string();
                    dirty = true;
                }
            }
        });
        ui.add_space(4.0);

        // cache home
        ui.horizontal(|ui| {
            ui.label("Cache home (XDG_CACHE_HOME):");
            ui.text_edit_singleline(&mut self.settings.cache_home);
            if ui.button("Browse…").clicked() {
                if let Some(d) = rfd::FileDialog::new()
                    .set_title("Choose cache folder")
                    .pick_folder()
                {
                    self.settings.cache_home = d.to_string_lossy().to_string();
                    dirty = true;
                }
            }
        });
        ui.add_space(6.0);
        ui.separator();
        ui.label("The engine will write:");
        ui.label(format!(
            "  tuning files & routing profiles → {}\\rusting_strata",
            self.settings.cache_home
        ));
        ui.label(format!(
            "  usage stats → {}\\rusting_strata\\usage.json",
            self.settings.data_home
        ));
        ui.label(format!(
            "  models (read via --models-dir) → {}",
            self.settings.models_dir
        ));
        ui.add_space(10.0);

        if ui.button("Save settings").clicked() {
            self.save_settings();
            self.status = format!("settings saved to {}", self.settings_path.display());
            dirty = false;
        }
        ui.label(
            egui::RichText::new(format!("(settings file: {})", self.settings_path.display()))
                .small()
                .color(egui::Color32::GRAY),
        );
        if dirty {
            self.save_settings();
            self.status = "settings saved".into();
        }
    }
}

/// Log panics to strata-gui-panic.log next to the exe. The windows subsystem
/// hides console output, so without this a crash is completely silent.
fn install_panic_logger() {
    let path = exe_dir().join("strata-gui-panic.log");
    std::panic::set_hook(Box::new(move |info| {
        use std::io::Write;
        let payload = info.payload();
        let text = if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic>".to_string()
        };
        let mut msg = format!(
            "[{}] panic: {}\n",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
            text
        );
        if let Some(loc) = info.location() {
            msg.push_str(&format!("  at {}:{}:{}\n", loc.file(), loc.line(), loc.column()));
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = f.write_all(msg.as_bytes());
        }
    }));
}

fn main() -> eframe::Result {
    install_panic_logger();
    // The egui-wgpu renderer can panic under VRAM pressure (staging-buffer OOM —
    // seen twice while the engine held most of the GPU). Restart the window
    // instead of dying; with detached server stdio the engine survives anyway.
    // Three crashes each within 60s of startup = give up (every panic is logged).
    let mut fast_crashes = 0u32;
    loop {
        let started = Instant::now();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let options = eframe::NativeOptions {
                // Glow (OpenGL) instead of the default wgpu: UI render buffers
                // then live in system RAM instead of competing with the model
                // for VRAM — the egui-wgpu staging-buffer panics (5x since
                // Dec 5) happened exactly when the engine held ~27 GB.
                renderer: eframe::Renderer::Glow,
                viewport: egui::ViewportBuilder::default()
                    .with_inner_size([1180.0, 800.0])
                    .with_min_inner_size([920.0, 620.0])
                    .with_title(format!("RustingStrata — Control Panel v{APP_VERSION}")),
                ..Default::default()
            };
            eframe::run_native(
                "RustingStrata Control Panel",
                options,
                Box::new(|cc| {
                    cc.egui_ctx.set_visuals(egui::Visuals::dark());
                    Ok(Box::new(StrataApp::load()))
                }),
            )
        }));
        match result {
            Ok(r) => return r,
            Err(_) => {
                if started.elapsed() >= Duration::from_secs(60) {
                    fast_crashes = 0; // healthy session before the crash — keep going
                } else {
                    fast_crashes += 1;
                }
                if fast_crashes >= 3 {
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(2000));
            }
        }
    }
}
