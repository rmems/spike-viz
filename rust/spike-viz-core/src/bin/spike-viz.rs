//! CPU rendering CLI for spike exports and recorded experiment bundles.

use std::path::PathBuf;
use std::process::ExitCode;

use spike_viz_core::{load_axon_export, render_raster, write_png, SemanticReport};

const USAGE: &str = "spike-viz (Rust core) — render spike rasters and recorded timelines

USAGE:
    spike-viz render <CASE_DIR> [--out <PNG>] [--scale <N>] [--report <JSON>]
    spike-viz timeline <BUNDLE_DIR> <PRODUCER_ID>...   (writes SVG to stdout)

ARGS:
    <CASE_DIR>      Export case directory holding meta.json + spikes.npz
                    (optional stimulus.npy is ignored by the raster path).

OPTIONS:
    --out <PNG>     Write the rendered raster as an 8-bit RGB PNG.
                    The parent directory must already exist.
    --scale <N>     Nearest-neighbor upscale factor (integer >= 1). Default 1.
    --report <JSON> Write the semantic parity report (events, grid geometry,
                    peak, final intensities) as JSON. Must differ from --out.

The render command requires at least one of --out / --report. Rendering is CPU-only.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Usage(message)) => {
            eprintln!("error: {message}\n\n{USAGE}");
            #[cfg(feature = "engram-parser")]
            eprintln!("    spike-viz checkpoint <PATH> [--attach <BUNDLE_DIR> <NEW_DIR>]   (JSON to stdout)");
            ExitCode::from(2)
        }
        #[cfg(feature = "engram-parser")]
        Err(CliError::Published { path, error }) => {
            use std::io::Write;
            // stderr may share the same closed pipe as stdout.
            let _ = writeln!(
                std::io::stderr().lock(),
                "error: bundle published at {path}, but checkpoint report delivery to stdout failed: {error}"
            );
            ExitCode::from(3)
        }
        Err(CliError::Spike(err)) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

enum CliError {
    Usage(String),
    Spike(spike_viz_core::SpikeIOError),
    #[cfg(feature = "engram-parser")]
    Published {
        path: String,
        error: std::io::Error,
    },
}

impl From<spike_viz_core::SpikeIOError> for CliError {
    fn from(err: spike_viz_core::SpikeIOError) -> Self {
        CliError::Spike(err)
    }
}

impl From<spike_viz_core::bundle::BundleError> for CliError {
    fn from(err: spike_viz_core::bundle::BundleError) -> Self {
        CliError::Spike(spike_viz_core::SpikeIOError::io(err.to_string()))
    }
}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        CliError::Spike(spike_viz_core::SpikeIOError::Io(err))
    }
}

impl From<serde_json::Error> for CliError {
    fn from(err: serde_json::Error) -> Self {
        CliError::Spike(spike_viz_core::SpikeIOError::io(format!(
            "failed to write report: {err}"
        )))
    }
}

struct RenderArgs {
    case_dir: PathBuf,
    out: Option<PathBuf>,
    report: Option<PathBuf>,
    scale: usize,
}

#[cfg(feature = "engram-parser")]
fn checkpoint_report(args: &[String]) -> Result<(), CliError> {
    use spike_viz_core::checkpoint::CheckpointReport;

    let (path, attachment) = match args {
        [_, path] => (path, None),
        [_, path, flag, src, dst] if flag == "--attach" => (path, Some((src, dst))),
        _ => {
            return Err(usage(
                "expected checkpoint <PATH> [--attach <BUNDLE_DIR> <NEW_DIR>]",
            ))
        }
    };
    // open_checkpoint detects GGUF by magic even with a nonstandard suffix.
    // Warn before calling it, without duplicating its format detection.
    let info = std::fs::metadata(path)
        .map_err(|err| std::io::Error::new(err.kind(), format!("{path:?}: {err}")))?;
    if info.is_file() && info.len() >= 256 * 1024 * 1024 {
        eprintln!(
            "warning: large input ({} bytes). For GGUF, engram-parser 0.3.0 loads the entire \
             file into memory for expert enumeration.",
            info.len()
        );
    }
    let report = CheckpointReport::inspect(path)?;
    if let Some((src, dst)) = attachment {
        let bundle = spike_viz_core::bundle::ExperimentBundle::open(src)?;
        report.attach(&bundle, dst)?;
    }
    write_checkpoint_json(report.document()).map_err(|error| match attachment {
        Some((_, dst)) => CliError::Published {
            path: dst.clone(),
            error,
        },
        None => error.into(),
    })
}

#[cfg(feature = "engram-parser")]
fn write_checkpoint_json(document: &serde_json::Value) -> std::io::Result<()> {
    use std::io::Write;

    let mut stdout = std::io::stdout().lock();
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        check_stdout_handle(stdout.as_raw_handle())?;
    }
    serde_json::to_writer_pretty(&mut stdout, document)?;
    writeln!(stdout)?;
    stdout.flush()
}

#[cfg(all(feature = "engram-parser", windows))]
fn check_stdout_handle(handle: std::os::windows::io::RawHandle) -> std::io::Result<()> {
    if handle.is_null() || handle == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotConnected,
            "missing stdout handle",
        ));
    }
    Ok(())
}

#[cfg(all(test, feature = "engram-parser", windows))]
#[test]
fn absent_stdout_handles_are_delivery_errors() {
    assert!(check_stdout_handle(std::ptr::null_mut()).is_err());
    assert!(check_stdout_handle(windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE).is_err());
}

fn run(args: &[String]) -> Result<(), CliError> {
    #[cfg(feature = "engram-parser")]
    if args.first().is_some_and(|arg| arg == "checkpoint") {
        return checkpoint_report(args);
    }
    if args.first().is_some_and(|arg| arg == "timeline") {
        let [_, dir, producers @ ..] = args else {
            return Err(usage("expected timeline <BUNDLE_DIR> <PRODUCER_ID>..."));
        };
        if producers.is_empty() {
            return Err(usage("expected a producer ID"));
        }
        let svg = spike_viz_core::bundle::ExperimentBundle::open(dir)
            .and_then(|bundle| spike_viz_core::timeline::render_timelines(&bundle, producers))?;
        use std::io::Write;
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(svg.as_bytes())?;
        stdout.flush()?;
        return Ok(());
    }
    let parsed = parse_args(args)?;
    let case = load_axon_export(&parsed.case_dir)?;
    let raster = render_raster(
        &case.events,
        case.meta.n_steps as usize,
        case.meta.n_neurons as usize,
        parsed.scale,
    )?;

    if let Some(out) = &parsed.out {
        write_png(&raster, out)?;
    }
    if let Some(report_path) = &parsed.report {
        let report = SemanticReport::from_render(&case, &raster)?;
        let file = std::fs::File::create(report_path)?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &report)?;
        // One trailing newline keeps the report plain-text diffable.
        use std::io::Write;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }

    println!(
        "encoder={} | N={} | T={} | events={} | scale={} | peak={} | out={} | report={}",
        case.meta.encoder,
        case.meta.n_neurons,
        case.meta.n_steps,
        case.events.len(),
        parsed.scale,
        raster.peak(),
        parsed
            .out
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_string()),
        parsed
            .report
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_string()),
    );
    Ok(())
}

/// Parsed flag values before the cross-field validations run.
struct FlagValues {
    case_dir: Option<PathBuf>,
    out: Option<PathBuf>,
    report: Option<PathBuf>,
    scale: usize,
}

fn parse_args(args: &[String]) -> Result<RenderArgs, CliError> {
    let mut iter = args.iter();
    let subcommand = iter
        .next()
        .ok_or_else(|| usage("missing subcommand; expected `render <CASE_DIR>`"))?;
    if subcommand != "render" {
        return Err(usage(format!(
            "unknown subcommand {subcommand:?}; expected `render <CASE_DIR>`"
        )));
    }
    finalize(parse_flags(&mut iter)?)
}

/// Validate the parsed flags and assemble the render arguments.
fn finalize(flags: FlagValues) -> Result<RenderArgs, CliError> {
    let case_dir = flags
        .case_dir
        .ok_or_else(|| usage("missing <CASE_DIR> argument"))?;
    if flags.out.is_none() && flags.report.is_none() {
        return Err(usage(
            "nothing to do: pass --out <PNG> and/or --report <JSON>",
        ));
    }
    if let (Some(out), Some(report)) = (&flags.out, &flags.report) {
        if same_target(out, report) {
            return Err(usage(
                "--out and --report must be different paths: writing the report \
                 would truncate the just-written PNG",
            ));
        }
    }
    Ok(RenderArgs {
        case_dir,
        out: flags.out,
        report: flags.report,
        scale: flags.scale,
    })
}

/// Consume the flags after the `render` subcommand.
fn parse_flags<'a>(mut iter: impl Iterator<Item = &'a String>) -> Result<FlagValues, CliError> {
    let mut flags = FlagValues {
        case_dir: None,
        out: None,
        report: None,
        scale: 1,
    };
    while let Some(arg) = iter.next() {
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (arg.clone(), None),
        };
        let mut value = |flag: &str| -> Result<String, CliError> {
            inline_value
                .clone()
                .or_else(|| iter.next().cloned())
                .ok_or_else(|| usage(format!("missing value for {flag}")))
        };
        match flag.as_str() {
            "--out" => flags.out = Some(PathBuf::from(value("--out")?)),
            "--report" => flags.report = Some(PathBuf::from(value("--report")?)),
            "--scale" => {
                let raw = value("--scale")?;
                flags.scale = raw
                    .parse()
                    .map_err(|_| usage(format!("--scale must be an integer >= 1, got {raw:?}")))?;
            }
            _ if flag.starts_with("--") => {
                return Err(usage(format!("unknown option {flag:?}")));
            }
            _ => {
                if flags.case_dir.is_some() {
                    return Err(usage(format!("unexpected argument {arg:?}")));
                }
                flags.case_dir = Some(PathBuf::from(arg));
            }
        }
    }
    Ok(flags)
}

/// Build a usage error (exit code 2).
fn usage(message: impl Into<String>) -> CliError {
    CliError::Usage(message.into())
}

/// True when both paths point at the same file.
///
/// When both paths exist, fully resolved paths are compared (covers
/// symlinks and differently-spelled aliases). Otherwise — the common case,
/// since `--out` / `--report` targets usually do not exist yet — the paths
/// are lexically absolutized and compared without touching the filesystem.
fn same_target(a: &std::path::Path, b: &std::path::Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => std::path::absolute(a).ok() == std::path::absolute(b).ok(),
    }
}
