//! opao <frames_dir> [options]: spin of a small body from the images of an onboard camera.
//! The folder holds frames.txt, one "<time_s> <image.png>" per line (grayscale PNG, 8 or 16 bits).
//! Prints the period, the spin axis (camera frame) and their uncertainties as JSON.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use nalgebra::Vector3;
use opao::core_cam::wahba::{SOLVERS, Solve};
use opao::core_cam::{Image, Observation, Placed, SpinEstimate, Stage, estimate_tracked, observe};

const USAGE: &str = "usage: opao <frames_dir> [--wahba SOLVER] [--stage STAGE] [--tracks details.json]
  frames_dir/frames.txt: one \"<time_s> <image.png>\" per line
  --wahba   solver of Wahba's problem for the pairs of frames: svd-jacobi (default), svd-nalgebra,
            q-method, quest, quest-lean, foam, triad
  --stage   how far to go: pairs (sphere model), tracks (fit of the tracks), rematch (default)
  --tracks  also write where the final fit puts each tracked detail in each frame";

const STAGES: [(&str, Stage); 3] = [("pairs", Stage::Pairs), ("tracks", Stage::Tracks), ("rematch", Stage::Rematch)];

/// The command line: the folder, the solver and the stage (with their names), where to write the tracks.
struct Args {
    dir: PathBuf,
    wahba: (&'static str, Solve),
    stage: (&'static str, Stage),
    tracks: Option<PathBuf>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match parse(&args) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("opao: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&parsed) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("opao: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `<frames_dir>`, then `--option value` pairs; an option given twice keeps its last value.
fn parse(args: &[String]) -> Result<Args, String> {
    let (dir, options) = args.split_first().filter(|(dir, _)| !dir.starts_with('-')).ok_or("frames_dir comes first")?;
    let pairs: Vec<(&str, &str)> = options
        .chunks(2)
        .map(|c| match c {
            [key, value] => Ok((key.as_str(), value.as_str())),
            _ => Err(format!("{} needs a value", c[0])),
        })
        .collect::<Result<_, _>>()?;
    if let Some((key, _)) = pairs.iter().find(|(key, _)| !["--wahba", "--stage", "--tracks"].contains(key)) {
        return Err(format!("unknown option {key}"));
    }
    let last = |key: &str| pairs.iter().rev().find(|(k, _)| *k == key).map(|(_, value)| *value);
    Ok(Args {
        dir: PathBuf::from(dir),
        wahba: last("--wahba").map_or(Ok(SOLVERS[0]), |name| named(name, &SOLVERS))?,
        stage: last("--stage").map_or(Ok(STAGES[2]), |name| named(name, &STAGES))?,
        tracks: last("--tracks").map(PathBuf::from),
    })
}

/// The entry of `table` called `name`.
fn named<T: Copy>(name: &str, table: &[(&'static str, T)]) -> Result<(&'static str, T), String> {
    table.iter().find(|(n, _)| *n == name).copied().ok_or_else(|| {
        let known: Vec<&str> = table.iter().map(|(n, _)| *n).collect();
        format!("unknown {name:?}, expected one of: {}", known.join(", "))
    })
}

fn run(args: &Args) -> Result<String, String> {
    let frames = read_manifest(&args.dir)?;
    let started = Instant::now();
    let mut observations: Vec<Observation> = Vec::with_capacity(frames.len());
    for (t, path) in &frames {
        match observe(*t, &load_png(path)?) {
            Some(o) => observations.push(o),
            None => eprintln!("opao: no disk found in {}, frame skipped", path.display()),
        }
    }
    let read = started.elapsed();
    let (spin, details) = estimate_tracked(&observations, args.wahba.1, args.stage.1).ok_or_else(|| {
        format!(
            "{} usable frames, too few matched details between successive frames to measure a spin",
            observations.len()
        )
    })?;
    let fitted = started.elapsed() - read;
    if spin.tracks_used == 0 && args.stage.1 != Stage::Pairs {
        eprintln!("opao: the tracks of the details could not be fitted, spin from pairs of frames (sphere model)");
    }
    if let Some(path) = &args.tracks {
        write_tracks(path, &observations, &details)?;
    }
    Ok(to_json(&spin, args, (frames.len(), observations.len()), (read, fitted)))
}

/// frames.txt: one "<time_s> <file>" per line, the file relative to the folder;
/// blank lines and lines starting with # are ignored. Returned in time order.
fn read_manifest(dir: &Path) -> Result<Vec<(f64, PathBuf)>, String> {
    let manifest = dir.join("frames.txt");
    let text = std::fs::read_to_string(&manifest).map_err(|e| format!("cannot read {}: {e}", manifest.display()))?;
    let mut frames = text
        .lines()
        .enumerate()
        .map(|(n, line)| (n + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .map(|(n, line)| {
            let bad = |what: &str| format!("{}:{n}: {what} in {line:?}", manifest.display());
            let (t, file) = line.split_once(char::is_whitespace).ok_or_else(|| bad("expected \"<time_s> <file>\""))?;
            let t: f64 = t.parse().ok().filter(|t: &f64| t.is_finite()).ok_or_else(|| bad("bad time"))?;
            Ok((t, dir.join(file.trim())))
        })
        .collect::<Result<Vec<_>, String>>()?;
    frames.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(w) = frames.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(format!("{}: two images at t = {} s", manifest.display(), w[0].0));
    }
    if frames.len() < 2 {
        return Err(format!("{}: at least two images are needed", manifest.display()));
    }
    Ok(frames)
}

/// Grayscale PNG, 8 or 16 bits -> image with values in [0, 1].
fn load_png(path: &Path) -> Result<Image, String> {
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let file = File::open(path).map_err(|e| fail(&e))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND); // 1, 2 and 4-bit gray -> 8 bits
    let mut reader = decoder.read_info().map_err(|e| fail(&e))?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or_else(|| fail(&"image too large"))?];
    let info = reader.next_frame(&mut buf).map_err(|e| fail(&e))?;
    let bytes = &buf[..info.buffer_size()];
    let data: Vec<f32> = match (info.color_type, info.bit_depth) {
        (png::ColorType::Grayscale, png::BitDepth::Eight) => bytes.iter().map(|&v| f32::from(v) / 255.0).collect(),
        (png::ColorType::Grayscale, png::BitDepth::Sixteen) => bytes
            .chunks_exact(2)
            .map(|c| f32::from(u16::from_be_bytes([c[0], c[1]])) / 65535.0)
            .collect(),
        (color, depth) => return Err(fail(&format!("{color:?} {depth:?}: only grayscale images are read"))),
    };
    Image::new(info.width as usize, info.height as usize, data).map_err(|e| fail(&e))
}

/// Where the final fit puts each tracked detail in each frame, for drawing: the times of the frames used (s),
/// and [track, frame among those, x, y, z] per sighting, x right and y up in the image (px), z towards the camera.
fn write_tracks(path: &Path, observations: &[Observation], details: &[Placed]) -> Result<(), String> {
    let times: Vec<String> = observations.iter().map(|o| o.t.to_string()).collect();
    let rows: Vec<String> =
        details.iter().map(|(id, o, p)| format!("[{id}, {o}, {:.2}, {:.2}, {:.2}]", p.x, p.y, p.z)).collect();
    let json = format!("{{\"t\": [{}],\n\"details\": [\n{}\n]}}\n", times.join(", "), rows.join(",\n"));
    std::fs::write(path, json).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn to_json(s: &SpinEstimate, args: &Args, (frames, frames_used): (usize, usize), (read, fitted): (Duration, Duration)) -> String {
    let sci = |v: &Vector3<f64>| format!("[{:e}, {:e}, {:e}]", v.x, v.y, v.z);
    let cov: Vec<String> = (0..3).map(|i| sci(&s.omega_cov.row(i).transpose())).collect();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    [
        "{".to_string(),
        "  \"frame\": \"camera: x right, y up, z towards the camera\",".to_string(),
        format!("  \"wahba\": \"{}\",", args.wahba.0),
        format!("  \"stage\": \"{}\",", args.stage.0),
        format!("  \"frames\": {frames},"),
        format!("  \"frames_used\": {frames_used},"),
        format!("  \"pairs_used\": {},", s.pairs_used),
        format!("  \"median_matches\": {},", s.median_matches),
        format!("  \"tracks_used\": {},", s.tracks_used),
        format!("  \"period_s\": {:.3},", s.period_s),
        format!("  \"period_sigma_s\": {:.3},", s.period_sigma_s),
        format!("  \"axis\": [{:.6}, {:.6}, {:.6}],", s.axis.x, s.axis.y, s.axis.z),
        format!("  \"axis_sigma_deg\": {:.4},", s.axis_sigma_deg),
        format!("  \"omega_rad_s\": {},", sci(&s.omega)),
        format!("  \"omega_cov\": [{}],", cov.join(", ")),
        format!("  \"time_ms\": {{\"images\": {:.1}, \"spin\": {:.1}}}", ms(read), ms(fitted)),
        "}".to_string(),
    ]
    .join("\n")
}
