//! Render the pinned NeuroGenesis CPU occupancy example without a time grid.
use std::{env, error::Error, fs};

use font8x8::{UnicodeFonts, BASIC_FONTS};
use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

const GOLDEN: &str = include_str!("../../../../fixtures/neurogenesis/walker-occupancy.json");
const TITLE: &str = "Best Walker Occupancy";
const X_LABEL: &str = "Best Walker Index";
const Y_LABEL: &str = "Tick Count";

// Private test evidence, not a new experiment bundle format.
#[derive(Deserialize)]
struct Fixture {
    fixture: String,
    kind: String,
    revision: String,
    runtests_sha256: String,
    cases: Vec<Histogram>,
}

#[derive(Deserialize)]
struct Histogram {
    n_bins: usize,
    max_walker: u32,
    edges: Vec<f64>,
    counts: Vec<u64>,
    #[cfg(test)]
    walkers: Vec<u32>,
    #[cfg(test)]
    centers: Vec<f64>,
}

#[derive(Serialize)]
struct Bar {
    left: f64,
    right: f64,
    center: f64,
    ticks: u64,
}

impl Histogram {
    fn bars(&self) -> Result<Vec<Bar>, &'static str> {
        let n = self.n_bins;
        if !(1..=PLOT_WIDTH).contains(&n) || self.counts.len() != n || self.edges.len() != n + 1 {
            return Err("expected one count per visible bin and one extra edge");
        }
        // Julia's range(0, max_walker + 1; length=n+1) includes the exclusive end.
        let end = f64::from(self.max_walker) + 1.0;
        for (i, &edge) in self.edges.iter().enumerate() {
            if edge != end * i as f64 / n as f64 {
                return Err("invalid walker occupancy edge");
            }
        }
        Ok(self
            .edges
            .windows(2)
            .zip(&self.counts)
            .map(|(e, &ticks)| Bar {
                left: e[0],
                right: e[1],
                center: (e[0] + e[1]) / 2.0,
                ticks,
            })
            .collect())
    }
}

type Color = [u8; 3];
const WIDTH: usize = 1184;
const HEIGHT: usize = 480;
const LEFT: usize = 80;
const PLOT_WIDTH: usize = 1024;
const BASE: usize = 384;
const PLOT_HEIGHT: usize = 256;
const INK: Color = [232, 239, 249];
const MUTED: Color = [157, 177, 202];
const CORAL: Color = [255, 112, 85];
const BORDER: Color = [183, 75, 61];

fn text(image: &mut [Color], x: usize, y: usize, label: &str, size: usize, color: Color) {
    for (i, ch) in label.chars().enumerate() {
        let glyph = BASIC_FONTS.get(ch).expect("ASCII chart label");
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..8 {
                if bits & (1 << col) != 0 {
                    for dy in 0..size {
                        let start = (y + row * size + dy) * WIDTH + x + (8 * i + col) * size;
                        image[start..start + size].fill(color);
                    }
                }
            }
        }
    }
}

fn render(fixture: &Fixture, histogram: &Histogram) -> Result<Vec<u8>, Box<dyn Error>> {
    let bars = histogram.bars()?;
    let end = f64::from(histogram.max_walker) + 1.0;
    let peak = histogram.counts.iter().copied().max().unwrap_or(0);
    let mut image = vec![[15, 23, 39]; WIDTH * HEIGHT];
    text(&mut image, LEFT, 28, TITLE, 3, INK);
    text(
        &mut image,
        WIDTH - LEFT - 13 * 16,
        32,
        "CPU / Fixture",
        2,
        CORAL,
    );
    text(&mut image, LEFT, 88, Y_LABEL, 2, MUTED);

    // The fixture panel must resolve one tick without rounding it down to zero.
    if peak > PLOT_HEIGHT as u64 {
        return Err("tick count exceeds the fixture panel resolution".into());
    }
    let height = |count: u64| count as usize * PLOT_HEIGHT / peak.max(1) as usize;
    for count in (0..=peak).step_by(peak.div_ceil(4).max(1) as usize) {
        let y = BASE - height(count);
        let label = count.to_string();
        text(
            &mut image,
            LEFT - 16 - label.len() * 16,
            y - 8,
            &label,
            2,
            MUTED,
        );
        image[y * WIDTH + LEFT..y * WIDTH + LEFT + PLOT_WIDTH].fill([53, 70, 93]);
    }
    let position = |edge: f64| LEFT + (edge / end * PLOT_WIDTH as f64).round() as usize;
    for bar in &bars {
        let x0 = position(bar.left);
        let x1 = position(bar.right);
        for y in BASE - height(bar.ticks)..BASE {
            let row = &mut image[y * WIDTH + x0..y * WIDTH + x1];
            row.fill(CORAL);
            row[0] = BORDER;
            row[row.len() - 1] = BORDER;
        }
    }
    let divisions = if end >= 8.0 && end % 8.0 == 0.0 { 8 } else { 1 };
    for i in 0..=divisions {
        let edge = end * f64::from(i) / f64::from(divisions);
        let label = edge.to_string();
        text(
            &mut image,
            position(edge) - label.len() * 8,
            BASE + 14,
            &label,
            2,
            MUTED,
        );
    }
    text(
        &mut image,
        (WIDTH - X_LABEL.len() * 16) / 2,
        444,
        X_LABEL,
        2,
        INK,
    );

    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, WIDTH as u32, HEIGHT as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.add_text_chunk("Title".into(), TITLE.into())?;
    let record = serde_json::json!({
        "fixture": fixture.fixture, "kind": fixture.kind,
        "revision": fixture.revision, "runtests_sha256": fixture.runtests_sha256,
        "x": X_LABEL, "y": Y_LABEL, "bars": bars
    });
    encoder.add_text_chunk("Description".into(), record.to_string())?;
    let mut writer = encoder.write_header()?;
    writer.write_image_data(image.as_flattened())?;
    writer.finish()?;
    Ok(png)
}

fn main() -> Result<(), Box<dyn Error>> {
    let output = env::args_os()
        .nth(1)
        .ok_or("usage: walker_occupancy <output.png>")?;
    let fixture: Fixture = serde_json::from_str(GOLDEN)?;
    let default = fixture.cases.first().ok_or("missing boundary case")?;
    fs::write(output, render(&fixture, default)?)?;
    Ok(())
}
