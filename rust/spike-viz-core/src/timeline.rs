//! Offline, step-aligned views of recorded experiment-bundle channels.
use std::fmt::Write;
use unicode_segmentation::UnicodeSegmentation;

use crate::bundle::{
    BundleError, ChannelKind, Columns, ExperimentBundle, LayoutKind, Producer, Series,
};

/// Render one recorded producer as a standalone SVG.
pub fn render_timeline(
    bundle: &ExperimentBundle,
    producer_id: &str,
) -> Result<String, BundleError> {
    render_timelines(bundle, &[producer_id])
}

/// Compare runs recorded on the same bundle timebase, in the requested order.
pub fn render_timelines(
    bundle: &ExperimentBundle,
    ids: &[impl AsRef<str>],
) -> Result<String, BundleError> {
    if ids.is_empty() {
        return Err(BundleError::Invalid("select at least one producer".into()));
    }
    let mut plot = Timeline::new(bundle);
    for id in ids {
        draw_producer(&mut plot, bundle, id.as_ref())?;
    }
    Ok(plot.finish())
}

fn draw_producer(
    plot: &mut Timeline,
    bundle: &ExperimentBundle,
    producer_id: &str,
) -> Result<(), BundleError> {
    let producer = bundle
        .manifest()
        .producers
        .get(producer_id)
        .ok_or_else(|| BundleError::Invalid(format!("unknown producer {producer_id:?}")))?;
    if !matches!(producer.name.as_str(), "neuromod" | "limbic-critic") {
        return Err(BundleError::Invalid(format!(
            "unsupported timeline producer {:?}",
            producer.name
        )));
    }
    plot.heading(&format!(
        "{} / {} / {}",
        producer.name,
        producer_id,
        producer
            .component
            .as_deref()
            .unwrap_or("component unspecified")
    ));
    plot.caption(match producer.synthetic {
        Some(true) => "Synthetic recording",
        Some(false) => "Producer recording",
        None => "Recording origin unspecified",
    });
    plot.caption(&format!(
        "version {}   ·   commit {}   ·   seed {}",
        producer.version.as_deref().unwrap_or("unknown"),
        producer.git_sha.as_deref().unwrap_or("unknown"),
        producer
            .seed
            .map_or_else(|| "unspecified".into(), |seed| seed.to_string())
    ));
    if producer.name == "limbic-critic" {
        return draw_critic(plot, bundle, producer_id, producer);
    }
    let mut rendered = false;
    for (id, channel) in &bundle.manifest().channels {
        if channel.producer != producer_id {
            continue;
        }
        match channel.kind {
            ChannelKind::StateTrace | ChannelKind::ModulatorTrace => {
                if let Some(description) = &channel.description {
                    plot.caption(description);
                }
                let series = bundle.load_series(id)?;
                plot.series(id, &series, false);
            }
            ChannelKind::SpikeEvents => {
                let events = bundle.load_spike_events(id)?;
                let range = (0.0, (bundle.dimensions().n_neurons - 1) as f64);
                plot.lane(
                    &format!("{id} / neuron ID"),
                    events.iter().map(|(t, neuron, _)| (t, neuron as f64)),
                    range,
                    "no spikes recorded",
                );
            }
            _ => continue,
        }
        rendered = true;
    }
    if !rendered {
        return Err(BundleError::Invalid(format!(
            "producer {producer_id:?} has no timeline channels"
        )));
    }
    Ok(())
}

fn draw_critic(
    plot: &mut Timeline,
    bundle: &ExperimentBundle,
    producer_id: &str,
    producer: &Producer,
) -> Result<(), BundleError> {
    let critic = producer
        .component
        .as_deref()
        .ok_or_else(|| BundleError::Invalid(format!("{producer_id}: missing critic component")))?;
    let config = producer
        .metadata
        .as_ref()
        .and_then(|m| m.get("config"))
        .filter(|c| c.is_object())
        .ok_or_else(|| {
            BundleError::Invalid(format!("{producer_id}: expected metadata.config object"))
        })?;
    plot.caption(&format!("config {config}"));
    let mut vectors = false;
    for (id, channel) in &bundle.manifest().channels {
        if channel.producer != producer_id {
            continue;
        }
        match channel.kind {
            ChannelKind::ModulatorTrace => {
                let series = bundle.load_series(id)?;
                let fields = vector_fields(&series);
                if let Some(labels) = fields {
                    validate_vector(id, &series, critic, labels)?;
                    vectors = true;
                }
                plot.series(id, &series, fields.is_some() && builtin_critic(critic));
            }
            ChannelKind::Metrics if channel.layout.kind() == Some(LayoutKind::Series) => {
                plot.series(id, &bundle.load_series(id)?, false);
            }
            _ => {}
        }
    }
    if !vectors {
        return Err(BundleError::Invalid(format!(
            "{producer_id}: missing recorded ModulatorVector"
        )));
    }
    Ok(())
}

const MODULATORS: [&str; 4] = ["dopamine", "serotonin", "acetylcholine", "norepinephrine"];

fn vector_fields(series: &Series) -> Option<&[String]> {
    let Columns::Labels(labels) = series.columns() else {
        return None;
    };
    // Bundle validation already requires unique column labels.
    (labels.len() == MODULATORS.len()
        && labels
            .iter()
            .all(|name| MODULATORS.contains(&name.as_str())))
    .then_some(labels.as_slice())
}

fn builtin_critic(critic: &str) -> bool {
    matches!(critic, "SimpleCritic" | "TDCritic")
}

fn validate_vector(
    id: &str,
    series: &Series,
    critic: &str,
    labels: &[String],
) -> Result<(), BundleError> {
    if series.unit() != Some("unitless") {
        return Err(BundleError::Invalid(format!(
            "{id}: expected unitless ModulatorVector readings"
        )));
    }
    if !builtin_critic(critic) {
        return Ok(());
    }
    for (label, value) in labels.iter().cycle().zip(series.values()) {
        let min = match (critic, label.as_str()) {
            ("TDCritic", "dopamine") => -1.0,
            _ => 0.0,
        };
        if !(min..=1.0).contains(value) {
            return Err(BundleError::Invalid(format!(
                "{id}: {critic}.{label} value {value} outside [{min}, 1]"
            )));
        }
    }
    Ok(())
}

struct Timeline {
    body: String,
    y: usize,
    last_step: u64,
}

impl Timeline {
    fn new(bundle: &ExperimentBundle) -> Self {
        let dims = bundle.dimensions();
        let mut plot = Self {
            body: String::new(),
            y: 10,
            last_step: dims.n_steps - 1,
        };
        plot.caption(&format!(
            "steps 0–{}   ·   dt {} s ({})   ·   bundle N {}   ·   T {}",
            plot.last_step,
            bundle.timebase().dt_seconds,
            bundle.timebase().convention.as_str(),
            dims.n_neurons,
            dims.n_steps
        ));
        plot
    }

    fn heading(&mut self, title: &str) {
        self.wrapped_text(title, 22, 34);
    }

    fn caption(&mut self, text: &str) {
        self.wrapped_text(text, 14, 22);
    }

    fn wrapped_text(&mut self, text: &str, font_size: usize, line_height: usize) {
        // Budget one em per character, including full-width labels. Break long
        // identifiers between displayed characters when no whitespace is available.
        let columns = (920 - 2 * 24) / font_size;
        for mut rest in text.lines() {
            while !rest.is_empty() {
                let end = match rest.grapheme_indices(true).nth(columns) {
                    Some((limit, _)) => rest[..limit]
                        .grapheme_indices(true)
                        .rfind(|(_, g)| g.chars().all(char::is_whitespace))
                        .map_or(limit, |(offset, g)| offset + g.len()),
                    None => rest.len(),
                };
                self.y += line_height;
                writeln!(
                    self.body,
                    r#"<text x="24" y="{}" font-size="{font_size}">{}</text>"#,
                    self.y,
                    xml(&rest[..end])
                )
                .unwrap();
                rest = &rest[end..];
            }
        }
    }

    fn series(&mut self, id: &str, series: &Series, critic_scale: bool) {
        for col in 0..series.n_columns() {
            let signal = match series.columns() {
                Columns::Neurons(ids) => format!("neuron {}", ids[col]),
                Columns::Labels(labels) => labels[col].clone(),
            };
            let points = series
                .t()
                .iter()
                .enumerate()
                .map(|(i, &t)| (t, series.sample(i)[col]));
            let range = if critic_scale {
                (if signal == "dopamine" { -1.0 } else { 0.0 }, 1.0)
            } else {
                points
                    .clone()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (_, v)| {
                        (lo.min(v), hi.max(v))
                    })
            };
            self.lane(
                &format!(
                    "{id} / {signal} ({})",
                    series.unit().unwrap_or("unit unspecified")
                ),
                points,
                range,
                "no samples recorded",
            );
        }
    }

    fn lane(
        &mut self,
        label: &str,
        samples: impl Iterator<Item = (i64, f64)>,
        (lo, hi): (f64, f64),
        empty: &str,
    ) {
        self.caption(label);
        let top = self.y + 12;
        let bottom = top + 46;
        writeln!(
            self.body,
            r##"<rect x="92" y="{top}" width="800" height="46" fill="#1d3040"/>"##
        )
        .unwrap();
        let mut any = false;
        for (step, value) in samples {
            any = true;
            let x = 92.0 + 800.0 * step as f64 / self.last_step.max(1) as f64;
            let fraction = if lo == hi {
                0.5
            } else if (hi - lo).is_infinite() {
                (value * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5)
            } else {
                (value - lo) / (hi - lo)
            };
            let y = bottom as f64 - 46.0 * fraction;
            writeln!(self.body, r##"<circle cx="{x:.2}" cy="{y:.2}" r="3" fill="#71e2d3"><title>step {step}, value {value}</title></circle>"##).unwrap();
        }
        if any {
            for (y, v) in [(top + 4, hi), (bottom, lo)] {
                writeln!(
                    self.body,
                    r#"<text x="86" y="{y}" text-anchor="end" font-size="11">{v:.3e}</text>"#
                )
                .unwrap();
            }
        } else {
            writeln!(
                self.body,
                r#"<text x="105" y="{}">{empty}</text>"#,
                top + 28
            )
            .unwrap();
        }
        self.y = bottom + 12;
    }

    fn finish(mut self) -> String {
        self.y += 12;
        writeln!(self.body, r#"<text x="92" y="{0}">0</text><text x="492" y="{0}" text-anchor="middle">step</text><text x="892" y="{0}" text-anchor="end">{1}</text>"#, self.y, self.last_step).unwrap();
        let h = self.y + 15;
        format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{h}" style="max-width:100%;height:auto" viewBox="0 0 920 {h}"><title>Recorded experiment timeline</title><rect width="100%" height="100%" fill="#11202d"/><g font-family="sans-serif" font-size="14" fill="#eef6fa">{}</g></svg>"##,
            self.body
        )
    }
}

fn xml(text: &str) -> String {
    text.chars().filter(|&c| matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}'))
        .collect::<String>().replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::Timeline;

    #[test]
    fn long_notes_and_unbroken_unicode_labels_advance_the_plot() {
        let mut plot = Timeline {
            body: String::new(),
            y: 0,
            last_step: 1,
        };
        plot.caption(&format!("{} tail<&>", "測".repeat(70)));
        assert_eq!(plot.y, 44);
        assert!(plot.body.contains(&format!(">{}</text>", "測".repeat(62))));
        assert!(plot
            .body
            .contains(&format!(">{} tail&lt;&amp;&gt;</text>", "測".repeat(8))));
        plot.heading(&"W".repeat(80));
        assert_eq!(plot.y, 44 + 3 * 34);
        plot.caption(&format!("{}ก์z", "a".repeat(61)));
        assert!(plot.body.contains("ก์</text>"));
    }
}
