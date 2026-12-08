//! Recorded limbic-critic bundle channels and producer-specific validation.
use super::{xml, Timeline};
use crate::bundle::{
    BundleError, ChannelKind, Columns, ExperimentBundle, LayoutKind, Producer, Series,
};
use std::fmt::Write;

pub(super) fn draw(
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
    writeln!(plot.body, "<g><desc>{}</desc>", xml(&config.to_string())).unwrap();
    plot.caption(&format!("config {config}"));
    plot.body.push_str("</g>\n");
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
    (series.unit() == Some("unitless")
        && labels.len() == MODULATORS.len()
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
