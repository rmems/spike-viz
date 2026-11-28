//! Record two upstream critics observing the same irregularly sampled input.
use limbic_critic::{Environment, ModulatorVector, SimpleCritic, TDCritic};
use serde_json::json;
use spike_viz_core::bundle::*;

struct Observation(f32);
impl Environment for Observation {
    fn objective(&self) -> f32 {
        self.0
    }
    fn stress(&self) -> f32 {
        0.25
    }
    fn volatility(&self) -> f32 {
        0.5
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args_os()
        .nth(1)
        .ok_or("expected output directory")?;
    let mut bundle = BundleBuilder::new(
        Timebase {
            dt_seconds: 0.001,
            convention: TimeConvention::Sampling,
        },
        Dimensions {
            n_steps: 12,
            n_neurons: 1,
        },
    )?;
    let observations = [(0, 0.0), (2, 0.75), (5, -0.5), (7, 0.25), (11, 1.0)];
    let mut td = TDCritic::new(0.2).expect("valid alpha");
    let mut simple = Vec::new();
    let mut temporal = Vec::new();
    for (_, value) in observations {
        let env = Observation(value);
        simple.push(SimpleCritic::try_assess(&env)?);
        temporal.push(td.try_assess(&env)?);
    }
    for (id, name, config, vectors) in [
        ("simple", "SimpleCritic", json!({}), simple),
        ("td", "TDCritic", json!({"alpha": 0.2}), temporal),
    ] {
        let mut producer = Producer::new("limbic-critic");
        producer.component = Some(name.into());
        producer.version = Some("0.3.0".into());
        producer.git_sha = Some("9bf0c79f5a47fac9c5b921dd9011b013d1ae52bb".into());
        producer.synthetic = Some(false);
        producer.metadata = Some(json!({"config": config}));
        bundle.add_producer(id, producer)?;
        let ticks = observations.map(|(t, _)| t).to_vec();
        let labels = ["dopamine", "serotonin", "acetylcholine", "norepinephrine"];
        let samples = vectors
            .into_iter()
            .flat_map(|m: ModulatorVector| {
                [m.dopamine, m.serotonin, m.acetylcholine, m.norepinephrine].map(f64::from)
            })
            .collect();
        bundle.add_series(
            &format!("{id}-modulators"),
            ChannelSpec::new(ChannelKind::ModulatorTrace, id),
            Series::new(
                ticks.clone(),
                samples,
                Columns::Labels(labels.map(String::from).to_vec()),
                Some("unitless".into()),
            )?,
        )?;
        bundle.add_series(
            &format!("{id}-objective"),
            ChannelSpec::new(ChannelKind::Metrics, id),
            Series::new(
                ticks,
                observations.map(|(_, v)| f64::from(v)).to_vec(),
                Columns::Labels(vec!["objective".into()]),
                Some("unitless".into()),
            )?,
        )?;
    }
    bundle.write(output)?;
    Ok(())
}
