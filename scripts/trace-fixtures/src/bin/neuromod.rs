//! Record the producer's public LIF and modulator outputs at the same ticks.
use neuromod::{LifNeuron, NeuroModulators, SignalProfile};
use spike_viz_core::bundle::*;
use spike_viz_core::SpikeEvents;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args_os()
        .nth(1)
        .ok_or("expected output directory")?;
    let dims = Dimensions {
        n_neurons: 2,
        n_steps: 16,
    };
    let mut bundle = BundleBuilder::new(
        Timebase {
            dt_seconds: 0.001,
            convention: TimeConvention::Sampling,
        },
        dims,
    )?;
    let mut producer = Producer::new("neuromod");
    producer.version = Some("0.7.0".into());
    producer.git_sha = Some("a897cc91f7e97efb465d41247fa907e2c1f2332d".into());
    producer.synthetic = Some(false);
    producer.component = Some("LifNeuron".into());
    bundle.add_producer("lif", producer)?;

    let mut cells = [LifNeuron::new(), LifNeuron::new()];
    let mut potential = Vec::new();
    let mut levels = Vec::new();
    let mut times = Vec::new();
    let mut ids = Vec::new();
    let mut peaks = Vec::new();
    for t in 0..16 {
        let drive = if (4..10).contains(&t) { 0.016 } else { 0.0 };
        for (id, (cell, input)) in cells.iter_mut().zip([drive, 0.0]).enumerate() {
            cell.integrate(input);
            potential.push(f64::from(cell.membrane_potential));
            if let Some(peak) = cell.check_fire() {
                times.push(t);
                ids.push(id as i64);
                peaks.push(peak);
            }
        }
        let m = NeuroModulators::from_signals(
            &SignalProfile::default(),
            0.6,
            0.25,
            t as f32 / 16.0,
            0.1,
        );
        levels.extend([m.dopamine, m.serotonin, m.acetylcholine, m.norepinephrine].map(f64::from));
    }
    let spec = |kind| ChannelSpec::new(kind, "lif");
    bundle.add_series(
        "membrane",
        spec(ChannelKind::StateTrace)
            .with_description("membrane_potential after integrate, before check_fire"),
        Series::new((0..16).collect(), potential, Columns::all_neurons(2), None)?,
    )?;
    let names = ["dopamine", "serotonin", "acetylcholine", "norepinephrine"];
    bundle.add_series(
        "modulators",
        spec(ChannelKind::ModulatorTrace),
        Series::new(
            (0..16).collect(),
            levels,
            Columns::Labels(names.map(String::from).to_vec()),
            Some("unitless".into()),
        )?,
    )?;
    bundle.add_spike_events(
        "spikes",
        spec(ChannelKind::SpikeEvents),
        SpikeEvents::new(times, ids, Some(peaks))?,
    )?;
    bundle.write(output)?;
    Ok(())
}
