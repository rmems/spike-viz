# Recorded neuromod timelines

From the repository root, plot a neuromod producer in a v1 experiment bundle on CPU:

```sh
cargo run --quiet --bin spike-viz -- timeline fixtures/neuromod/lif lif > lif.svg
```

The second argument after `timeline` selects a producer ID from `bundle.json`. Each state or modulator column gets a lane labelled with its recorded ID or name and unit. Each dot marks one observed value at its recorded step. Vertical limits are printed on every populated lane. The spike lane uses the same horizontal axis and places each event at its neuron ID. An empty event channel displays “no spikes recorded”. An omitted channel has no lane.

## Recording a bundle

Use the [experiment bundle contract](experiment-bundle.md). Set the producer name to `neuromod`, put the model name in `component`, and record the version, source revision, seed when applicable, and step convention. Write public neuron readings as `state_trace` series, modulator snapshots as `modulator_trace` series with source field names, and firing events as `spike_events`. Specify when in a tick each state was sampled in the channel description.

The checked-in two-neuron recording uses neuromod 0.7.0 at `a897cc91f7e97efb465d41247fa907e2c1f2332d`. Each of its 16 steps has a 1 ms display interval (sampling convention). The recorder samples both membrane potentials after integration and before checking for a spike. Neuron 0 receives a pulse and fires on steps 5, 7 and 9. Neuron 1 receives zero input and stays silent. Modulator values are simultaneous readings of `NeuroModulators::from_signals` on a prescribed signal sequence. The recording is deterministic and uses no random seed.

To regenerate into a fresh directory whose parent exists:

```sh
cargo run --locked --manifest-path scripts/trace-fixtures/Cargo.toml --bin neuromod -- lif-recording
```

The standalone recorder is the only build that links neuromod.
