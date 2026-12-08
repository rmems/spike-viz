# Compare recorded limbic-critic configurations

Plot the two critic configurations that observed the same objective sequence:

```sh
cargo run --quiet --bin spike-viz -- timeline fixtures/limbic-critic/objective simple td > critics.svg
```

Each producer ID selects one configuration in the same [experiment bundle](experiment-bundle.md). The figure displays the selected configurations in argument order on a common step axis. Modulator columns retain their source names. For the built-in critics, dopamine shares a signed scale across configurations and the other three fields use a 0–1 scale. The companion metric lanes show the producer's objective or reward readings at their own recorded steps. Missing steps stay empty.

## Artifact adapter

Record each configuration as a producer named `limbic-critic`. Set `component` to the critic type and `metadata.config` to its configuration object (empty for a parameterless critic). Record the release, source commit, seed when applicable, and the bundle timebase. In a critic-only bundle the required neuron dimension may be 1 and is unused by every labelled series.

Write each observed `ModulatorVector` to a `modulator_trace` series with unit `unitless`. Name the four columns `dopamine`, `serotonin`, `acetylcholine`, and `norepinephrine` in their stored order. For optional rewards or objectives, add a `metrics` series with the same producer ID, original labels, units and sample steps. Each series can have its own sampling cadence. The renderer checks the known bounds for `SimpleCritic` and `TDCritic`. Custom critics use their observed ranges.

At least one modulator series must contain the complete four-field vector.
Additional modulator series use their recorded labels, units, and ranges.
Each metric lane displays its own observed range. Read its limits when
comparing magnitudes across configurations.

## Fixture provenance

The recorder calls limbic-critic 0.3.0 at `9bf0c79f5a47fac9c5b921dd9011b013d1ae52bb` for both `SimpleCritic` and `TDCritic` (alpha 0.2). It records after each observation at steps 0, 2, 5, 7 and 11. The timebase uses a 1 ms display interval. Both configurations are deterministic. At step 5 the TD critic records negative dopamine and the simple critic records zero. Serotonin stays constant at 0.5 in both recordings.

To regenerate into a fresh directory whose parent exists:

```sh
cargo run --locked --manifest-path scripts/trace-fixtures/Cargo.toml --bin critic -- critic-recording
```
