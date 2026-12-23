# CPU walker occupancy

Run from the Spike-Viz workspace root.

```sh
cargo run --locked --example walker_occupancy -- target/walker-occupancy.png
cargo test --locked --example walker_occupancy
```

The example renders the first case in [walker-occupancy.json](walker-occupancy.json).
Each tick contributes one visit to the bin containing the selected walker ID.
The chart shows **occupancy**. It makes no claim about firing rates, elapsed time
or observed neural activity. The PNG's `Description` text chunk carries the
fixture identity, source revision, test source hash, axis labels and each bar's
edges, center and integer tick count.

The six IDs 0, 63, 64, 1983, 1984 and 2047 span 32 bins of width 64.
The last interval is [1984, 2048). The four visible bars have centers
32, 96, 1952 and 2016 with counts 2, 1, 1 and 2. The other 28 bins are empty.

## Reference and scope

These are numerical software-test results from [NeuroGenesis #80](https://github.com/rmems/NeuroGenesis/pull/80),
commit `14d68e6fdbeef3714589519c60caabe7bcb13f35`. The JSON records the SHA-256
of the committed [Julia test source](https://github.com/rmems/NeuroGenesis/blob/14d68e6fdbeef3714589519c60caabe7bcb13f35/test/runtests.jl#L698-L740).
No upstream source code, reference images or historical telemetry are included.

To reproduce the numbers at that revision, run the five input triples from
the linked tests through [walker_density_bins_and_counts](https://github.com/rmems/NeuroGenesis/blob/14d68e6fdbeef3714589519c60caabe7bcb13f35/src/kernels.jl#L206-L216)
with `CPUBackend()`, then apply [bin_centers](https://github.com/rmems/NeuroGenesis/blob/14d68e6fdbeef3714589519c60caabe7bcb13f35/plot_latent_space.jl#L90-L92)
to the returned edges. The two fractional-width cases check exact assignment
at IDs 8 and 50. The other cases cover the default boundaries, empty input and
a single possible walker. Only the tests use the input IDs to recount visits.

For the visual reference, render the [occupancy panel](https://github.com/rmems/NeuroGenesis/blob/14d68e6fdbeef3714589519c60caabe7bcb13f35/plot_latent_space.jl#L162-L175)
alone with the default boundary case, empty GPU suffix, Julia 1.12.7,
Plots 1.41.6, GR, Helvetica, 1400 × 1200 at 180 dpi. Compare the four
bar rectangles after mapping the Rust plot area to the Julia plot area.
Allow two reference pixels for outlines and antialiasing. Fonts, colors
and surrounding margins differ. The Rust tests decode all five PNGs and
check every plot pixel against the expected bins, with exact semantic values.
No Julia installation, system fonts or GPU are needed to run them.

This fixture has no clock or neuron population. It stays outside the v1
experiment bundle until there is a real parent experiment. The example
accepts only an output path and embeds the test data. It leaves the path
raster, overlay, scientific calculations and Julia dashboard in NeuroGenesis.
