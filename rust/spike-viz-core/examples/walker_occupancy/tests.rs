use super::*;

fn fixture() -> Fixture {
    serde_json::from_str(GOLDEN).unwrap()
}

#[test]
fn cpu_golden_cases_match_neurogenesis_80() {
    let data = fixture();
    assert_eq!(data.fixture, "neurogenesis.walker-occupancy.v1");
    assert_eq!(data.kind, "software-test");
    assert_eq!(data.revision, "14d68e6fdbeef3714589519c60caabe7bcb13f35");
    assert_eq!(
        data.runtests_sha256,
        "2e20bdf76b2ba6c27c4856a99c99bb74308f63effe6533a7fadc2ebe81e8d5b0"
    );

    let inputs: &[(&[u32], usize, u32)] = &[
        (&[0, 63, 64, 1983, 1984, 2047], 32, 2047),
        (&[], 4, 7),
        (&[0], 1, 0),
        (&[7, 8, 9], 14, 15),
        (&[49, 50, 51], 22, 99),
    ];
    assert_eq!(data.cases.len(), inputs.len());
    for (case, &(ids, n, max)) in data.cases.iter().zip(inputs) {
        assert_eq!(
            (case.walkers.as_slice(), case.n_bins, case.max_walker),
            (ids, n, max)
        );
        let bars = case.bars().unwrap();
        assert_eq!(case.centers.len(), n);
        // Use integer membership only in the test. The renderer receives counts.
        let mut expected = vec![0; n];
        for &id in ids {
            expected[id as usize * n / (max as usize + 1)] += 1;
        }
        assert_eq!(case.counts, expected);
        for (i, bar) in bars.iter().enumerate() {
            assert_eq!(bar.left, (i * (max as usize + 1)) as f64 / n as f64);
            assert_eq!(bar.right, ((i + 1) * (max as usize + 1)) as f64 / n as f64);
            assert_eq!(bar.center, case.centers[i]);
            assert_eq!(bar.ticks, expected[i]);
        }
    }
}

#[test]
fn decoded_panels_preserve_bar_footprints_and_labels() {
    let data = fixture();
    for case in &data.cases {
        let bytes = render(&data, case).unwrap();
        let mut reader = png::Decoder::new(&bytes[..]).read_info().unwrap();
        let mut pixels = vec![0; reader.output_buffer_size()];
        let frame = reader.next_frame(&mut pixels).unwrap();
        assert_eq!((frame.width, frame.height), (1184, 480));
        let chunks = &reader.info().uncompressed_latin1_text;
        let field = |name| &chunks.iter().find(|c| c.keyword == name).unwrap().text;
        assert_eq!(field("Title"), "Best Walker Occupancy");
        let report: serde_json::Value = serde_json::from_str(field("Description")).unwrap();
        assert_eq!(report["x"], "Best Walker Index");
        assert_eq!(report["y"], "Tick Count");
        assert_eq!(report["revision"], data.revision);
        assert_eq!(report["kind"], "software-test");
        assert_eq!(report["bars"].as_array().unwrap().len(), case.n_bins);

        // Compare every plot pixel with the pinned counts. Boundaries round
        // once to the nearest pixel, including both ends of the plot.
        let peak = *case.counts.iter().max().unwrap();
        for (i, &count) in case.counts.iter().enumerate() {
            let bar = &report["bars"][i];
            assert_eq!(bar["center"], case.centers[i]);
            assert_eq!(bar["ticks"], count);
            assert_eq!(bar["left"], case.edges[i]);
            assert_eq!(bar["right"], case.edges[i + 1]);
            let x = |j: usize| 80 + (1024 * j + case.n_bins / 2) / case.n_bins;
            let top = 384 - 256 * count / peak.max(1);
            assert_bar_pixels(&pixels, x(i)..x(i + 1), top as usize);
        }
    }
}

fn assert_bar_pixels(pixels: &[u8], columns: std::ops::Range<usize>, top: usize) {
    for y in 128..384 {
        for col in columns.clone() {
            let offset = 3 * (y * 1184 + col);
            let pixel = &pixels[offset..offset + 3];
            if y < top {
                assert!(
                    pixel == BACKGROUND || pixel == GRID,
                    "empty at ({col}, {y})"
                );
                continue;
            }
            let outline = col == columns.start || col + 1 == columns.end;
            let expected = if outline { BORDER } else { CORAL };
            assert_eq!(pixel, expected, "occupied at ({col}, {y})");
        }
    }
}

#[test]
fn pixel_boundaries_give_each_supported_bin_at_least_one_column() {
    for n_bins in 1..=PLOT_WIDTH {
        assert_eq!(bin_column(0, n_bins), LEFT);
        assert_eq!(bin_column(n_bins, n_bins), LEFT + PLOT_WIDTH);
        for index in 0..n_bins {
            assert!(bin_column(index, n_bins) < bin_column(index + 1, n_bins));
        }
    }
}

#[test]
fn malformed_histograms_fail_before_encoding() {
    let data = fixture();
    let mut case = fixture().cases.remove(0);
    case.edges[32] = 2047.0;
    assert!(render(&data, &case).is_err());
    case.edges[32] = 2048.0;
    case.edges[1] = f64::NAN;
    assert!(render(&data, &case).is_err());
    case.edges[1] = 64.0;
    case.counts[0] = 257;
    assert!(render(&data, &case).is_err());
    case.counts[0] = 2;
    case.counts.pop();
    assert!(render(&data, &case).is_err());
    case.n_bins = 0;
    case.edges = vec![0.0];
    case.counts.clear();
    assert!(render(&data, &case).is_err());
    let mut record: serde_json::Value = serde_json::from_str(GOLDEN).unwrap();
    for invalid in [serde_json::json!(-1), serde_json::json!(0.5)] {
        record["cases"][0]["counts"][0] = invalid;
        assert!(serde_json::from_value::<Fixture>(record.clone()).is_err());
    }
}
