mod common;

use std::process::Command;

#[test]
fn lif_recording_preserves_steps_neuron_ids_and_channel_labels() {
    let output = Command::new(env!("CARGO_BIN_EXE_spike-viz"))
        .arg("timeline")
        .arg(common::repo_root().join("fixtures/neuromod/lif"))
        .arg("lif")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let svg = String::from_utf8(output.stdout).unwrap();
    assert!(svg.contains("a897cc91f7e97efb465d41247fa907e2c1f2332d"));
    assert!(svg.contains("bundle N 2"));
    assert!(svg.contains("T 16"));
    assert!(svg.contains("Producer recording"));
    assert!(svg.contains("after integrate, before check_fire"));
    for name in ["dopamine", "serotonin", "acetylcholine", "norepinephrine"] {
        assert!(svg.contains(&format!("modulators / {name} (unitless)")));
    }
    let spikes = svg.split_once("spikes / neuron ID").unwrap().1;
    assert_eq!(spikes.matches("<circle ").count(), 3);
    for t in [5, 7, 9] {
        assert!(spikes.contains(&format!("step {t}, value 0</title>")));
    }
    // State, modulator and event samples at tick 5 share one coordinate.
    assert_eq!(svg.matches("cx=\"358.67\"").count(), 7);
    assert!(svg.contains("membrane / neuron 1"));
}
