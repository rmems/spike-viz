mod common;

use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn render(dir: &Path, producers: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spike-viz"))
        .arg("timeline")
        .arg(dir)
        .args(producers)
        .output()
        .unwrap()
}

#[test]
fn critic_comparison_preserves_signed_constant_and_sparse_observations() {
    let dir = common::repo_root().join("fixtures/limbic-critic/objective");
    let out = render(&dir, &["simple", "td"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let svg = String::from_utf8(out.stdout).unwrap();
    assert!(svg.contains("config {\"alpha\":0.2}"));
    assert!(svg.contains("limbic-critic / simple / SimpleCritic"));
    let td = svg.split_once("limbic-critic / td / TDCritic").unwrap().1;
    assert!(td.contains("step 5, value -0.129"));
    assert_eq!(td.matches(", value 0.5</title>").count(), 5);
    assert!(td.contains("td-objective / objective (unitless)"));
    assert_eq!(svg.matches("<circle ").count(), 50);
    // All ten lanes record step 5 at the same x, with no observations at step 4.
    assert_eq!(svg.matches("cx=\"455.64\"").count(), 10);
    assert!(!svg.contains(">step 4,"));
}

fn copy_fixture(tag: &str) -> std::path::PathBuf {
    let src = common::repo_root().join("fixtures/limbic-critic/objective");
    let dir = common::temp_dir(tag);
    fs::create_dir_all(dir.join("channels")).unwrap();
    fs::copy(src.join("bundle.json"), dir.join("bundle.json")).unwrap();
    for entry in fs::read_dir(src.join("channels")).unwrap() {
        let file = entry.unwrap();
        fs::copy(file.path(), dir.join("channels").join(file.file_name())).unwrap();
    }
    dir
}

#[test]
fn metrics_and_auxiliary_traces_use_their_own_steps() {
    let dir = copy_fixture("independent-critic-step");
    let manifest = dir.join("bundle.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    let mut auxiliary = doc["channels"]["simple-objective"].clone();
    auxiliary["kind"] = "modulator_trace".into();
    auxiliary["columns"]["labels"][0] = "additional_reading".into();
    auxiliary["path"] = "channels/aux.npz".into();
    doc["channels"]["aux"] = auxiliary;
    doc["producers"]["simple"]["metadata"]["config"] =
        serde_json::json!({"note": "x".repeat(180), "tail_setting": 23});
    common::write_meta(&manifest, doc);
    common::write_npz_raw(
        &dir.join("channels/simple-objective.npz"),
        &[
            common::RawMember {
                name: "t".into(),
                descr: "<i8".into(),
                shape: vec![1],
                data: 4_i64.to_le_bytes().to_vec(),
            },
            common::RawMember {
                name: "values".into(),
                descr: "<f8".into(),
                shape: vec![1, 1],
                data: 2.5_f64.to_le_bytes().to_vec(),
            },
        ],
    );
    fs::copy(
        dir.join("channels/simple-objective.npz"),
        dir.join("channels/aux.npz"),
    )
    .unwrap();
    let out = render(&dir, &["simple"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let svg = String::from_utf8(out.stdout).unwrap();
    assert!(svg.contains("aux / additional_reading"));
    assert!(svg.contains("tail_setting"));
    let (description, visible) = svg.split_once("</desc>").unwrap();
    assert!(description.contains(&"x".repeat(180)));
    assert!(!visible.contains(&"x".repeat(70)));
    assert_eq!(svg.matches("cx=\"382.91\"").count(), 2);
    assert_eq!(svg.matches("step 4, value 2.5").count(), 2);
}

#[test]
fn concentration_series_can_share_the_canonical_field_names() {
    let dir = copy_fixture("critic-concentration");
    let manifest = dir.join("bundle.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    let mut extra = doc["channels"]["simple-modulators"].clone();
    extra["unit"] = "nM".into();
    extra["path"] = "channels/concentration.npz".into();
    doc["channels"]["concentration"] = extra;
    fs::copy(
        dir.join("channels/simple-modulators.npz"),
        dir.join("channels/concentration.npz"),
    )
    .unwrap();
    common::write_meta(&manifest, doc);
    let out = render(&dir, &["simple"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("concentration / dopamine (nM)"));
}

#[test]
fn invalid_vectors_fail_before_any_svg_is_emitted() {
    let dir = copy_fixture("invalid-critic");
    for (bad, reason) in [(f64::NAN, "finite"), (-0.25, "outside")] {
        common::write_npz_raw(
            &dir.join("channels/simple-modulators.npz"),
            &[
                common::RawMember {
                    name: "t".into(),
                    descr: "<i8".into(),
                    shape: vec![1],
                    data: 0_i64.to_le_bytes().to_vec(),
                },
                common::RawMember {
                    name: "values".into(),
                    descr: "<f8".into(),
                    shape: vec![1, 4],
                    data: [bad, 0.5, 0.0, 0.25]
                        .into_iter()
                        .flat_map(f64::to_le_bytes)
                        .collect(),
                },
            ],
        );
        let out = render(&dir, &["td", "simple"]);
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(reason),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stdout.is_empty());
    }
}
