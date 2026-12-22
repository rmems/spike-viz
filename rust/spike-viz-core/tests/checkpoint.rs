//! Both builds must read the persisted document without opening its checkpoint.
mod common;

use serde_json::json;
use spike_viz_core::bundle::{ExperimentBundle, TimeAxis};

fn saved() -> ExperimentBundle {
    ExperimentBundle::open(common::repo_root().join("fixtures/engram-parser/bundle")).unwrap()
}

#[test]
fn persisted_checkpoint_is_static_and_readable_without_parser() {
    let bundle = saved();
    let channel = bundle.channel("checkpoint").unwrap();
    assert_eq!(channel.layout.time_axis(), Some(TimeAxis::Static));
    assert_eq!(channel.producer, "engram-parser");
    assert_eq!(
        bundle.manifest().producers["engram-parser"]
            .version
            .as_deref(),
        Some("0.3.0")
    );
    let doc = bundle.load_document("checkpoint").unwrap();
    for key in [
        "timebase",
        "dimensions",
        "dt_seconds",
        "n_steps",
        "n_neurons",
    ] {
        assert!(doc.get(key).is_none());
    }
    assert_eq!(
        doc["moe"]["expert_groups"][0]["weight_kinds"],
        json!(["unknown"])
    );
    assert_eq!(doc["tensors"][0]["labels"], json!(["moe_expert_candidate"]));
    assert_eq!(doc["tensors"][0]["dtype"], "F16");
    assert_eq!(doc["tensors"][0]["packing/storage"], "unpacked");
    assert_eq!(
        doc["caption"]["sha256"],
        "8dfb6511a11aec1cd405d4ce7a8499834383952be11d0331fa433e645aed6e69"
    );
}

#[test]
fn opaque_manifest_values_follow_the_same_rules_in_both_builds() {
    let dir = common::temp_dir("opaque-manifest");
    let fixture = common::repo_root().join("fixtures/neuromod/lif/bundle.json");
    let text = std::fs::read_to_string(fixture).unwrap();
    let path = dir.join("bundle.json");
    let object = r#"{"$serde_json::private::Number":"123"}"#;
    let manifest = text.replace(
        r#""extensions": {}"#,
        &format!(r#""extensions": {{"sample": {object}}}"#),
    );
    std::fs::write(&path, manifest).unwrap();
    let bundle = ExperimentBundle::open(&dir).unwrap();
    assert_eq!(
        bundle.manifest().extensions["sample"]["$serde_json::private::Number"],
        "123"
    );
    for invalid in [
        text.replace("0.001", "1e999"),
        text.replace(r#""extensions": {}"#, r#""extensions": {"sample": 1e400}"#),
    ] {
        std::fs::write(&path, invalid).unwrap();
        assert!(ExperimentBundle::open(&dir).is_err());
    }
}

#[cfg(feature = "engram-parser")]
mod inspect {
    use super::*;
    use serde_json::Value;
    use std::fs;
    use std::process::{Command, Output};

    fn cli(path: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_spike-viz"));
        command
            .current_dir(common::repo_root())
            .args(["checkpoint", path]);
        command
    }

    fn report(output: Output) -> Value {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    #[test]
    fn gguf_normalizes_shapes_and_orders_rows_by_name() {
        let path = "fixtures/engram-parser/dense.gguf";
        let output = cli(path).output().unwrap();
        assert_eq!(output.stdout, cli(path).output().unwrap().stdout);
        let doc = report(output);
        assert_eq!(
            doc["caption"],
            json!({
                "parser":"engram-parser", "version":"0.3.0", "path":path,
                "format":"gguf", "files":["dense.gguf"], "index": null,
                "sha256":"548063a1d6d8e4a8acc0449763eb54a3b4903eed932e3f8926d1eb464fab89bf"
            })
        );
        assert_eq!(doc["metadata"]["llama.block_count"], 2);
        assert_eq!(doc["metadata"]["general.architecture"], "llama");
        assert_eq!(
            doc["tensors"],
            json!([
                {"name":"blk.0.ffn_down.weight","shape":[2,32],"dtype":"Q8_0",
                 "packing/storage":"packed","bytes":68,"source":"dense.gguf","labels":null},
                {"name":"token_embd.weight","shape":[2,3],"dtype":"F32",
                 "packing/storage":"unpacked","bytes":24,"source":"dense.gguf","labels":null}
            ])
        );
        assert!(doc.get("moe").is_none());
    }

    #[test]
    fn gguf_reports_only_enumerated_experts() {
        let doc = report(cli("fixtures/engram-parser/experts.gguf").output().unwrap());
        assert_eq!(
            doc["caption"]["sha256"],
            "e1a79497e1f784933394af8e5c048a0c4f0a1ffe006fddf9bf691ab685c857fa"
        );
        assert_eq!(
            doc["moe"],
            json!({"evidence":"list_experts","block_expert_pairs":[[0,0],[0,1],[0,2]]})
        );
        assert_eq!(doc["tensors"][0]["shape"], json!([3, 1, 32]));
    }

    #[test]
    fn directory_and_index_hash_the_same_resolved_files() {
        for path in [
            "fixtures/engram-parser/sharded",
            "fixtures/engram-parser/sharded/model.safetensors.index.json",
        ] {
            let doc = report(cli(path).output().unwrap());
            assert_eq!(doc["caption"]["path"], path);
            assert_eq!(doc["caption"]["format"], "safetensors");
            assert_eq!(doc["caption"]["index"], "model.safetensors.index.json");
            assert_eq!(
                doc["caption"]["sha256"],
                "d87e9af444c4d26fcd1450cf67b342496fb192189531b20c1c64577fb7bbe9e0"
            );
            assert_eq!(doc["metadata"]["index:total_size"], "4");
            assert_eq!(doc["tensors"][0]["name"], "a.weight");
            assert_eq!(doc["tensors"][1]["name"], "b.weight");
            assert_eq!(doc["tensors"][0]["labels"], json!([]));
            assert!(doc.get("moe").is_none());
        }
    }

    #[test]
    fn digest_tracks_index_and_each_shard_but_ignores_unreferenced_files() {
        use std::io::Write;
        let source = common::repo_root().join("fixtures/engram-parser/sharded");
        let dir = common::temp_dir("checkpoint-hash");
        let files = [
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ];
        for name in files {
            fs::copy(source.join(name), dir.join(name)).unwrap();
        }
        let digest =
            || report(cli(dir.to_str().unwrap()).output().unwrap())["caption"]["sha256"].clone();
        let original = digest();
        fs::copy(source.join(files[1]), dir.join("unreferenced.safetensors")).unwrap();
        assert_eq!(digest(), original);
        for name in files {
            let path = dir.join(name);
            if name == files[0] {
                fs::OpenOptions::new()
                    .append(true)
                    .open(&path)
                    .unwrap()
                    .write_all(b" ")
                    .unwrap();
            } else {
                let mut bytes = fs::read(&path).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(&path, bytes).unwrap();
            }
            assert_ne!(digest(), original, "{name}");
            fs::copy(source.join(name), path).unwrap();
        }
    }

    #[test]
    fn attach_preserves_experiment_and_matches_feature_off_fixture() {
        let src = "fixtures/neuromod/lif";
        let original = ExperimentBundle::open(common::repo_root().join(src)).unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let dst = scratch.path().join("attached");
        let path = "fixtures/engram-parser/experts.safetensors";
        let doc = report(
            cli(path)
                .args(["--attach", src])
                .arg(&dst)
                .output()
                .unwrap(),
        );
        assert_eq!(doc, report(cli(path).output().unwrap()));
        assert_eq!(doc["moe"]["evidence"], "safetensors manifest candidates");
        assert_eq!(doc, saved().load_document("checkpoint").unwrap());
        let attached = ExperimentBundle::open(&dst).unwrap();
        assert_eq!(attached.load_document("checkpoint").unwrap(), doc);
        assert_eq!(attached.manifest(), saved().manifest());
        assert_eq!(attached.timebase(), original.timebase());
        assert_eq!(attached.dimensions(), original.dimensions());
        assert_eq!(
            attached.load_series("modulators").unwrap(),
            original.load_series("modulators").unwrap()
        );
        assert_eq!(
            attached.load_spike_events("spikes").unwrap(),
            original.load_spike_events("spikes").unwrap()
        );
        assert!(original.channel("checkpoint").is_none());
        let duplicate = cli(path)
            .arg("--attach")
            .arg(&dst)
            .arg(dst.join("duplicate"))
            .output()
            .unwrap();
        assert!(!duplicate.status.success());
        assert!(String::from_utf8_lossy(&duplicate.stderr).contains("already has a checkpoint"));
        assert!(!dst.join("duplicate").exists());
    }

    #[test]
    fn closed_stdout_reports_the_published_bundle() {
        let scratch = tempfile::tempdir().unwrap();
        let dst = scratch.path().join("published");
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let output = cli("fixtures/engram-parser/dense.gguf")
            .args(["--attach", "fixtures/neuromod/lif"])
            .arg(&dst)
            .stdout(writer)
            .output()
            .unwrap();
        let message = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(3), "{message}");
        assert!(message.contains(dst.to_str().unwrap()));
        assert!(message.contains("stdout"));
        let bundle = ExperimentBundle::open(dst).unwrap();
        let saved = bundle.load_document("checkpoint").unwrap();
        assert_eq!(
            saved,
            report(cli("fixtures/engram-parser/dense.gguf").output().unwrap())
        );
    }

    #[test]
    fn closed_stdout_and_stderr_preserve_publication_status() {
        let scratch = tempfile::tempdir().unwrap();
        let dst = scratch.path().join("published");
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let status = cli("fixtures/engram-parser/dense.gguf")
            .args(["--attach", "fixtures/neuromod/lif"])
            .arg(&dst)
            .stderr(writer.try_clone().unwrap())
            .stdout(writer)
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(3));
        ExperimentBundle::open(dst)
            .unwrap()
            .load_document("checkpoint")
            .unwrap();
    }

    #[test]
    fn attachment_preserves_large_numbers_in_opaque_metadata() {
        let scratch = tempfile::tempdir().unwrap();
        let src = scratch.path().join("experiment");
        let dst = scratch.path().join("published");
        let fixture = common::repo_root().join("fixtures/neuromod/lif");
        fs::create_dir_all(src.join("channels")).unwrap();
        for name in ["membrane.npz", "modulators.npz", "spikes.npz"] {
            let channel = std::path::Path::new("channels").join(name);
            fs::copy(fixture.join(&channel), src.join(channel)).unwrap();
        }
        // Write literals directly so the fixture setup cannot round either number.
        let manifest = fs::read_to_string(fixture.join("bundle.json"))
            .unwrap()
            .replace(
                r#""extensions": {}"#,
                r#""extensions": {"sample": 18446744073709551617, "nested": {"$serde_json::private::Number": "123"}}"#,
            )
            .replace(
                r#""lif": {"#,
                r#""lif": {"metadata": {"value": 1.234567890123456789},"#,
            );
        fs::write(src.join("bundle.json"), manifest).unwrap();
        report(
            cli("fixtures/engram-parser/dense.gguf")
                .arg("--attach")
                .arg(&src)
                .arg(&dst)
                .output()
                .unwrap(),
        );
        let copy = ExperimentBundle::open(&dst).unwrap();
        let original = ExperimentBundle::open(&src).unwrap();
        assert_eq!(copy.manifest().extensions, original.manifest().extensions);
        assert_eq!(
            copy.manifest().extensions["nested"]["$serde_json::private::Number"],
            "123"
        );
        let saved = fs::read_to_string(dst.join("bundle.json")).unwrap();
        assert!(saved.contains("18446744073709551617"));
        assert!(saved.contains("1.234567890123456789"));
    }

    #[test]
    fn attach_returns_the_published_bundle_with_readable_channels() {
        use spike_viz_core::checkpoint::CheckpointReport;
        let scratch = tempfile::tempdir().unwrap();
        let out = scratch.path().join("attached");
        let root = common::repo_root();
        let source = ExperimentBundle::open(root.join("fixtures/neuromod/lif")).unwrap();
        let path = root.join("fixtures/engram-parser/dense.gguf");
        let report = CheckpointReport::inspect(path.to_str().unwrap()).unwrap();
        let copy = report.attach(&source, &out).unwrap();
        assert_eq!(copy.root(), out.canonicalize().unwrap());
        assert_eq!(
            &copy.load_document("checkpoint").unwrap(),
            report.document()
        );
        assert_eq!(
            copy.load_spike_events("spikes").unwrap(),
            source.load_spike_events("spikes").unwrap()
        );
    }

    #[cfg(windows)]
    #[test]
    fn attachment_publishes_beyond_max_path() {
        let scratch = tempfile::tempdir().unwrap();
        let parent = scratch.path().join("a".repeat(135)).join("b".repeat(135));
        fs::create_dir_all(&parent).unwrap();
        let dst = parent.join("attached");
        let doc = report(
            cli("fixtures/engram-parser/dense.gguf")
                .args(["--attach", "fixtures/neuromod/lif"])
                .arg(&dst)
                .output()
                .unwrap(),
        );
        let attached = ExperimentBundle::open(dst).unwrap();
        assert_eq!(attached.load_document("checkpoint").unwrap(), doc);
    }

    #[test]
    fn attachment_rejects_an_existing_empty_destination_without_writing() {
        let scratch = tempfile::tempdir().unwrap();
        let output = cli("fixtures/engram-parser/dense.gguf")
            .args(["--attach", "fixtures/neuromod/lif"])
            .arg(scratch.path())
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("must not already exist"));
        assert!(scratch.path().read_dir().unwrap().next().is_none());
    }

    #[test]
    fn attachment_rejects_destinations_inside_the_source_before_copying() {
        let scratch = tempfile::tempdir().unwrap();
        let src = scratch.path().join("source");
        let empty = src.join("empty");
        fs::create_dir_all(&empty).unwrap();
        fs::copy(
            common::repo_root().join("fixtures/neuromod/lif/bundle.json"),
            src.join("bundle.json"),
        )
        .unwrap();
        for dst in [&src, &empty, &src.join("new")] {
            let output = cli("fixtures/engram-parser/dense.gguf")
                .arg("--attach")
                .arg(&src)
                .arg(dst)
                .output()
                .unwrap();
            assert!(!output.status.success());
            assert!(String::from_utf8_lossy(&output.stderr).contains("outside the source bundle"));
        }
        assert!(!src.join("new").exists());
        assert!(empty.read_dir().unwrap().next().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_shard_names_fail_explicitly() {
        use std::os::unix::ffi::OsStrExt;
        let scratch = tempfile::tempdir().unwrap();
        let name = std::ffi::OsStr::from_bytes(b"shard-\xff.safetensors");
        let shard = scratch.path().join(name);
        let copied = fs::copy(
            common::repo_root().join("fixtures/engram-parser/experts.safetensors"),
            &shard,
        );
        // APFS can reject an invalid byte sequence at creation. On volumes
        // that accept it, exercise the parser preflight and name collision.
        #[cfg(target_os = "macos")]
        if let Err(err) = &copied {
            assert_eq!(
                err.raw_os_error(),
                Some(rustix::io::Errno::ILSEQ.raw_os_error())
            );
            assert!(scratch.path().read_dir().unwrap().next().is_none());
            return;
        }
        copied.unwrap();
        // The display name already exists, so checking after the parser
        // resolves its paths would be too late to detect the ambiguity.
        fs::copy(&shard, scratch.path().join("shard-\u{fffd}.safetensors")).unwrap();
        let output = cli(scratch.path().to_str().unwrap()).output().unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("filenames must be UTF-8"));
    }

    #[test]
    fn literal_replacement_character_in_utf8_shard_name_is_supported() {
        let scratch = tempfile::tempdir().unwrap();
        let name = "shard-\u{fffd}.safetensors";
        fs::copy(
            common::repo_root().join("fixtures/engram-parser/experts.safetensors"),
            scratch.path().join(name),
        )
        .unwrap();
        let doc = report(cli(scratch.path().to_str().unwrap()).output().unwrap());
        assert_eq!(doc["caption"]["files"], json!([name]));
    }

    #[test]
    fn attachment_preserves_float64_amplitudes_and_validates_before_publish() {
        use common::{write_npz_raw, RawMember};
        let scratch = tempfile::tempdir().unwrap();
        let src = scratch.path().join("source");
        let dst = scratch.path().join("out");
        let fixture = common::repo_root().join("fixtures/neuromod/lif");
        fs::create_dir_all(src.join("channels")).unwrap();
        for file in [
            "bundle.json",
            "channels/membrane.npz",
            "channels/modulators.npz",
        ] {
            fs::copy(fixture.join(file), src.join(file)).unwrap();
        }
        let spikes = src.join("channels/spikes.npz");
        let write_events = |step: i64| {
            let member = |name: &str, dtype: &str, bytes: [u8; 8]| RawMember {
                name: name.into(),
                descr: dtype.into(),
                shape: vec![1],
                data: bytes.to_vec(),
            };
            write_npz_raw(
                &spikes,
                &[
                    member("t", "<i8", step.to_le_bytes()),
                    member("neuron_id", "<i8", 0i64.to_le_bytes()),
                    member("amp", "<f8", (1.0 + f64::EPSILON).to_le_bytes()),
                ],
            );
        };
        let attach = || {
            cli("fixtures/engram-parser/dense.gguf")
                .arg("--attach")
                .arg(&src)
                .arg(&dst)
                .output()
                .unwrap()
        };

        // Bounds checks still apply to the copied bytes, even after earlier
        // payloads have been staged. Retry at the same path after repair.
        write_events(i64::MAX);
        assert!(!attach().status.success());
        assert!(!dst.exists());

        write_events(0);
        let original = fs::read(&spikes).unwrap();
        report(attach());
        let copied = dst.join("channels/spikes.npz");
        assert_eq!(fs::read(&copied).unwrap(), original);
        assert_eq!(fs::read(&spikes).unwrap(), original);
        assert!(!attach().status.success());
        assert_eq!(fs::read(copied).unwrap(), original);
    }

    #[cfg(unix)]
    #[test]
    fn special_files_are_rejected_before_format_detection() {
        use spike_viz_core::checkpoint::CheckpointReport;
        use std::os::unix::net::UnixListener;

        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("input.gguf");
        let _socket = UnixListener::bind(&path).unwrap();
        let path = path.to_str().unwrap();
        let expected = "expected a regular file or directory";
        let err = CheckpointReport::inspect(path).unwrap_err();
        assert!(err.to_string().contains(expected));
        let output = cli(path).output().unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }

    #[test]
    fn missing_malformed_and_incomplete_inputs_fail_without_a_report() {
        let dir = common::temp_dir("invalid-checkpoint");
        for name in ["broken.gguf", "broken.safetensors"] {
            fs::write(dir.join(name), b"truncated").unwrap();
        }
        let index = "model.safetensors.index.json";
        fs::copy(
            common::repo_root()
                .join("fixtures/engram-parser/sharded")
                .join(index),
            dir.join(index),
        )
        .unwrap();
        for name in ["missing.gguf", "broken.gguf", "broken.safetensors", index] {
            let output = cli(dir.join(name).to_str().unwrap()).output().unwrap();
            assert!(!output.status.success(), "{name}");
            assert!(output.stdout.is_empty());
            assert!(!output.stderr.is_empty());
        }
    }

    #[test]
    fn large_input_warns_before_format_detection() {
        // Unsupported suffix and no magic so the parser never allocates the file.
        let path = common::temp_dir("large-checkpoint").join("invalid.bin");
        fs::File::create(&path)
            .unwrap()
            .set_len(256 * 1024 * 1024)
            .unwrap();
        let output = cli(path.to_str().unwrap()).output().unwrap();
        fs::remove_file(path).unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.starts_with("warning: large input"));
        assert!(stderr.contains("GGUF"));
    }
}
