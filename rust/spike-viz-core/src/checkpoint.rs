//! Read-only checkpoint inspection. Only producing the static document needs
//! engram-parser. Any bundle reader can load it with `load_document`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::path::Path;

use engram_parser::{
    list_experts, open_checkpoint, AnyCheckpoint, Checkpoint, CheckpointSource, MetadataValue,
    SourceKind, TensorDType,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::bundle::{
    BundleAdapter, BundleBuilder, BundleError, ChannelKind, ChannelSpec, ExperimentBundle,
    Producer, BUNDLE_VERSION,
};

const CHECKPOINT: &str = "checkpoint";
const PARSER: &str = "engram-parser";
const VERSION: &str = "0.3.0";

/// The CLI report is also the exact payload of the static checkpoint channel.
#[derive(Debug)]
pub struct CheckpointReport(Value);

fn validate_checkpoint_path(path: &str) -> Result<(), BundleError> {
    // Format detection reads a prefix from every non-directory input.
    // Opening a FIFO here could wait indefinitely for a writer.
    let info = std::fs::metadata(path)
        .map_err(|err| BundleError::Invalid(format!("checkpoint {path:?}: {err}")))?;
    if !info.is_file() && !info.is_dir() {
        return Err(BundleError::Invalid(format!(
            "checkpoint {path:?}: expected a regular file or directory"
        )));
    }
    // 0.3.0 reopens directory entries using display names. Check native
    // names before parsing so two different entries cannot alias that way.
    if info.is_dir() {
        for entry in std::fs::read_dir(path)? {
            if entry?.file_name().to_str().is_none() {
                return Err(BundleError::Invalid(
                    "checkpoint directory filenames must be UTF-8".into(),
                ));
            }
        }
    }
    Ok(())
}

impl CheckpointReport {
    /// Inspect an immutable checkpoint. GGUF is loaded into memory by 0.3.0.
    pub fn inspect(path: &str) -> Result<Self, BundleError> {
        validate_checkpoint_path(path)?;
        let checkpoint = open_checkpoint(path)
            .map_err(|err| BundleError::Invalid(format!("checkpoint {path:?}: {err}")))?;
        let source = checkpoint.source();
        // 0.3.0 derives source.files from tensor locations. A directory
        // containing a metadata-only shard can otherwise get a partial digest.
        if let Some(st) = checkpoint.as_safetensors() {
            if source.kind != SourceKind::SingleFile
                && st.manifest().checkpoint.shard_count != source.files.len()
            {
                return Err(BundleError::Unsupported(
                    "parser did not identify every shard for checkpoint hashing".into(),
                ));
            }
        }
        let metadata: BTreeMap<_, _> = checkpoint
            .metadata()
            .iter()
            .map(|(key, value)| (key, metadata_value(value)))
            .collect();
        let mut report = json!({
            "caption": {
                "parser": PARSER,
                "version": VERSION,
                "path": path,
                "format": source.format.as_str(),
                "sha256": digest(source)?,
                "index": source.index_file,
                "files": source.files,
            },
            "metadata": metadata,
            "tensors": inventory(&checkpoint),
        });
        add_expert_evidence(&mut report, checkpoint);
        Ok(Self(report))
    }

    /// Write a new bundle with the same experiment and one additional document.
    /// The destination must be a new path outside the source with an existing parent.
    /// Avoid bind mounts of source subdirectories. Their visible ancestors
    /// can omit the source root, so containment checks cannot identify them.
    /// Refuse to rewrite a manifest if the writer would lose unknown fields.
    pub fn attach(
        &self,
        source: &ExperimentBundle,
        out: impl AsRef<Path>,
    ) -> Result<ExperimentBundle, BundleError> {
        let manifest = source.manifest();
        if manifest.version != BUNDLE_VERSION || !manifest.unrecognized.is_empty() {
            return Err(BundleError::Unsupported(
                "checkpoint attachment needs a fully understood bundle manifest".into(),
            ));
        }
        if source.channel(CHECKPOINT).is_some() {
            return Err(BundleError::Invalid(
                "source bundle already has a checkpoint channel. Use the original bundle.".into(),
            ));
        }
        let mut builder = BundleBuilder::new(manifest.timebase, manifest.dimensions)?;
        for (id, producer) in &manifest.producers {
            builder.add_producer(id, producer.clone())?;
        }
        for (namespace, value) in &manifest.extensions {
            builder.add_extension(namespace, value.clone())?;
        }
        builder.contribute(self)?;
        builder.write_attachment(source, out.as_ref())
    }

    pub fn document(&self) -> &Value {
        &self.0
    }
}

impl BundleAdapter for CheckpointReport {
    fn contribute(&self, bundle: &mut BundleBuilder) -> Result<(), BundleError> {
        let mut producer = Producer::new(PARSER);
        producer.version = Some(VERSION.into());
        bundle.add_producer(PARSER, producer)?;
        // A static checkpoint has no sampling interval or neuron grid.
        bundle.add_document(
            CHECKPOINT,
            ChannelSpec::new(ChannelKind::Diagnostics, PARSER),
            self.0.clone(),
        )
    }
}

fn metadata_value(value: &MetadataValue) -> Value {
    match value {
        MetadataValue::UInt(n) => json!(n),
        MetadataValue::Int(n) => json!(n),
        MetadataValue::F32(n) if n.is_finite() => json!(n),
        MetadataValue::F64(n) if n.is_finite() => json!(n),
        // Preserve strings and non-finite values (JSON numbers cannot encode them).
        _ => Value::String(value.to_string()),
    }
}

fn storage_label(dtype: &TensorDType, native: &str, safetensors: bool) -> &'static str {
    if dtype.is_packed() {
        "packed"
    } else if dtype.element_size().is_some()
        || (safetensors && engram_parser::safetensors::dtype_size_bytes(native).is_some())
    {
        "unpacked"
    } else {
        "unknown"
    }
}

fn inventory(checkpoint: &AnyCheckpoint) -> Vec<Value> {
    let labels: BTreeMap<_, _> = checkpoint
        .as_safetensors()
        .into_iter()
        .flat_map(|st| &st.manifest().tensors)
        .map(|record| (record.name.as_str(), &record.labels))
        .collect();
    let mut tensors: Vec<_> = checkpoint.tensors().iter().collect();
    tensors.sort_by_key(|tensor| &tensor.name);
    tensors
        .into_iter()
        .map(|tensor| {
            let packing = storage_label(
                &tensor.dtype,
                &tensor.native_dtype,
                checkpoint.as_safetensors().is_some(),
            );
            json!({
                "name": tensor.name,
                "shape": tensor.shape.dims(),
                "dtype": tensor.native_dtype,
                "packing/storage": packing,
                "bytes": tensor.byte_len,
                "source": tensor.location.source,
                "labels": labels.get(tensor.name.as_str()),
            })
        })
        .collect()
}

// Replace this bridge with engram-parser's unified topology API when released
// (rmems/engram-parser#128). Only relay the two sources of evidence in 0.3.0.
fn add_expert_evidence(report: &mut Value, checkpoint: AnyCheckpoint) {
    if let AnyCheckpoint::Gguf(backend) = checkpoint {
        add_gguf_experts(report, backend.into_layout(), 1_000_000);
        return;
    }
    let Some(st) = checkpoint.as_safetensors() else {
        return;
    };
    let candidates = &st.manifest().candidates;
    if candidates.expert_tensors.is_empty() {
        return;
    }
    let groups: Vec<_> = candidates
        .expert_groups
        .iter()
        .map(|group| {
            json!({
                "group": group.group_key,
                "layer_hint": group.layer_hint,
                "expert_indices": group.expert_indices,
                "weight_kinds": group.weight_kinds,
                "tensors": group.tensor_names,
            })
        })
        .collect();
    report["moe"] = json!({
        "evidence": "safetensors manifest candidates",
        "expert_tensors": candidates.expert_tensors,
        "router_tensors": candidates.router_tensors,
        "expert_groups": groups,
    });
}

fn add_gguf_experts(report: &mut Value, mut layout: engram_parser::GgufLayout, budget: usize) {
    // In 0.3.0 list_experts takes the union of independent tensor results.
    // Reuse the owned layout one entry at a time so dense tensors cost no
    // pairs. Only the parser decides which names represent experts.
    let mut experts = BTreeSet::new();
    let mut remaining = budget;
    for (name, mut tensor) in std::mem::take(&mut layout.tensors) {
        // 0.3.0 emits either zero pairs, one fixed pair, or one per outer
        // slice. For an oversized tensor, two slices suffice to distinguish
        // expansion from the two dimension-independent results. This only
        // bounds the temporary layout passed to list_experts, never inventory.
        let limited = match tensor.dims.as_mut_slice() {
            [_, .., outer] if *outer > remaining && *outer > 2 => {
                *outer = 2;
                true
            }
            _ => false,
        };
        layout.tensors.insert(name, tensor);
        let pairs = list_experts(&layout);
        layout.tensors.clear();
        if pairs.len() > remaining || (limited && pairs.len() > 1) {
            report["moe_omitted"] = json!(format!(
                "GGUF expert enumeration exceeded {budget} pairs before deduplication"
            ));
            return;
        }
        remaining -= pairs.len();
        experts.extend(pairs);
    }
    if !experts.is_empty() {
        report["moe"] = json!({
            "evidence": "list_experts",
            "block_expert_pairs": experts,
        });
    }
}

// See docs/checkpoints.md for the framed multi-file digest. Only use names
// resolved by the parser. Never discover shards or interpret the index here.
fn digest(source: &CheckpointSource) -> io::Result<String> {
    let mut hash = Sha256::new();
    if source.kind == SourceKind::SingleFile {
        io::copy(&mut File::open(&source.path)?, &mut hash)?;
    } else {
        let mut shards = source.files.iter().collect::<Vec<_>>();
        shards.sort_unstable();
        for name in source.index_file.iter().chain(shards) {
            hash_file(&mut hash, &source.root, name)?;
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn hash_file(hash: &mut Sha256, root: &Path, name: &str) -> io::Result<()> {
    // 0.3.0 can recover a non-UTF-8 path internally but only exposes
    // its display name. A literal replacement character is valid UTF-8.
    let path = root.join(name);
    if name.contains(char::REPLACEMENT_CHARACTER) && !path.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("cannot hash {name:?}: shard and index filenames must be UTF-8"),
        ));
    }
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    hash.update((name.len() as u64).to_le_bytes());
    hash.update(name.as_bytes());
    hash.update(size.to_le_bytes());
    if io::copy(&mut file, hash)? != size {
        return Err(io::Error::other(format!(
            "checkpoint file changed size: {name}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_uses_native_safetensors_width_for_unnormalized_types() {
        // Native labels from engram-parser 0.3.0's
        // accepts_current_additional_safetensors_dtypes fixture.
        for native in ["F8_E8M0", "C64"] {
            let dtype = TensorDType::Other(native.into());
            assert_eq!(storage_label(&dtype, native, true), "unpacked");
            assert_eq!(storage_label(&dtype, native, false), "unknown");
        }
        assert_eq!(storage_label(&TensorDType::U4, "U4", true), "packed");
    }

    fn fixture_layout(name: &str) -> engram_parser::GgufLayout {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/engram-parser");
        engram_parser::GgufBackend::open(dir.join(name))
            .unwrap()
            .into_layout()
    }

    #[test]
    fn gguf_budget_bounds_each_call_and_total_enumeration() {
        // Three projections of three slices each, even though the parser
        // ultimately deduplicates the nine insertions to three pairs.
        for budget in [2, 8] {
            let mut report = json!({});
            add_gguf_experts(&mut report, fixture_layout("experts.gguf"), budget);
            assert!(report.get("moe").is_none());
            assert!(report["moe_omitted"]
                .as_str()
                .unwrap()
                .contains(&format!("{budget} pairs")));
        }
    }

    #[test]
    fn dense_tensors_do_not_consume_the_expert_budget() {
        // Only tensor directory entries participate in list_experts.
        let mut layout = fixture_layout("experts.gguf");
        layout.tensors.extend(fixture_layout("dense.gguf").tensors);
        // Exercise the same embedding above the nine-pair budget as well.
        let embedding = layout.tensors.get_mut("token_embd.weight").unwrap();
        *embedding.dims.last_mut().unwrap() = 10;
        let expected = list_experts(&layout);
        assert_eq!(expected, [(0, 0), (0, 1), (0, 2)]);
        let mut report = json!({});
        add_gguf_experts(&mut report, layout, 9);
        assert_eq!(report["moe"]["block_expert_pairs"], json!(expected));
        assert!(report.get("moe_omitted").is_none());
    }
}
