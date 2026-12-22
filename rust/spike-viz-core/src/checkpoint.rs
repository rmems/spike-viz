//! Read-only checkpoint inspection. Only producing the static document needs
//! engram-parser. Any bundle reader can load it with `load_document`.

use std::collections::BTreeMap;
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
    BundleAdapter, BundleBuilder, BundleError, ChannelKind, ChannelLayout, ChannelSpec,
    ExperimentBundle, Producer, BUNDLE_VERSION,
};

const PARSER: &str = "engram-parser";
const VERSION: &str = "0.3.0";

/// The CLI report is also the exact payload of the static checkpoint channel.
#[derive(Debug)]
pub struct CheckpointReport(Value);

impl CheckpointReport {
    /// Inspect an immutable checkpoint. GGUF is loaded into memory by 0.3.0.
    pub fn inspect(path: &str) -> Result<Self, BundleError> {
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
        if let Some(summary) = expert_evidence(&checkpoint) {
            report["moe"] = summary;
        }
        Ok(Self(report))
    }

    /// Write a new bundle with the same experiment and one additional document.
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
        let mut builder = BundleBuilder::new(manifest.timebase, manifest.dimensions)?;
        for (id, producer) in &manifest.producers {
            builder.add_producer(id, producer.clone())?;
        }
        for (namespace, value) in &manifest.extensions {
            builder.add_extension(namespace, value.clone())?;
        }
        for (id, channel) in &manifest.channels {
            let spec = ChannelSpec {
                kind: channel.kind.clone(),
                producer: channel.producer.clone(),
                description: channel.description.clone(),
            };
            match &channel.layout {
                ChannelLayout::Events { .. } => {
                    builder.add_spike_events(id, spec, source.load_spike_events(id)?)?
                }
                ChannelLayout::Series { .. } => {
                    builder.add_series(id, spec, source.load_series(id)?)?
                }
                ChannelLayout::Document { .. } => {
                    builder.add_document(id, spec, source.load_document(id)?)?
                }
                ChannelLayout::Unsupported { reason, .. } => {
                    return Err(BundleError::ChannelUnsupported {
                        id: id.clone(),
                        reason: reason.clone(),
                    })
                }
            }
        }
        builder.contribute(self)?;
        builder.write(out)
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
            "checkpoint",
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
            let packing = match &tensor.dtype {
                TensorDType::Other(_) => "unknown",
                dtype if dtype.is_packed() => "packed",
                dtype if dtype.element_size().is_some() => "unpacked",
                _ => "unknown",
            };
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
fn expert_evidence(checkpoint: &AnyCheckpoint) -> Option<Value> {
    if let Some(layout) = checkpoint.as_gguf() {
        let experts = list_experts(layout);
        return (!experts.is_empty()).then(|| {
            json!({
                "evidence": "list_experts",
                "block_expert_pairs": experts,
            })
        });
    }
    let candidates = &checkpoint.as_safetensors()?.manifest().candidates;
    if candidates.expert_tensors.is_empty() {
        return None;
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
    Some(json!({
        "evidence": "safetensors manifest candidates",
        "expert_tensors": candidates.expert_tensors,
        "router_tensors": candidates.router_tensors,
        "expert_groups": groups,
    }))
}

// See docs/checkpoints.md for the framed multi-file digest. Only use names
// resolved by the parser. Never rescan a directory or interpret the index.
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
    let mut file = File::open(root.join(name))?;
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
