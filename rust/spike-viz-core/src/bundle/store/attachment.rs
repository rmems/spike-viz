//! Lossless, staged attachment of a checkpoint to an existing experiment.

use super::{
    payload_path, BundleBuilder, BundleError, ChannelLayout, ChannelSpec, ExperimentBundle, Payload,
};
use std::fs;
use std::path::Path;

impl ExperimentBundle {
    fn validate_payloads(&self) -> Result<(), BundleError> {
        for (id, channel) in &self.manifest.channels {
            match channel.layout {
                ChannelLayout::Events { .. } => {
                    self.load_spike_events(id)?;
                }
                ChannelLayout::Series { .. } => {
                    self.load_series(id)?;
                }
                ChannelLayout::Document { .. } => {
                    self.load_document(id)?;
                }
                ChannelLayout::Unsupported { ref reason, .. } => {
                    return Err(BundleError::ChannelUnsupported {
                        id: id.clone(),
                        reason: reason.clone(),
                    });
                }
            }
        }
        Ok(())
    }
}

impl BundleBuilder {
    /// Stage beside the destination so failed writes and validation errors
    /// leave the requested output available for retry.
    pub(crate) fn write_attachment(
        mut self,
        source: &ExperimentBundle,
        out: &Path,
    ) -> Result<ExperimentBundle, BundleError> {
        let out = std::path::absolute(out)?;
        let existing = out.try_exists()?;
        let parent = out.parent().ok_or_else(|| {
            BundleError::Invalid("expected an output directory below the filesystem root".into())
        })?;
        // Check both the staging parent and any existing destination
        // (which may itself be a link into the original experiment).
        if parent.canonicalize()?.starts_with(source.root())
            || (existing && out.canonicalize()?.starts_with(source.root()))
        {
            return Err(BundleError::Invalid(
                "attachment destination must be outside the source bundle".into(),
            ));
        }
        if existing || out.is_symlink() {
            return Err(BundleError::Invalid(
                "attachment destination must not already exist".into(),
            ));
        }
        self.copy_channels_from(source)?;
        let stage = tempfile::tempdir_in(parent)?;
        let copy = self.write(stage.path())?;
        copy.validate_payloads()?;
        // Publish channels and manifest together, including on Windows where
        // rename cannot replace an existing empty directory.
        fs::rename(stage.path(), &out)?;
        ExperimentBundle::open(out)
    }

    /// Keep original payload bytes for checkpoint attachment. In particular,
    /// the rendering reader narrows float64 amplitudes to float32. Validate
    /// the staged copies before publishing them instead of re-encoding them.
    fn copy_channels_from(&mut self, bundle: &ExperimentBundle) -> Result<(), BundleError> {
        for (id, channel) in &bundle.manifest.channels {
            let spec = ChannelSpec {
                kind: channel.kind.clone(),
                producer: channel.producer.clone(),
                description: channel.description.clone(),
            };
            let mut layout = channel.layout.clone();
            let kind = layout.kind();
            match &mut layout {
                ChannelLayout::Events { path }
                | ChannelLayout::Series { path, .. }
                | ChannelLayout::Document { path } => {
                    let kind = kind.expect("supported layout");
                    self.check_channel(id, &spec, kind)?;
                    *path = payload_path(id, kind);
                    let source = bundle.payload(id, kind)?;
                    self.channels
                        .insert(id.clone(), (spec, Payload::Copy { source, layout }));
                }
                ChannelLayout::Unsupported { reason, .. } => {
                    return Err(BundleError::ChannelUnsupported {
                        id: id.clone(),
                        reason: reason.clone(),
                    })
                }
            }
        }
        Ok(())
    }
}
