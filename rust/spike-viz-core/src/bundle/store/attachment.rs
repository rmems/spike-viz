//! Lossless, staged attachment of a checkpoint to an existing experiment.

use super::{
    payload_path, BundleBuilder, BundleError, ChannelLayout, ChannelSpec, ExperimentBundle, Payload,
};
use std::io;
use std::path::Path;

fn private_stage(parent: &Path) -> io::Result<tempfile::TempDir> {
    let builder = &mut tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Set the mode at creation, before writing any experiment bytes.
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder.tempdir_in(parent)
}

// The early existence check is only a diagnostic. A destination created
// during validation must also be rejected by the rename itself.
#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn publish(stage: &Path, out: &Path) -> io::Result<()> {
    use rustix::fs::{renameat_with, RenameFlags, CWD};
    renameat_with(CWD, stage, CWD, out, RenameFlags::NOREPLACE)?;
    Ok(())
}

#[cfg(windows)]
fn publish(stage: &Path, out: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileExW;

    fn wide(path: &Path) -> io::Result<Vec<u16>> {
        let mut units: Vec<_> = path.as_os_str().encode_wide().collect();
        if units.contains(&0) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"));
        }
        units.push(0);
        Ok(units)
    }

    let from = wide(stage)?;
    let to = wide(out)?;
    // SAFETY: both NUL-terminated UTF-16 buffers live through the call.
    // Zero flags prohibit replacement and cross-volume copying.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple"
)))]
fn publish(_stage: &Path, _out: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "checkpoint attachment requires a no-replace directory rename",
    ))
}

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
        // On Windows canonicalize also supplies the extended-length drive or
        // UNC prefix. Build both paths under this same resolved parent.
        let parent = parent.canonicalize()?;
        if parent.starts_with(source.root())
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
        let name = out
            .file_name()
            .ok_or_else(|| BundleError::Invalid("expected a new output directory name".into()))?;
        let out = parent.join(name);
        self.copy_channels_from(source)?;
        let stage = private_stage(&parent)?;
        let copy = self.write(stage.path())?;
        copy.validate_payloads()?;
        publish(stage.path(), &out)?;
        // Disarm cleanup of the old name now that the directory has moved.
        let _ = stage.keep();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn stage_is_private_before_writing() {
        use std::os::unix::fs::PermissionsExt;
        let parent = tempfile::tempdir().unwrap();
        let stage = private_stage(parent.path()).unwrap();
        let permissions = stage.path().metadata().unwrap().permissions();
        assert_eq!(permissions.mode() & 0o777, 0o700);
    }

    #[test]
    fn publish_refuses_an_empty_directory_created_after_staging() {
        let parent = tempfile::tempdir().unwrap();
        let out = parent.path().join("out");
        let stage = private_stage(parent.path()).unwrap();
        std::fs::write(stage.path().join("bundle.json"), b"{}").unwrap();
        std::fs::create_dir(&out).unwrap();

        assert!(publish(stage.path(), &out).is_err());
        assert!(stage.path().join("bundle.json").exists());
        assert!(out.read_dir().unwrap().next().is_none());
    }
}
