//! Lossless, staged attachment of a checkpoint to an existing experiment.

use super::{
    payload_path, BundleBuilder, BundleError, ChannelLayout, ChannelSpec, ExperimentBundle, Payload,
};
use std::io;
use std::path::Path;

// Canonical paths can differ for a bind mount of the same directory.
#[cfg(unix)]
fn aliases_source(parent: &Path, source: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;

    let source = source.metadata()?;
    for ancestor in parent.ancestors() {
        let info = ancestor.metadata()?;
        if (info.dev(), info.ino()) == (source.dev(), source.ino()) {
            return Ok(true);
        }
    }
    Ok(false)
}

// The writer reopens paths by name. Check the canonical path from the root
// down so an untrusted user cannot replace a parent or the stage itself.
// Sticky directories protect entries owned by the caller or root.
#[cfg(unix)]
fn check_staging_parent(parent: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;

    let caller = rustix::process::geteuid().as_raw();
    let mut dir = std::path::PathBuf::new();
    for component in parent.components() {
        dir.push(component);
        let info = dir.symlink_metadata()?;
        let trusted_owner = info.uid() == caller || info.uid() == 0;
        // macOS extended grants can override POSIX modes, including on
        // children that inherit the grant. Deny entries only restrict access.
        #[cfg(target_os = "macos")]
        let trusted_owner = trusted_owner && !exacl::getfacl(&dir, None)?.iter().any(|e| e.allow);
        let shared_writes = info.mode() & 0o022 != 0;
        let sticky = info.mode() & 0o1000 != 0;
        if !info.is_dir() || !trusted_owner || (shared_writes && !sticky) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("untrusted checkpoint attachment parent: {}", dir.display()),
            ));
        }
    }
    Ok(())
}

fn private_stage(parent: &Path) -> io::Result<tempfile::TempDir> {
    if !cfg!(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "macos"
    )) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "private checkpoint staging is unavailable on this platform",
        ));
    }
    let builder = &mut tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        check_staging_parent(parent)?;
        // Set the mode at creation, before writing any experiment bytes.
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder.tempdir_in(parent)
}

// The early existence check is only a diagnostic. A destination created
// during validation must also be rejected by the rename itself.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
fn publish(stage: &Path, out: &Path) -> io::Result<()> {
    use rustix::fs::{renameat_with, RenameFlags, CWD};
    renameat_with(CWD, stage, CWD, out, RenameFlags::NOREPLACE)?;
    Ok(())
}

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows::publish;

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos"
)))]
fn publish(_stage: &Path, _out: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "checkpoint attachment requires a no-replace directory rename",
    ))
}

// Both the source and staged copy go through ExperimentBundle::open with
// the same strict reader in both builds. Use isolated raw JSON fragments
// only here: enabling raw_value or arbitrary_precision on serde_json itself
// changes how Value interprets objects with reserved-looking keys.
fn write_attachment_manifest(
    path: &Path,
    generated: &serde_json::Value,
    original: &str,
) -> Result<(), BundleError> {
    use serde_json_lenient::value::{to_raw_value, RawValue};
    type Fields = std::collections::BTreeMap<String, Box<RawValue>>;
    fn fields(text: &str) -> io::Result<Fields> {
        serde_json_lenient::from_str(text).map_err(io::Error::other)
    }

    let mut source = fields(original)?;
    let mut output = fields(&serde_json::to_string_pretty(generated).map_err(io::Error::from)?)?;
    if let Some(extensions) = source.remove("extensions") {
        output.insert("extensions".into(), extensions);
    }
    // Attachment adds a new producer without modifying any source producer.
    let mut producers = fields(output["producers"].get())?;
    producers.extend(fields(source["producers"].get())?);
    output.insert(
        "producers".into(),
        to_raw_value(&producers).map_err(io::Error::other)?,
    );
    let mut bytes = serde_json_lenient::to_vec_pretty(&output).map_err(io::Error::other)?;
    bytes.push(b'\n');
    std::fs::write(path, bytes)?;
    Ok(())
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
        let inside = parent.starts_with(source.root())
            || (existing && out.canonicalize()?.starts_with(source.root()));
        #[cfg(unix)]
        let inside = inside || aliases_source(&parent, source.root())?;
        if inside {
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
        #[cfg(windows)]
        let (_root, wrapper) = windows::create_wrapper(&parent)?;
        #[cfg(windows)]
        let stage = private_stage(wrapper.path())?;
        #[cfg(not(windows))]
        let stage = private_stage(&parent)?;
        let mut copy = self.write_with_manifest(stage.path(), |path, generated| {
            write_attachment_manifest(path, generated, &source.raw_manifest)
        })?;
        copy.validate_payloads()?;
        publish(stage.path(), &out)?;
        // The stage moved. Disarm cleanup of its old path.
        let _ = stage.keep();
        // The manifest was validated before publication. Do not report a
        // committed attachment as a failed write by reopening it afterwards.
        copy.root = out;
        Ok(copy)
    }

    /// Keep original payload bytes for checkpoint attachment. In particular,
    /// the rendering reader narrows float64 amplitudes to float32. Validate
    /// the staged copies before publishing them instead of re-encoding them.
    fn copy_channels_from(&mut self, bundle: &ExperimentBundle) -> Result<(), BundleError> {
        let root = std::sync::Arc::new(cap_std::fs::Dir::open_ambient_dir(
            bundle.root(),
            cap_std::ambient_authority(),
        )?);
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
                    let resolved = bundle.payload(id, kind)?;
                    let source = resolved.strip_prefix(bundle.root()).map_err(|_| {
                        BundleError::Invalid(format!("channel {id:?} is outside the bundle"))
                    })?;
                    let payload = Payload::Copy {
                        root: root.clone(),
                        source: source.to_owned(),
                        layout,
                    };
                    self.channels.insert(id.clone(), (spec, payload));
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
    fn source_identity_is_checked_through_aliases_and_ancestors() {
        let scratch = tempfile::tempdir().unwrap();
        let source = scratch.path().join("source");
        std::fs::create_dir_all(source.join("child")).unwrap();
        let alias = scratch.path().join("alias");
        std::os::unix::fs::symlink(&source, &alias).unwrap();
        assert!(aliases_source(&alias, &source).unwrap());
        assert!(aliases_source(&alias.join("child"), &source).unwrap());
        assert!(!aliases_source(scratch.path(), &source).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn shared_ancestors_require_sticky_protection_before_staging() {
        use std::os::unix::fs::PermissionsExt;

        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path().canonicalize().unwrap();
        let shared = root.join("shared");
        let parent = shared.join("private");
        std::fs::create_dir_all(&parent).unwrap();
        let set_mode = |dir: &Path, mode| {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        set_mode(&root, 0o700);
        set_mode(&parent, 0o700);
        set_mode(&shared, 0o770);
        for dir in [&shared, &parent] {
            let err = private_stage(dir).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        }
        assert!(parent.read_dir().unwrap().next().is_none());
        set_mode(&shared, 0o1770);
        let stage = private_stage(&parent).unwrap();
        assert!(stage.path().is_dir());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn extended_grants_are_rejected_before_staging() {
        use exacl::{AclEntry, Flag, Perm};

        let scratch = tempfile::tempdir().unwrap();
        let parent = scratch.path().canonicalize().unwrap();
        let grant = AclEntry::allow_user("root", Perm::READ, Flag::DIRECTORY_INHERIT);
        exacl::setfacl(&[&parent], &[grant], None).unwrap();
        let err = private_stage(&parent).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(parent.read_dir().unwrap().next().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn stage_is_private_before_writing() {
        use std::os::unix::fs::PermissionsExt;
        let parent = tempfile::tempdir().unwrap();
        let stage = private_stage(&parent.path().canonicalize().unwrap()).unwrap();
        let permissions = stage.path().metadata().unwrap().permissions();
        assert_eq!(permissions.mode() & 0o777, 0o700);
    }

    #[test]
    fn publish_refuses_an_empty_directory_created_after_staging() {
        let parent = tempfile::tempdir().unwrap();
        let out = parent.path().join("out");
        let stage = private_stage(&parent.path().canonicalize().unwrap()).unwrap();
        std::fs::write(stage.path().join("bundle.json"), b"{}").unwrap();
        std::fs::create_dir(&out).unwrap();

        assert!(publish(stage.path(), &out).is_err());
        assert!(stage.path().join("bundle.json").exists());
        assert!(out.read_dir().unwrap().next().is_none());
    }
}
