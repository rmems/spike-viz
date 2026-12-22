//! Windows staging and no-replace publication for checkpoint attachments.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr::{null, null_mut};

use windows_sys::Wdk::Foundation::OBJECT_ATTRIBUTES;
use windows_sys::Wdk::Storage::FileSystem::{
    NtCreateFile, FILE_CREATE, FILE_DELETE_ON_CLOSE, FILE_DIRECTORY_FILE,
    FILE_SYNCHRONOUS_IO_NONALERT,
};
use windows_sys::Win32::Foundation::{RtlNtStatusToDosError, OBJ_CASE_INSENSITIVE, UNICODE_STRING};
use windows_sys::Win32::Security::{
    AddAccessAllowedAceEx, GetTokenInformation, InitializeAcl, TokenUser, ACL_REVISION,
    CONTAINER_INHERIT_ACE, OBJECT_INHERIT_ACE, SECURITY_DESCRIPTOR, SECURITY_MAX_SID_SIZE,
    SE_DACL_PRESENT, SE_DACL_PROTECTED, TOKEN_QUERY, TOKEN_USER,
};
use windows_sys::Win32::Storage::FileSystem::{
    DELETE, FILE_ALL_ACCESS, FILE_FLAG_BACKUP_SEMANTICS, FILE_LIST_DIRECTORY, FILE_SHARE_READ,
    FILE_SHARE_WRITE, READ_CONTROL, SYNCHRONIZE,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
use windows_sys::Win32::System::IO::IO_STATUS_BLOCK;

/// Create and lock the wrapper in one operation. Only the kernel cleans it
/// up on close, after the inner stage has moved or been removed.
pub(super) fn create_wrapper(parent: &Path) -> io::Result<(File, tempfile::NamedTempFile<File>)> {
    let root = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .open(parent)?;
    // The caller already checked the canonical parent for containment.
    // Pin that exact path before creating or publishing anything below it.
    verify_parent(&root, parent)?;
    require_persistent_acls(&root)?;
    let wrapper = tempfile::Builder::new()
        .disable_cleanup(true)
        .make_in(parent, |path| {
            create_private_dir(&root, path.file_name().expect("generated temporary name"))
        })?;
    // Keep the parent pinned while the writer uses the wrapper path.
    Ok((root, wrapper))
}

fn verify_parent(root: &File, expected: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Storage::FileSystem::GetFinalPathNameByHandleW;

    let mut buffer = vec![0u16; 512];
    loop {
        // SAFETY: the handle is live and the size is in UTF-16 units.
        let n = unsafe {
            GetFinalPathNameByHandleW(
                root.as_raw_handle(),
                buffer.as_mut_ptr(),
                buffer.len() as u32,
                0,
            )
        } as usize;
        if n == 0 {
            return Err(io::Error::last_os_error());
        }
        if n >= buffer.len() {
            buffer.resize(n + 1, 0);
            continue;
        }
        let actual = std::ffi::OsString::from_wide(&buffer[..n]);
        if Path::new(&actual) != expected {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "attachment parent changed after the source containment check",
            ));
        }
        return Ok(());
    }
}

fn require_persistent_acls(dir: &File) -> io::Result<()> {
    use windows_sys::Win32::Storage::FileSystem::GetVolumeInformationByHandleW;
    use windows_sys::Win32::System::SystemServices::FILE_PERSISTENT_ACLS;

    let mut flags = 0;
    // SAFETY: only request the flags through a live output pointer.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            dir.as_raw_handle(),
            null_mut(),
            0,
            null_mut(),
            null_mut(),
            &mut flags,
            null_mut(),
            0,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    if flags & FILE_PERSISTENT_ACLS == 0 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "checkpoint staging requires persistent Windows ACLs",
        ));
    }
    Ok(())
}

fn create_private_dir(root: &File, name: &std::ffi::OsStr) -> io::Result<File> {
    let mut token = null_mut();
    // SAFETY: OpenProcessToken returns a new handle on success. OwnedHandle
    // takes sole responsibility for closing it.
    let token = unsafe {
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return Err(io::Error::last_os_error());
        }
        OwnedHandle::from_raw_handle(token)
    };

    // Pointer-aligned storage for TOKEN_USER followed by its variable-size SID.
    let mut user = [0usize; 32];
    let mut length = 0;
    // SAFETY: the buffer and byte count match. The returned SID points into
    // user, which stays live and unmoved through directory creation.
    let sid = unsafe {
        if GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            user.as_mut_ptr().cast(),
            std::mem::size_of_val(&user) as u32,
            &mut length,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        (*user.as_ptr().cast::<TOKEN_USER>()).User.Sid
    };

    // DWORD-aligned storage for the ACL header, one allowed ACE and its SID.
    let mut storage = [0u32; 8 + SECURITY_MAX_SID_SIZE as usize / 4];
    let acl = storage.as_mut_ptr().cast();
    // SAFETY: the ACL APIs check the supplied capacity. The handle, SID and
    // ACL remain valid for the duration of the synchronous calls.
    unsafe {
        if InitializeAcl(acl, std::mem::size_of_val(&storage) as u32, ACL_REVISION) == 0
            || AddAccessAllowedAceEx(
                acl,
                ACL_REVISION,
                CONTAINER_INHERIT_ACE | OBJECT_INHERIT_ACE,
                FILE_ALL_ACCESS,
                sid,
            ) == 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    let descriptor = SECURITY_DESCRIPTOR {
        Revision: windows_sys::Win32::System::SystemServices::SECURITY_DESCRIPTOR_REVISION as u8,
        Control: SE_DACL_PRESENT | SE_DACL_PROTECTED,
        Owner: sid,
        Dacl: acl,
        ..Default::default()
    };
    // SAFETY: the absolute descriptor borrows the token and ACL buffers
    // above, both live through the synchronous creation call.
    unsafe { create_locked(root, name, &descriptor) }
}

unsafe fn create_locked(
    root: &File,
    name: &std::ffi::OsStr,
    descriptor: &SECURITY_DESCRIPTOR,
) -> io::Result<File> {
    let mut units: Vec<_> = name.encode_wide().collect();
    let size = u16::try_from(std::mem::size_of_val(units.as_slice()))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "temporary name too long"))?;
    let name = UNICODE_STRING {
        Length: size,
        MaximumLength: size,
        Buffer: units.as_mut_ptr(),
    };
    let attrs = OBJECT_ATTRIBUTES {
        Length: std::mem::size_of::<OBJECT_ATTRIBUTES>() as u32,
        Attributes: OBJ_CASE_INSENSITIVE,
        RootDirectory: root.as_raw_handle(),
        ObjectName: &name,
        SecurityDescriptor: descriptor,
        ..Default::default()
    };
    let mut handle = null_mut();
    let mut status = IO_STATUS_BLOCK::default();
    // SAFETY: all input structures and buffers remain live until return.
    // FILE_CREATE never opens an existing entry. No delete sharing is granted.
    let result = unsafe {
        NtCreateFile(
            &mut handle,
            FILE_LIST_DIRECTORY | READ_CONTROL | DELETE | SYNCHRONIZE,
            &attrs,
            &mut status,
            null(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            FILE_CREATE,
            FILE_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT | FILE_DELETE_ON_CLOSE,
            null(),
            0,
        )
    };
    if result < 0 {
        // SAFETY: converts a status value without dereferencing any pointers.
        return Err(io::Error::from_raw_os_error(
            unsafe { RtlNtStatusToDosError(result) } as i32,
        ));
    }
    // SAFETY: success transferred a newly created directory handle to us.
    Ok(unsafe { File::from_raw_handle(handle) })
}

pub(super) fn publish(stage: &Path, out: &Path) -> io::Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
    use windows_sys::Win32::Security::{GetSecurityDescriptorControl, DACL_SECURITY_INFORMATION};

    fn check_acl(file: &File, protected: bool) {
        let mut descriptor = null_mut();
        let mut acl = null_mut();
        let mut control = 0;
        let mut revision = 0;
        // SAFETY: GetSecurityInfo supplies the ACL inside its allocated
        // descriptor. Read the fields before freeing it with LocalFree.
        unsafe {
            assert_eq!(
                GetSecurityInfo(
                    file.as_raw_handle(),
                    SE_FILE_OBJECT,
                    DACL_SECURITY_INFORMATION,
                    null_mut(),
                    null_mut(),
                    &mut acl,
                    null_mut(),
                    &mut descriptor,
                ),
                0
            );
            assert!(!acl.is_null());
            assert_eq!((*acl).AceCount, 1);
            assert_ne!(
                GetSecurityDescriptorControl(descriptor, &mut control, &mut revision),
                0
            );
            LocalFree(descriptor);
        }
        assert_eq!(control & SE_DACL_PROTECTED != 0, protected);
    }

    #[test]
    fn parent_verification_requires_the_checked_directory() {
        let scratch = tempfile::tempdir().unwrap();
        let parent = scratch.path().canonicalize().unwrap();
        let other = parent.join("other");
        std::fs::create_dir(&other).unwrap();
        let (root, _guard) = create_wrapper(&parent).unwrap();
        let err = verify_parent(&root, &other).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn staging_parent_handle_keeps_its_ancestor_in_place() {
        let scratch = tempfile::tempdir().unwrap();
        let ancestor = scratch.path().join("ancestor");
        let parent = ancestor.join("parent");
        std::fs::create_dir_all(&parent).unwrap();
        let (root, guard) = create_wrapper(&parent.canonicalize().unwrap()).unwrap();
        let renamed = scratch.path().join("renamed");
        assert!(std::fs::rename(&ancestor, &renamed).is_err());
        drop(guard);
        drop(root);
        std::fs::rename(ancestor, renamed).unwrap();
    }

    #[test]
    fn wrapper_is_locked_and_only_its_private_access_rule_is_inherited() {
        let scratch = tempfile::tempdir().unwrap();
        let (_root, guard) = create_wrapper(&scratch.path().canonicalize().unwrap()).unwrap();
        let wrapper = guard.path().to_owned();
        check_acl(guard.as_file(), true);
        let bundle = tempfile::tempdir_in(&wrapper).unwrap();
        let payload = bundle.path().join("sample");
        std::fs::write(&payload, b"").unwrap();
        check_acl(&File::open(payload).unwrap(), false);
        assert!(std::fs::rename(&wrapper, scratch.path().join("renamed")).is_err());
        drop(bundle);
        drop(guard);
        assert!(!wrapper.exists());
    }
}
