//! Windows staging and no-replace publication for checkpoint attachments.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;

use windows_sys::Win32::Security::Authorization::{SetSecurityInfo, SE_FILE_OBJECT};
use windows_sys::Win32::Security::{
    AddAccessAllowedAceEx, GetTokenInformation, InitializeAcl, TokenUser, ACL_REVISION,
    CONTAINER_INHERIT_ACE, DACL_SECURITY_INFORMATION, OBJECT_INHERIT_ACE,
    OWNER_SECURITY_INFORMATION, PROTECTED_DACL_SECURITY_INFORMATION, SECURITY_MAX_SID_SIZE,
    TOKEN_QUERY, TOKEN_USER,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_ALL_ACCESS, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_LIST_DIRECTORY, FILE_SHARE_READ, FILE_SHARE_WRITE,
    READ_CONTROL, WRITE_DAC, WRITE_OWNER,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

/// Keep the empty wrapper open without delete sharing through publication.
/// The bundle directory is created only after the wrapper is private.
pub(super) fn prepare(wrapper: &Path) -> io::Result<(File, PathBuf)> {
    let guard = OpenOptions::new()
        .access_mode(FILE_LIST_DIRECTORY | READ_CONTROL | WRITE_DAC | WRITE_OWNER)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(wrapper)?;
    let info = guard.metadata()?;
    if !info.is_dir() || info.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::Error::other("expected a staging directory"));
    }
    require_persistent_acls(&guard)?;
    restrict_to_caller(&guard)?;
    let bundle = wrapper.join("bundle");
    std::fs::create_dir(&bundle)?;
    Ok((guard, bundle))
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

fn restrict_to_caller(dir: &File) -> io::Result<()> {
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
    // user, which stays live and unmoved through SetSecurityInfo.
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
    let result = unsafe {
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
        SetSecurityInfo(
            dir.as_raw_handle(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION
                | DACL_SECURITY_INFORMATION
                | PROTECTED_DACL_SECURITY_INFORMATION,
            sid,
            null_mut(),
            acl,
            null_mut(),
        )
    };
    if result != 0 {
        return Err(io::Error::from_raw_os_error(result as i32));
    }
    Ok(())
}

pub(super) fn publish(stage: &Path, out: &Path) -> io::Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::GetSecurityInfo;
    use windows_sys::Win32::Security::{GetSecurityDescriptorControl, SE_DACL_PROTECTED};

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
    fn wrapper_is_locked_and_only_its_private_access_rule_is_inherited() {
        let scratch = tempfile::tempdir().unwrap();
        let wrapper = scratch.path().join("stage");
        std::fs::create_dir(&wrapper).unwrap();
        let (guard, bundle) = prepare(&wrapper).unwrap();
        check_acl(&guard, true);
        let payload = bundle.join("sample");
        std::fs::write(&payload, b"").unwrap();
        check_acl(&File::open(payload).unwrap(), false);
        let renamed = scratch.path().join("renamed");
        assert!(std::fs::rename(&wrapper, &renamed).is_err());
        drop(guard);
        std::fs::rename(wrapper, renamed).unwrap();
    }
}
