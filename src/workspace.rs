use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
};

use serde::Serialize;

use crate::error::{Error, Result};

const WALK_DEPTH_MAX: usize = 64;
const WALK_ENTRIES_MAX: usize = 200_000;
const ALWAYS_EXCLUDED: [&str; 11] = [
    ".git",
    ".nanoclimb",
    ".nanoclimb_drain",
    ".nc-climb",
    ".nc-research",
    ".nc_drain",
    ".claude",
    ".nanocode",
    ".agents",
    "nohup.out",
    "runner.exit",
];
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[derive(Clone, Debug)]
pub struct IsolatedAgentHome {
    pub nanocode_home: PathBuf,
    pub claude_config_dir: PathBuf,
    pub tmp_dir: PathBuf,
}

#[derive(Clone, Debug)]
enum EntryKind {
    Directory(fs::Permissions),
    File(fs::Permissions),
    Symlink(PathBuf),
}

/// Validates that `raw` is a clean relative submission file path outside excluded metadata dirs.
///
/// # Errors
///
/// Returns [`Error::PlanInvalid`] if `raw` is empty, absolute, traverses `..`, or enters an
/// excluded metadata directory.
pub fn validate_keep_path(raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::PlanInvalid(
            "keep file path must not be empty".to_owned(),
        ));
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return Err(Error::PlanInvalid(format!(
            "keep file path must be relative: {trimmed}"
        )));
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => {
                let text = part.to_string_lossy();
                if normalized.as_os_str().is_empty() && ALWAYS_EXCLUDED.contains(&text.as_ref()) {
                    return Err(Error::PlanInvalid(format!(
                        "keep file path cannot live under {text}: {trimmed}"
                    )));
                }
                normalized.push(part);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::PlanInvalid(format!(
                    "keep file path must not traverse upward: {trimmed}"
                )));
            }
        }
    }
    if normalized.as_os_str().is_empty() {
        return Err(Error::PlanInvalid(format!(
            "keep file path resolves to root: {trimmed}"
        )));
    }
    Ok(normalized)
}

/// Creates a per-leg isolated `NANOCODE_HOME`, `CLAUDE_CONFIG_DIR`, and `TMPDIR` containing ONLY
/// read-only access-token credential copies (with single-use `refreshToken` stripped so parallel
/// workers can never trigger OAuth refresh-token rotation races)—stripping all `gates.sqlite`
/// sessions, `AGENTS.md`, `CLAUDE.md`, and `.claude/projects/*/memory/*.md` notes so zero hidden
/// memory survives a reset.
///
/// # Errors
///
/// Returns [`Error::Io`] if directory creation or credential copying fails.
pub fn stage_isolated_agent_home(home_root: &Path) -> Result<IsolatedAgentHome> {
    remove_tree_force(home_root)?;
    let nanocode_home = home_root.join("nanocode_home");
    let claude_config_dir = home_root.join("claude_config");
    let tmp_dir = home_root.join("tmp");
    fs::create_dir_all(&nanocode_home)
        .map_err(|err| Error::io("create isolated nanocode_home", &nanocode_home, err))?;
    fs::create_dir_all(&claude_config_dir)
        .map_err(|err| Error::io("create isolated claude_config", &claude_config_dir, err))?;
    fs::create_dir_all(&tmp_dir)
        .map_err(|err| Error::io("create isolated tmp_dir", &tmp_dir, err))?;

    let real_user_home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|val| !val.is_empty())
        .map(PathBuf::from);

    let host_claude_dir = std::env::var_os("CLAUDE_CONFIG_DIR")
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
        .or_else(|| real_user_home.as_ref().map(|h| h.join(".claude")));
    if let Some(src_claude) = host_claude_dir {
        let creds = src_claude.join(".credentials.json");
        if creds.is_file() {
            stage_sanitized_credentials_copy(&creds, &claude_config_dir.join(".credentials.json"))?;
        }
    }

    let host_nc_dir = std::env::var_os("NANOCODE_HOME")
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
        .or_else(|| real_user_home.as_ref().map(|h| h.join(".nanocode")));
    if let Some(src_nc) = host_nc_dir
        && let Ok(entries) = fs::read_dir(&src_nc)
    {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let lower = name.to_string_lossy().to_ascii_lowercase();
            if is_safe_credential_entry(&lower) {
                let src_path = entry.path();
                if src_path.is_file() {
                    drop(stage_sanitized_credentials_copy(
                        &src_path,
                        &nanocode_home.join(&name),
                    ));
                }
            }
        }
    }

    Ok(IsolatedAgentHome {
        nanocode_home,
        claude_config_dir,
        tmp_dir,
    })
}

fn is_safe_credential_entry(lower_name: &str) -> bool {
    if lower_name.contains("gates.sqlite")
        || lower_name.contains("memory")
        || lower_name.contains("agents")
        || lower_name.contains("claude.md")
        || lower_name.contains("history")
        || lower_name.contains("session")
        || lower_name.contains("default")
    {
        return false;
    }
    lower_name.contains("cred")
        || lower_name.contains("auth")
        || lower_name.contains("token")
        || lower_name.contains("account")
        || lower_name.contains("login")
}

/// Copies a credential file as an independent read-only (`0444`) regular file—never a symlink to
/// the host's live mutable file—and strips single-use OAuth `refreshToken` fields when a non-empty
/// `accessToken` is present so concurrent worker processes cannot trigger OAuth rotation races.
fn stage_sanitized_credentials_copy(src: &Path, dst: &Path) -> Result<()> {
    let raw = fs::read(src).map_err(|err| Error::io("read credential file", src, err))?;
    let out_bytes = sanitize_oauth_refresh_token(&raw).unwrap_or(raw);
    fs::write(dst, out_bytes)
        .map_err(|err| Error::io("write isolated credential file", dst, err))?;
    set_readonly_file(dst);
    Ok(())
}

fn sanitize_oauth_refresh_token(raw: &[u8]) -> Option<Vec<u8>> {
    let mut parsed: serde_json::Value = serde_json::from_slice(raw).ok()?;
    let obj = parsed.as_object_mut()?;
    let mut changed = false;
    if let Some(oauth) = obj
        .get_mut("claudeAiOauth")
        .and_then(serde_json::Value::as_object_mut)
    {
        let has_access = oauth
            .get("accessToken")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|tok| !tok.trim().is_empty());
        if has_access && oauth.remove("refreshToken").is_some() {
            changed = true;
        }
    }
    let has_top_access = obj
        .get("accessToken")
        .or_else(|| obj.get("access_token"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|tok| !tok.trim().is_empty());
    if has_top_access {
        if obj.remove("refreshToken").is_some() {
            changed = true;
        }
        if obj.remove("refresh_token").is_some() {
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    serde_json::to_vec_pretty(&parsed).ok()
}

pub(crate) fn set_readonly_file(path: &Path) {
    set_readonly_file_impl(path);
}

#[cfg(not(unix))]
pub(crate) fn make_tree_readonly(root: &Path) {
    let mut dirs = Vec::new();
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    while let Some((current, depth)) = pending.pop() {
        if depth > WALK_DEPTH_MAX {
            continue;
        }
        dirs.push(current.clone());
        let Ok(entries) = fs::read_dir(&current) else {
            continue;
        };
        for item in entries.flatten() {
            let path = item.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_dir() {
                pending.push((path, depth + 1));
            } else if meta.file_type().is_file() {
                set_readonly_file_impl(&path);
            }
        }
    }
    for dir in dirs.into_iter().rev() {
        set_readonly_dir_impl(&dir);
    }
}

pub(crate) fn make_tree_owner_writable(root: &Path) {
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    while let Some((current, depth)) = pending.pop() {
        if depth > WALK_DEPTH_MAX {
            continue;
        }
        set_owner_writable_dir_impl(&current);
        let Ok(entries) = fs::read_dir(&current) else {
            continue;
        };
        for item in entries.flatten() {
            let path = item.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_dir() {
                pending.push((path, depth + 1));
            } else if meta.file_type().is_file() {
                set_owner_writable_file_impl(&path);
            }
        }
    }
}

#[cfg(unix)]
fn set_readonly_file_impl(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    let mode = fs::symlink_metadata(path).map_or(0o444, |meta| {
        if (meta.permissions().mode() & 0o111) != 0 {
            0o555
        } else {
            0o444
        }
    });
    drop(fs::set_permissions(path, fs::Permissions::from_mode(mode)));
}

#[cfg(all(unix, not(unix)))]
fn set_readonly_dir_impl(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    drop(fs::set_permissions(path, fs::Permissions::from_mode(0o555)));
}

#[cfg(unix)]
fn set_owner_writable_file_impl(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    if let Ok(meta) = fs::symlink_metadata(path)
        && !meta.file_type().is_symlink()
    {
        let mode = (meta.permissions().mode() & 0o777) | 0o600;
        drop(fs::set_permissions(path, fs::Permissions::from_mode(mode)));
    }
}

#[cfg(unix)]
fn set_owner_writable_dir_impl(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    if let Ok(meta) = fs::symlink_metadata(path)
        && !meta.file_type().is_symlink()
    {
        let mode = (meta.permissions().mode() & 0o777) | 0o700;
        drop(fs::set_permissions(path, fs::Permissions::from_mode(mode)));
    }
}

#[cfg(not(unix))]
fn set_readonly_file_impl(path: &Path) {
    if let Ok(meta) = fs::metadata(path) {
        let mut perms = meta.permissions();
        perms.set_readonly(true);
        drop(fs::set_permissions(path, perms));
    }
}

#[cfg(not(unix))]
fn set_readonly_dir_impl(_path: &Path) {}

#[cfg(not(unix))]
fn set_owner_writable_file_impl(path: &Path) {
    make_writable_if_exists(path);
}

#[cfg(not(unix))]
fn set_owner_writable_dir_impl(path: &Path) {
    make_writable_if_exists(path);
}

pub(crate) fn copy_clean_tree(from: &Path, to: &Path, state_dir: Option<&Path>) -> Result<()> {
    assert_ne!(from.as_os_str(), "");
    assert_ne!(to.as_os_str(), "");
    fs::create_dir_all(to).map_err(|err| Error::io("create target directory", to, err))?;
    let excluded_abs = state_dir.and_then(|dir| fs::canonicalize(dir).ok());
    let entries = scan_clean_entries(from, excluded_abs.as_deref())?;
    for (rel, kind) in &entries {
        write_entry(&from.join(rel), &to.join(rel), kind)?;
    }
    for (rel, kind) in entries.iter().rev() {
        if let EntryKind::Directory(permissions) = kind {
            fs::set_permissions(to.join(rel), permissions.clone())
                .map_err(|err| Error::io("restore directory permissions", to.join(rel), err))?;
        }
    }
    Ok(())
}

fn scan_clean_entries(
    root: &Path,
    excluded_abs: Option<&Path>,
) -> Result<BTreeMap<PathBuf, EntryKind>> {
    let mut found = BTreeMap::new();
    let mut pending = vec![(PathBuf::new(), 0_usize)];
    while let Some((relative, depth)) = pending.pop() {
        if depth > WALK_DEPTH_MAX {
            return Err(Error::PlanInvalid(format!(
                "workspace exceeds max directory depth {WALK_DEPTH_MAX}"
            )));
        }
        let dir_path = root.join(&relative);
        let read_dir =
            fs::read_dir(&dir_path).map_err(|err| Error::io("read directory", &dir_path, err))?;
        for item in read_dir {
            let entry = item.map_err(|err| Error::io("read directory entry", &dir_path, err))?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if ALWAYS_EXCLUDED.contains(&name_str.as_ref()) {
                continue;
            }
            let full = entry.path();
            if is_excluded_path(&full, excluded_abs) {
                continue;
            }
            let child_rel = relative.join(&name);
            let kind = classify_entry(&full)?;
            if matches!(kind, EntryKind::Directory(_)) {
                pending.push((child_rel.clone(), depth + 1));
            }
            found.insert(child_rel, kind);
            if found.len() > WALK_ENTRIES_MAX {
                return Err(Error::PlanInvalid(format!(
                    "workspace exceeds max file count {WALK_ENTRIES_MAX}"
                )));
            }
        }
    }
    Ok(found)
}

fn is_excluded_path(candidate: &Path, excluded_abs: Option<&Path>) -> bool {
    let Some(excluded) = excluded_abs else {
        return false;
    };
    fs::canonicalize(candidate).is_ok_and(|canon| canon == excluded || canon.starts_with(excluded))
}

fn classify_entry(full: &Path) -> Result<EntryKind> {
    let metadata =
        fs::symlink_metadata(full).map_err(|err| Error::io("stat workspace entry", full, err))?;
    let file_type = metadata.file_type();
    if file_type.is_dir() {
        Ok(EntryKind::Directory(metadata.permissions()))
    } else if file_type.is_file() {
        Ok(EntryKind::File(metadata.permissions()))
    } else if file_type.is_symlink() {
        let target = fs::read_link(full).map_err(|err| Error::io("read symlink", full, err))?;
        Ok(EntryKind::Symlink(target))
    } else {
        Err(Error::PlanInvalid(format!(
            "unsupported special file in workspace: {}",
            full.display()
        )))
    }
}

fn write_entry(from: &Path, to: &Path, kind: &EntryKind) -> Result<()> {
    match kind {
        EntryKind::Directory(_) => {
            fs::create_dir_all(to).map_err(|err| Error::io("create directory", to, err))
        }
        EntryKind::File(permissions) => {
            if let Some(parent) = to.parent() {
                fs::create_dir_all(parent)
                    .map_err(|err| Error::io("create parent directory", parent, err))?;
            }
            fs::copy(from, to).map_err(|err| Error::io("copy file", to, err))?;
            fs::set_permissions(to, permissions.clone())
                .map_err(|err| Error::io("set file permissions", to, err))
        }
        EntryKind::Symlink(target) => create_symlink(target, to),
    }
}

#[cfg(unix)]
fn create_symlink(target: &Path, to: &Path) -> Result<()> {
    std::os::unix::fs::symlink(target, to).map_err(|err| Error::io("create symlink", to, err))
}

#[cfg(not(unix))]
fn create_symlink(_target: &Path, to: &Path) -> Result<()> {
    Err(Error::Io {
        context: "symlinks require unix",
        path: to.to_path_buf(),
        source: std::io::Error::new(std::io::ErrorKind::Unsupported, "symlink unsupported"),
    })
}

pub(crate) fn overlay_keep_files(
    source_root: &Path,
    dest_root: &Path,
    keep: &[String],
) -> Result<()> {
    assert_ne!(keep.len(), 0);
    for raw in keep {
        let rel = validate_keep_path(raw)?;
        let src = source_root.join(&rel);
        let meta =
            fs::metadata(&src).map_err(|err| Error::io("missing submission file", &src, err))?;
        if !meta.is_file() {
            return Err(Error::PlanInvalid(format!(
                "submission path must be a regular file: {}",
                rel.display()
            )));
        }
        let dst = dest_root.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| Error::io("create submission parent dir", parent, err))?;
        }
        if fs::symlink_metadata(&dst).is_ok_and(|m| m.file_type().is_symlink()) {
            fs::remove_file(&dst)
                .map_err(|err| Error::io("remove destination symlink", &dst, err))?;
        }
        make_writable_if_exists(&dst);
        fs::copy(&src, &dst).map_err(|err| Error::io("copy submission file", &dst, err))?;
    }
    Ok(())
}

/// Computes a structural FNV-1a fingerprint of `keep` files after collapsing whitespace so
/// trivial formatting edits do not masquerade as distinct architectural lineages.
pub(crate) fn hash_keep_files(root: &Path, keep: &[String]) -> Result<u64> {
    let mut hash = FNV_OFFSET_BASIS;
    for raw in keep {
        let rel = validate_keep_path(raw)?;
        for &byte in rel.to_string_lossy().as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        let bytes =
            fs::read(root.join(&rel)).map_err(|err| Error::io("hash keep file", &rel, err))?;
        let mut prev_ws = false;
        for byte in bytes {
            if byte.is_ascii_whitespace() {
                if !prev_ws {
                    hash ^= u64::from(b' ');
                    hash = hash.wrapping_mul(FNV_PRIME);
                    prev_ws = true;
                }
            } else {
                prev_ws = false;
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(FNV_PRIME);
            }
        }
    }
    Ok(hash)
}

/// Removes `root` and all descendants, making read-only entries writable first.
///
/// # Errors
///
/// Returns [`Error::Io`] if `root` exists and directory removal fails.
pub fn remove_tree_force(root: &Path) -> Result<()> {
    let Ok(meta) = fs::symlink_metadata(root) else {
        return Ok(());
    };
    if !meta.file_type().is_dir() {
        make_writable_if_exists(root);
        return fs::remove_file(root).map_err(|err| Error::io("remove file", root, err));
    }
    make_tree_writable(root);
    fs::remove_dir_all(root).map_err(|err| Error::io("remove directory tree", root, err))
}

fn make_tree_writable(root: &Path) {
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    while let Some((current, depth)) = pending.pop() {
        if depth > WALK_DEPTH_MAX {
            continue;
        }
        make_writable_if_exists(&current);
        let Ok(entries) = fs::read_dir(&current) else {
            continue;
        };
        for item in entries.flatten() {
            let path = item.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_dir() {
                pending.push((path, depth + 1));
            } else if meta.file_type().is_file() {
                make_writable_if_exists(&path);
            }
        }
    }
}

#[cfg(unix)]
fn make_writable_if_exists(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    if let Ok(meta) = fs::symlink_metadata(path) {
        let mode = if meta.is_dir() { 0o700 } else { 0o600 };
        if !meta.file_type().is_symlink() {
            drop(fs::set_permissions(path, fs::Permissions::from_mode(mode)));
        }
    }
}

#[cfg(not(unix))]
fn make_writable_if_exists(path: &Path) {
    if let Ok(meta) = fs::metadata(path) {
        let mut perms = meta.permissions();
        #[expect(clippy::permissions_set_readonly_false, reason = "non-unix cleanup")]
        perms.set_readonly(false);
        drop(fs::set_permissions(path, perms));
    }
}

pub(crate) fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| Error::io("create state parent directory", parent, err))?;
    }
    let tid = format!("{:?}", std::thread::current().id());
    let clean_tid: String = tid.chars().filter(char::is_ascii_alphanumeric).collect();
    let tmp = path.with_extension(format!("tmp.{}.{clean_tid}", std::process::id()));
    let mut bytes =
        serde_json::to_vec_pretty(value).map_err(|err| Error::json("serialize state json", err))?;
    bytes.push(b'\n');
    fs::write(&tmp, bytes).map_err(|err| Error::io("write temporary json", &tmp, err))?;
    fs::rename(&tmp, path).map_err(|err| Error::io("rename json atomically", path, err))
}
