use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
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

/// Checks whether host Claude OAuth credentials (`.credentials.json`) are expired or expiring
/// soon before staging isolated worker homes (which strip `refreshToken` so workers cannot refresh
/// mid-leg). Skipped automatically when `ANTHROPIC_API_KEY` is set or when `model` explicitly
/// targets a non-Claude provider.
///
/// # Errors
///
/// Returns [`Error::Auth`] if an applicable `claudeAiOauth.expiresAt` timestamp is already expired.
pub(crate) fn check_claude_oauth_preflight(
    model: Option<&str>,
    leg_timeout_secs: u64,
) -> Result<Option<String>> {
    if !is_claude_oauth_applicable(model) {
        return Ok(None);
    }
    if std::env::var_os("ANTHROPIC_API_KEY").is_some_and(|val| !val.is_empty()) {
        return Ok(None);
    }
    let real_user_home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|val| !val.is_empty())
        .map(PathBuf::from);
    let Some(host_claude_dir) = std::env::var_os("CLAUDE_CONFIG_DIR")
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
        .or_else(|| real_user_home.map(|h| h.join(".claude")))
    else {
        return Ok(None);
    };
    let creds_path = host_claude_dir.join(".credentials.json");
    let Ok(raw) = fs::read(&creds_path) else {
        return Ok(None);
    };
    let Some(expires_secs) = parse_claude_oauth_expires_secs(&raw) else {
        return Ok(None);
    };
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |dur| dur.as_secs());
    if expires_secs <= now_secs {
        return Err(Error::Auth(format!(
            "Claude OAuth access token in {} has expired; refresh credentials before running nanoclimb",
            creds_path.display()
        )));
    }
    let remaining_secs = expires_secs.saturating_sub(now_secs);
    let warn_window_secs = leg_timeout_secs.clamp(60, 3_600);
    if remaining_secs < warn_window_secs {
        let mins = remaining_secs / 60;
        return Ok(Some(format!(
            "Claude OAuth access token in {} expires in ~{mins}m (worker homes strip refreshToken and cannot auto-refresh mid-leg); consider refreshing before long runs",
            creds_path.display()
        )));
    }
    Ok(None)
}

fn is_claude_oauth_applicable(model: Option<&str>) -> bool {
    let Some(name) = model.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let lower = name.to_ascii_lowercase();
    lower.contains("claude")
        || lower.contains("anthropic")
        || lower.contains("opus")
        || lower.contains("sonnet")
        || lower.contains("haiku")
        || lower.contains("fable")
}

fn parse_claude_oauth_expires_secs(raw: &[u8]) -> Option<u64> {
    let parsed: serde_json::Value = serde_json::from_slice(raw).ok()?;
    let oauth = parsed.get("claudeAiOauth")?.as_object()?;
    let has_access = oauth
        .get("accessToken")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|tok| !tok.trim().is_empty());
    if !has_access {
        return None;
    }
    let raw_val = oauth.get("expiresAt")?;
    let ts = if let Some(u) = raw_val.as_u64() {
        u
    } else if let Some(i) = raw_val.as_i64() {
        u64::try_from(i).ok()?
    } else {
        let f = raw_val.as_f64()?;
        if !f.is_finite() || f < 0.0 {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "checked finite non-negative unix timestamp"
        )]
        {
            f as u64
        }
    };
    if ts >= 100_000_000_000 {
        Some(ts / 1_000)
    } else {
        Some(ts)
    }
}

/// Copies a credential file as an independent owner-read-only (`0400`) regular file—never a symlink
/// to the host's live mutable file—and strips single-use OAuth `refreshToken` fields when a
/// non-empty `accessToken` is present so concurrent worker processes cannot trigger OAuth rotation
/// races.
fn stage_sanitized_credentials_copy(src: &Path, dst: &Path) -> Result<()> {
    let raw = fs::read(src).map_err(|err| Error::io("read credential file", src, err))?;
    let out_bytes = sanitize_oauth_refresh_token(&raw).unwrap_or(raw);
    fs::write(dst, out_bytes)
        .map_err(|err| Error::io("write isolated credential file", dst, err))?;
    set_owner_readonly_file(dst);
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

fn set_owner_readonly_file(path: &Path) {
    set_owner_readonly_file_impl(path);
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

#[cfg(unix)]
fn set_owner_readonly_file_impl(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    drop(fs::set_permissions(path, fs::Permissions::from_mode(0o400)));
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
fn set_owner_readonly_file_impl(path: &Path) {
    set_readonly_file_impl(path);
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
    copy_clean_tree_with_excludes(from, to, state_dir, &[], false)
}

pub(crate) fn copy_clean_tree_with_excludes(
    from: &Path,
    to: &Path,
    state_dir: Option<&Path>,
    extra_excludes: &[String],
    respect_gitignore: bool,
) -> Result<()> {
    assert_ne!(from.as_os_str(), "");
    assert_ne!(to.as_os_str(), "");
    fs::create_dir_all(to).map_err(|err| Error::io("create target directory", to, err))?;
    let excluded_abs = state_dir.and_then(|dir| fs::canonicalize(dir).ok());
    let gitignored = if respect_gitignore {
        collect_gitignored_paths(from)
    } else {
        BTreeSet::new()
    };
    let entries = scan_clean_entries(from, excluded_abs.as_deref(), extra_excludes, &gitignored)?;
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

fn collect_gitignored_paths(root: &Path) -> BTreeSet<PathBuf> {
    if !root.join(".git").exists() {
        return BTreeSet::new();
    }
    let Ok(output) = Command::new("git")
        .arg("-C")
        .arg(root)
        .args([
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--directory",
            "-z",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return BTreeSet::new();
    };
    if !output.status.success() {
        return BTreeSet::new();
    }
    let mut ignored = BTreeSet::new();
    for raw in output.stdout.split(|&byte| byte == 0) {
        if raw.is_empty() {
            continue;
        }
        let text = String::from_utf8_lossy(raw);
        let trimmed = text.trim_end_matches('/');
        if !trimmed.is_empty() {
            ignored.insert(PathBuf::from(trimmed));
        }
    }
    ignored
}

fn matches_extra_exclude(rel: &Path, name: &str, patterns: &[String]) -> bool {
    let rel_str = rel.to_string_lossy();
    let rel_norm = rel_str.replace('\\', "/");
    for raw in patterns {
        let pat = raw.trim().trim_start_matches("./").trim_end_matches('/');
        if pat.is_empty() {
            continue;
        }
        if pat.contains('/') {
            if rel_norm == pat || rel_norm.starts_with(&format!("{pat}/")) {
                return true;
            }
        } else if simple_glob_match(pat, name) {
            return true;
        }
    }
    false
}

fn simple_glob_match(pattern: &str, text: &str) -> bool {
    if !pattern.contains('*') {
        return pattern == text;
    }
    let parts: Vec<&str> = pattern.split('*').collect();
    let mut remainder = text;
    if let Some(&first) = parts.first()
        && !first.is_empty()
    {
        let Some(after) = remainder.strip_prefix(first) else {
            return false;
        };
        remainder = after;
    }
    let last_idx = parts.len().saturating_sub(1);
    for &part in parts.iter().take(last_idx).skip(1) {
        if part.is_empty() {
            continue;
        }
        let Some(pos) = remainder.find(part) else {
            return false;
        };
        remainder = &remainder[pos + part.len()..];
    }
    if let Some(&last) = parts.last()
        && !last.is_empty()
    {
        return remainder.ends_with(last);
    }
    true
}

fn scan_clean_entries(
    root: &Path,
    excluded_abs: Option<&Path>,
    extra_excludes: &[String],
    gitignored: &BTreeSet<PathBuf>,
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
            if gitignored.contains(&child_rel)
                || matches_extra_exclude(&child_rel, &name_str, extra_excludes)
            {
                continue;
            }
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

/// Computes the combined byte size across all `keep` submission files.
pub(crate) fn total_keep_bytes(root: &Path, keep: &[String]) -> Result<u64> {
    let mut total = 0_u64;
    for raw in keep {
        let rel = validate_keep_path(raw)?;
        let path = root.join(&rel);
        let meta = fs::metadata(&path)
            .map_err(|err| Error::io("stat keep submission file", &path, err))?;
        if !meta.is_file() {
            return Err(Error::PlanInvalid(format!(
                "submission path must be a regular file: {}",
                rel.display()
            )));
        }
        total = total.saturating_add(meta.len());
    }
    Ok(total)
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
