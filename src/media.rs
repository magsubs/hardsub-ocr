//! ffmpeg discovery and a child-process runner with an explicit timeout.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::Duration;

use wait_timeout::ChildExt;

/// Environment variable that overrides ffmpeg discovery.
pub const FFMPEG_ENV: &str = "HARDSUB_OCR_FFMPEG";

/// Locates `ffmpeg`: `$HARDSUB_OCR_FFMPEG` first, then `PATH`.
#[must_use]
pub fn ffmpeg() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(FFMPEG_ENV).map(PathBuf::from)
        && is_executable(&path)
    {
        return Some(path);
    }
    which("ffmpeg")
}

/// Finds an executable named `name` on `PATH`.
#[must_use]
pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|directory| directory.join(name))
        .find(|candidate| is_executable(candidate))
}

fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Captured output of a child process.
#[derive(Debug)]
pub struct Output {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: bool,
}

impl Output {
    /// True when the process exited successfully before the timeout.
    #[must_use]
    pub fn success(&self) -> bool {
        !self.timed_out && self.status.success()
    }
}

/// Runs `command`, capturing stdout/stderr, and kills it once `timeout` elapses.
///
/// # Errors
///
/// Returns `std::io::Error` when the child cannot be spawned, waited on or
/// killed, or when reading its pipes fails. A non-zero exit or a timeout is
/// **not** an error; inspect [`Output::status`] and [`Output::timed_out`].
pub fn run(command: &mut Command, timeout: Duration) -> io::Result<Output> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("stdout pipe missing"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("stderr pipe missing"))?;
    let stdout_reader = thread::spawn(move || read_all(stdout));
    let stderr_reader = thread::spawn(move || read_all(stderr));

    let (status, timed_out) = match child.wait_timeout(timeout)? {
        Some(status) => (status, false),
        None => {
            child.kill()?;
            (child.wait()?, true)
        }
    };
    let stdout = join_reader(stdout_reader)?;
    let stderr = join_reader(stderr_reader)?;
    Ok(Output {
        status,
        stdout,
        stderr,
        timed_out,
    })
}

fn read_all(mut reader: impl Read) -> io::Result<Vec<u8>> {
    let mut buffer = Vec::new();
    reader.read_to_end(&mut buffer)?;
    Ok(buffer)
}

fn join_reader(handle: thread::JoinHandle<io::Result<Vec<u8>>>) -> io::Result<Vec<u8>> {
    handle
        .join()
        .map_err(|_| io::Error::other("output reader panicked"))?
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn discovers_sh_on_path() {
        assert!(which("sh").is_some());
        assert!(which("definitely-not-a-real-tool-xyz").is_none());
    }

    #[test]
    fn timeout_kills_child() {
        let mut command = Command::new("sleep");
        command.arg("30");
        let started = Instant::now();
        let output = run(&mut command, Duration::from_millis(200)).expect("run");
        assert!(output.timed_out);
        assert!(!output.success());
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
