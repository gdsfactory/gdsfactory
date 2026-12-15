//! Child-process setup shared by the hosts.
//!
//! A host may be a Windows **GUI** subsystem binary, so a console child
//! (`uv`, the project's `python`, a model compiler, `git`, PowerShell) opens a
//! fresh console window for every invocation unless the spawn sets
//! `CREATE_NO_WINDOW`. The hosts pipe or capture the child's streams, so hiding
//! the window changes nothing about its I/O.

use std::process::Command;

/// Hide the console window a child would otherwise open on Windows. A no-op
/// elsewhere.
///
/// Call it on a command that does not set its own creation flags: the flag is
/// applied wholesale on Windows.
pub fn hide_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}
