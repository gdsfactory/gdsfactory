//! `gdsf-mirror`: report a package's mirror surface, or check
//! that the gdsfactory10 Python tree covers the pinned gdsfactory.
//!
//! ```text
//! gdsf-mirror surface  <gdsfactory-root>
//! gdsf-mirror required <gdsfactory-root>
//! gdsf-mirror check    <gdsfactory-root> <gdsf-root>
//! gdsf-mirror scaffold <gdsfactory-root> <gdsf-root>
//! ```

use std::path::Path;
use std::process::ExitCode;

use gdsf_mirror::{check, required_names, scaffold, surface};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("surface") => {
            let Some(root) = args.get(1) else {
                return usage();
            };
            let modules = surface(Path::new(root));
            let defined: usize = modules.values().map(|m| m.defined.len()).sum();
            let refused: usize = modules.values().map(|m| m.refused.len()).sum();
            println!(
                "{} modules, {defined} defined names, {refused} refused re-exports",
                modules.len()
            );
            for (relative, module) in &modules {
                let refused: Vec<&str> = module.refused.keys().map(String::as_str).collect();
                println!(
                    "  {relative}: {} defined, {} refused{}",
                    module.defined.len(),
                    refused.len(),
                    if refused.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", refused.join(", "))
                    }
                );
            }
            ExitCode::SUCCESS
        }
        Some("check") => {
            let (Some(gdsfactory), Some(gdsf)) = (args.get(1), args.get(2)) else {
                return usage();
            };
            let report = check(Path::new(gdsfactory), Path::new(gdsf));
            let pending = report
                .signature_issues
                .iter()
                .filter(|issue| issue.kind == "pending argument")
                .count();
            println!(
                "mirror: {}/{} names covered; {} module(s) missing, {} name(s) missing, {} refused name(s) homeless, {} parameter(s) unclassified, {} callable(s) undecorated, {} component signature error(s), {} pending argument(s)",
                report.covered,
                report.required,
                report.missing_files.len(),
                report.missing_names.len(),
                report.missing_refused.len(),
                report.param_issues.len(),
                report.undecorated.len(),
                report.signature_issues.len() - pending,
                pending
            );
            for module in &report.missing_files {
                println!("  missing module  {module}");
            }
            let mut current = String::new();
            for (module, name) in &report.missing_names {
                if module != &current {
                    println!("  {module}:");
                    current.clone_from(module);
                }
                println!("    {name}");
            }
            for (home, name) in &report.missing_refused {
                println!("  refused  {name} -> {home}");
            }
            for issue in &report.param_issues {
                println!(
                    "  {}  {}.{}: {}",
                    issue.kind, issue.module, issue.function, issue.name
                );
            }
            for (module, function) in &report.undecorated {
                println!("  diverges without @mirrors  {module}.{function}");
            }
            for issue in &report.signature_issues {
                println!(
                    "  {}  {}.{}: {}",
                    issue.kind, issue.module, issue.function, issue.name
                );
            }
            if report.is_complete() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Some("required") => {
            let Some(root) = args.get(1) else {
                return usage();
            };
            for (module, name) in required_names(Path::new(root)) {
                println!("{module}\t{name}");
            }
            ExitCode::SUCCESS
        }
        Some("scaffold") => {
            let (Some(gdsfactory), Some(gdsf)) = (args.get(1), args.get(2)) else {
                return usage();
            };
            let written = scaffold(Path::new(gdsfactory), Path::new(gdsf));
            println!("wrote {} module(s)", written.len());
            for module in &written {
                println!("  {module}");
            }
            ExitCode::SUCCESS
        }
        _ => usage(),
    }
}

fn usage() -> ExitCode {
    eprintln!("usage: gdsf-mirror surface|required|check|scaffold <gdsfactory-root> [<gdsf-root>]");
    ExitCode::from(2)
}
