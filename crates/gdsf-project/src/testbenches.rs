//! Testbench discovery and lossless editing of the embedded schematic.
use super::*;

/// A saved experiment, separate from reusable circuit definitions.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Testbench {
    /// Path-derived identity, used by commands and tabs.
    pub name: String,
    /// Authored display name.
    pub label: String,
    /// Qualified definition of the designated DUT instance.
    pub circuit: String,
    /// JSON document relative to the project or dependency import root.
    pub file: PathBuf,
}

pub fn in_testbenches_dir(path: &Path) -> bool {
    path.components()
        .any(|part| part.as_os_str() == "testbenches")
}

pub fn is_testbench(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text).is_ok_and(|value| value["gdsf"] == "testbench")
}

/// Reads only authoring data; analysis validation belongs to the analysis service.
pub fn circuit(text: &str) -> Result<CircuitFile, String> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if value["gdsf"] != "testbench" {
        return Err("expected testbench document".into());
    }
    let mut body = value["circuit"].clone();
    let object = body
        .as_object_mut()
        .ok_or("testbench circuit must be an object")?;
    if object.contains_key("gdsf") || object.contains_key("layout") {
        return Err("testbench circuit has no marker or layout section".into());
    }
    object.insert("gdsf".into(), "circuit".into());
    CircuitFile::parse_repairing(&body.to_string())
        .map(|(file, _)| file)
        .map_err(|e| e.to_string())
}

/// Replaces only the embedded circuit, retaining analysis, measurements and checks.
pub fn with_circuit(original: &str, schematic: &str) -> Result<String, String> {
    circuit(original)?;
    let mut document: serde_json::Value =
        serde_json::from_str(original).map_err(|e| e.to_string())?;
    CircuitFile::parse(schematic).map_err(|e| e.to_string())?;
    let mut body: serde_json::Value = serde_json::from_str(schematic).map_err(|e| e.to_string())?;
    let body_object = body.as_object_mut().unwrap();
    body_object.remove("gdsf");
    body_object.remove("layout");
    document["circuit"] = body;
    Ok(serde_json::to_string_pretty(&document).map_err(|e| e.to_string())? + "\n")
}

impl Testbench {
    pub fn parse(root: &Path, path: &Path, text: &str) -> Result<Self, String> {
        let document: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let label = document["name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or("testbench needs a name")?;
        let dut = document["dut"]
            .as_str()
            .ok_or("testbench needs a dut instance name")?;
        let body = circuit(text)?;
        let matches: Vec<_> = body.instances.iter().filter(|i| i.name == dut).collect();
        if matches.len() != 1 || matches[0].definition.trim().is_empty() {
            return Err("dut must identify exactly one instance with a definition".into());
        }
        Ok(Self {
            name: circuit_name(root, path).ok_or("invalid testbench path")?,
            label: label.into(),
            circuit: matches[0].definition.clone(),
            file: relative(root, path),
        })
    }
}

pub(super) fn scan(root: &Path) -> (Vec<Testbench>, Vec<ScanFailure>) {
    let mut benches = Vec::new();
    let mut failed = Vec::new();
    for dir in source_dirs(root) {
        for entry in walkdir::WalkDir::new(dir).into_iter().filter_entry(|e| {
            is_relevant(root, e.path()) && !libraries::is_nested_project(root, e.path())
        }) {
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_file() || !is_json(entry.path()) {
                continue;
            }
            let file = relative(root, entry.path());
            let Some(text) = read_source(entry.path(), &file, &mut failed) else {
                continue;
            };
            if !is_testbench(&text) && !in_testbenches_dir(&file) {
                continue;
            }
            match Testbench::parse(root, entry.path(), &text) {
                Ok(bench) => benches.push(bench),
                Err(message) => failed.push(ScanFailure { file, message }),
            }
        }
    }
    benches.sort_by(|a, b| a.file.cmp(&b.file));
    (benches, failed)
}

#[cfg(test)]
mod tests {
    use super::*;
    const BENCH: &str = include_str!("../tests/fixtures/step_response.json");
    const PATH: &str = "demo/testbenches/rlc_step/step_response.json";

    #[test]
    fn native_and_browser_discover_the_same_association() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(PATH);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, BENCH).unwrap();
        let native = open(dir.path()).unwrap();
        let browser = open_sources(
            dir.path(),
            &Sources {
                name: None,
                files: vec![(PATH.into(), BENCH.into())],
            },
        );
        assert_eq!(native.testbenches, browser.testbenches);
        assert!(
            native.circuits.is_empty(),
            "experiments are not reusable circuit definitions"
        );
        let bench = &native.testbenches[0];
        assert_eq!(bench.name, "demo.testbenches.rlc_step.step_response");
        assert_eq!(bench.label, "Step response");
        assert_eq!(bench.circuit, "demo.circuits.rlc_step");
        let malformed = Sources {
            name: None,
            files: vec![(PATH.into(), "{".into())],
        };
        let retained = browser.rescan_sources(&malformed);
        assert_eq!(retained.testbenches, browser.testbenches);
        assert_eq!(retained.failed.len(), 1);
        fs::write(path, "{").unwrap();
        let retained = native.rescan();
        assert_eq!(retained.testbenches, native.testbenches);
        assert_eq!(retained.failed.len(), 1);
        assert!(browser
            .rescan_sources(&Sources::default())
            .testbenches
            .is_empty());
    }

    #[test]
    fn schematic_edits_preserve_the_experiment() {
        let mut file = circuit(BENCH).unwrap();
        file.instances
            .iter_mut()
            .find(|i| i.name == "VIN")
            .unwrap()
            .definition = "demo.models.source2".into();
        let updated = with_circuit(BENCH, &file.to_json().unwrap()).unwrap();
        let before: serde_json::Value = serde_json::from_str(BENCH).unwrap();
        let after: serde_json::Value = serde_json::from_str(&updated).unwrap();
        for key in ["gdsf", "name", "dut", "analysis", "measurements", "checks"] {
            assert_eq!(before[key], after[key], "{key} remains authored");
        }
        assert!(after["circuit"].get("layout").is_none());
        assert!(after["circuit"].get("gdsf").is_none());
        assert!(circuit(&updated)
            .unwrap()
            .instances
            .iter()
            .any(|i| i.definition == "demo.models.source2"));
    }
}
