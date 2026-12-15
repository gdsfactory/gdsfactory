//! The material model against gsim, from a frozen fixture.
//!
//! `fixtures/model_oracle.json` is cut from a run of gsim at a pinned commit
//! (its `provenance` section says which). It holds the cases that exercise the
//! model alone: validation, evaluation of one record, and dense sweeps. A case
//! carries its record inline; no database is needed. Numbers are compared by
//! their bits, with the JSON integer/float kind and the key order kept.

use std::sync::OnceLock;

use gdsf_materials::{
    Behavior, C0, EvalError, Evaluation, MaterialProperties, MaterialWarning, ResolvedMaterial,
    Value3,
};
use serde_json::{Map, Value};

fn oracle() -> &'static Value {
    static ORACLE: OnceLock<Value> = OnceLock::new();
    ORACLE.get_or_init(|| {
        serde_json::from_str(include_str!("fixtures/model_oracle.json"))
            .expect("model_oracle.json parses")
    })
}

fn section(name: &str) -> &'static Value {
    oracle()
        .get(name)
        .unwrap_or_else(|| panic!("model_oracle.json has no `{name}` section"))
}

/// The first difference between two JSON values, or `None` when they are the
/// same: numbers equal by `f64::to_bits` (and of the same integer/float kind),
/// objects with the same keys **in the same order**.
fn first_diff(path: &str, a: &Value, b: &Value) -> Option<String> {
    match (a, b) {
        (Value::Null, Value::Null) => None,
        (Value::Bool(x), Value::Bool(y)) if x == y => None,
        (Value::String(x), Value::String(y)) if x == y => None,
        (Value::Number(x), Value::Number(y)) => {
            if x.is_f64() != y.is_f64() {
                return Some(format!("{path}: number kind differs: {x} vs {y}"));
            }
            if x.is_f64() {
                let (fx, fy) = (x.as_f64().unwrap(), y.as_f64().unwrap());
                (fx.to_bits() != fy.to_bits()).then(|| format!("{path}: {x} vs {y} (bits differ)"))
            } else {
                (x != y).then(|| format!("{path}: {x} vs {y}"))
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: length {} vs {}", x.len(), y.len()));
            }
            x.iter()
                .zip(y)
                .enumerate()
                .find_map(|(i, (p, q))| first_diff(&format!("{path}[{i}]"), p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            let kx: Vec<&String> = x.keys().collect();
            let ky: Vec<&String> = y.keys().collect();
            if kx != ky {
                return Some(format!("{path}: keys {kx:?} vs {ky:?}"));
            }
            x.iter()
                .find_map(|(k, p)| first_diff(&format!("{path}.{k}"), p, &y[k]))
        }
        _ => Some(format!("{path}: {a} vs {b}")),
    }
}

/// Panics listing every failure, the first few in full.
#[track_caller]
fn assert_no_failures(what: &str, total: usize, failures: &[String]) {
    assert!(
        failures.is_empty(),
        "{what}: {} of {total} cases differ from the oracle:\n{}",
        failures.len(),
        failures
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn cases(name: &str) -> &'static Vec<Value> {
    section(name)
        .as_array()
        .unwrap_or_else(|| panic!("`{name}` is not a list"))
}

#[test]
fn the_comparison_helper_sees_bits_kinds_and_order() {
    let parse = |s: &str| serde_json::from_str::<Value>(s).unwrap();
    assert!(first_diff("$", &parse("0.0"), &parse("-0.0")).is_some());
    assert!(first_diff("$", &parse("4"), &parse("4.0")).is_some());
    assert!(first_diff("$", &parse(r#"{"a":1,"b":2}"#), &parse(r#"{"b":2,"a":1}"#)).is_some());
    assert!(first_diff("$", &parse("0.1"), &parse("0.1")).is_none());
    assert!(first_diff("$", &parse("0.30000000000000004"), &parse("0.3")).is_some());
}

#[test]
fn the_fixture_names_the_pinned_gsim_commit() {
    let provenance = section("provenance");
    assert_eq!(provenance["dirty"], Value::Bool(false));
    let commit = provenance["gsim_commit"].as_str().unwrap();
    assert_eq!(commit.len(), 40);
}

#[test]
fn the_speed_of_light_is_the_fixtures() {
    assert_eq!(C0.to_bits(), section("c0").as_f64().unwrap().to_bits());
}

#[test]
fn validate_matches_pydantic_for_every_case() {
    let cases = cases("validate");
    assert!(cases.len() > 200, "the validate section is missing cases");
    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let input = &case["input"];
        let expect_valid = case["valid"].as_bool().unwrap();
        let validated = MaterialProperties::validate(input);
        // The serde entry point is the same path.
        let deserialized = serde_json::from_value::<MaterialProperties>(input.clone());
        if validated.is_ok() != deserialized.is_ok() {
            failures.push(format!("{id}: validate and Deserialize disagree"));
        }
        match (expect_valid, validated) {
            (true, Ok(props)) => {
                // A case whose dump has non-finite numbers is only checked for
                // validity: JSON has no spelling for them.
                if case.get("nonfinite").is_none()
                    && let Some(d) = first_diff("$", &props.to_dict(), &case["dump"])
                {
                    failures.push(format!("{id}: dump differs: {d}"));
                }
            }
            (false, Err(_)) => {}
            (true, Err(e)) => failures.push(format!("{id}: pydantic accepts it, we reject: {e}")),
            (false, Ok(_)) => failures.push(format!("{id}: pydantic rejects it, we accept")),
        }
    }
    assert_no_failures("validate", cases.len(), &failures);
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// The record a case evaluates (its `props`, inline).
fn case_props(case: &Value) -> MaterialProperties {
    MaterialProperties::validate(&case["props"]).expect("inline props are valid")
}

fn value3_json(value: &Option<Value3>) -> Value {
    match value {
        None => Value::Null,
        Some(Value3::Scalar(v)) => Value::from(*v),
        Some(Value3::List(l)) => Value::Array(l.iter().map(|v| Value::from(*v)).collect()),
    }
}

fn behavior_name(behavior: Behavior) -> &'static str {
    match behavior {
        Behavior::Conductive => "conductive",
        Behavior::Dielectric => "dielectric",
    }
}

/// A resolved material as the fixture writes it, except that the prose
/// `validity_note` is replaced by the note's token (`note`).
fn resolved_json(r: &ResolvedMaterial) -> Value {
    let mut map = Map::new();
    map.insert("permittivity".into(), value3_json(&r.permittivity));
    map.insert("conductivity".into(), value3_json(&r.conductivity));
    map.insert("loss_tangent".into(), value3_json(&r.loss_tangent));
    map.insert("permeability".into(), value3_json(&r.permeability));
    map.insert(
        "material_axes".into(),
        match &r.material_axes {
            None => Value::Null,
            Some(m) => Value::Array(
                m.iter()
                    .map(|row| Value::Array(row.iter().map(|v| Value::from(*v)).collect()))
                    .collect(),
            ),
        },
    );
    map.insert("model_type".into(), r.model_type.clone().into());
    map.insert("model_source".into(), r.model_source.clone().into());
    map.insert("within_validity".into(), r.within_validity.into());
    match r.behavior() {
        Ok(b) => {
            map.insert("behavior".into(), behavior_name(b).into());
        }
        Err(e) => {
            map.insert("behavior".into(), Value::Null);
            map.insert("behavior_error".into(), e.python_class().into());
        }
    }
    map.insert("note".into(), r.note.token().into());
    Value::Object(map)
}

/// The token of gsim's prose `validity_note` (see `NoteKind::token`).
fn note_token(text: &str) -> String {
    if text.is_empty() {
        "none".into()
    } else if text.starts_with("validity range unspecified") {
        "unspecified_validity".into()
    } else if text.starts_with("no dispersion model covers") {
        "no_coverage".into()
    } else if text == "constant permittivity (no dispersion models)" {
        "constant_permittivity".into()
    } else if text.starts_with("conductive material") {
        "conductive_material".into()
    } else if text == "no permittivity data available" {
        "no_permittivity_data".into()
    } else {
        // Per-axis notes: "xx: no model found, using eps=1.0" and
        // "yy: validity unspecified (<source>)", in axis order.
        let parts: Vec<String> = ["xx", "yy", "zz"]
            .iter()
            .filter_map(|ax| {
                if text.contains(&format!("{ax}: no model found")) {
                    Some(format!("{ax}=no_model"))
                } else if text.contains(&format!("{ax}: validity unspecified")) {
                    Some(format!("{ax}=unspecified"))
                } else {
                    None
                }
            })
            .collect();
        assert!(!parts.is_empty(), "unclassified note: {text}");
        format!("per_axis:{}", parts.join(","))
    }
}

/// The oracle's `ok` object with the prose note replaced by its token.
fn expected_resolved_json(ok: &Value) -> Value {
    let mut map = ok.as_object().expect("ok is an object").clone();
    let text = map
        .shift_remove("validity_note")
        .expect("validity_note present");
    map.insert("note".into(), note_token(text.as_str().unwrap()).into());
    Value::Object(map)
}

/// The kind of a recorded Python warning (see `MaterialWarning::kind`).
fn warning_kind(w: &Value) -> String {
    let category = w["category"].as_str().unwrap();
    let message = w["message"].as_str().unwrap();
    match category {
        "DispersionCoverageWarning" => "dispersion_coverage".into(),
        "UserWarning" if message.starts_with("Material model for evaluation") => {
            "unspecified_validity".into()
        }
        other => panic!("unclassified warning {other}: {message}"),
    }
}

/// Compare an outcome with a recorded result: an error by its Python class
/// (the warnings emitted before a failure are not returned), a value exactly,
/// and the warnings by kind and order.
fn compare_outcome(expected: &Value, got: &Result<Evaluation, EvalError>) -> Option<String> {
    if let Some(class) = expected.get("error").and_then(Value::as_str) {
        return match got {
            Err(e) if e.python_class() == class => None,
            Err(e) => Some(format!("expected {class}, got {}", e.python_class())),
            Ok(_) => Some(format!("expected {class}, got a value")),
        };
    }
    let evaluation = match got {
        Ok(evaluation) => evaluation,
        Err(e) => return Some(format!("unexpected {}: {e}", e.python_class())),
    };
    if let Some(d) = first_diff(
        "$",
        &resolved_json(&evaluation.material),
        &expected_resolved_json(&expected["ok"]),
    ) {
        return Some(d);
    }
    compare_warnings(expected, &evaluation.warnings)
}

/// The recorded warnings and ours, by kind and in order.
fn compare_warnings(expected: &Value, warnings: &[MaterialWarning]) -> Option<String> {
    let want: Vec<String> = expected["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .map(warning_kind)
        .collect();
    let have: Vec<String> = warnings.iter().map(|w| w.kind().to_owned()).collect();
    (want != have).then(|| format!("warnings {have:?}, expected {want:?}"))
}

fn evaluate_case(props: &MaterialProperties, at: &Value) -> Result<Evaluation, EvalError> {
    match (at.get("wavelength_um"), at.get("frequency_hz")) {
        (Some(wl), None) => props.evaluate_at_wavelength(wl.as_f64().unwrap()),
        (None, Some(f)) => props.evaluate_at_frequency(f.as_f64().unwrap()),
        _ => panic!("a case evaluates at a wavelength or a frequency"),
    }
}

#[test]
fn evaluate_matches_gsim_to_the_bit_for_every_case() {
    let cases = cases("evaluate");
    assert!(cases.len() > 700, "the evaluate section is missing cases");
    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let got = evaluate_case(&case_props(case), &case["at"]);
        if let Some(d) = compare_outcome(&case["result"], &got) {
            failures.push(format!("{id}: {d}"));
        }
    }
    assert_no_failures("evaluate", cases.len(), &failures);
}

#[test]
fn dense_sweeps_of_the_optical_models_match_gsim_to_the_bit() {
    let sweeps = cases("sweep");
    assert!(!sweeps.is_empty());
    let mut failures = Vec::new();
    let mut points = 0;
    for sweep in sweeps {
        let name = sweep["material"].as_str().unwrap();
        let props = case_props(sweep);
        let wavelengths = sweep["wavelength_um"].as_array().unwrap();
        let expected = sweep["permittivity"].as_array().unwrap();
        for (wl, want) in wavelengths.iter().zip(expected) {
            points += 1;
            let wl = wl.as_f64().unwrap();
            let got = match props.evaluate_at_wavelength(wl) {
                Ok(e) => value3_json(&e.material.permittivity),
                Err(_) => Value::Null,
            };
            if let Some(d) = first_diff("$", &got, want) {
                failures.push(format!("{name} at {wl}: {d}"));
            }
        }
    }
    assert!(points >= 1000, "only {points} sweep points");
    assert_no_failures("sweep", points, &failures);
}
