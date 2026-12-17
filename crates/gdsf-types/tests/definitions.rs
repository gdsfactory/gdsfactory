//! Definitions, their content keys, and schematics.

use gdsf_types::{
    definition_id, CodeHash, ContextId, DefinitionError, DefinitionKind, DefinitionMeta,
    ModuleBuilder, ParamSpec, ParamType, ParamValue, Params, PortSpec, Terminal,
};

fn ways_params(ways: i64) -> Params {
    let mut params = Params::new();
    params.set("ways", ParamValue::Int(ways));
    params
}

#[test]
fn code_hash_changes_the_content_key() {
    let meta_a = DefinitionMeta::new("rect", DefinitionKind::Primitive, vec![], CodeHash(1));
    let meta_b = DefinitionMeta::new("rect", DefinitionKind::Primitive, vec![], CodeHash(2));
    assert_ne!(
        meta_a.provisional_key(ContextId(0), &Params::new()),
        meta_b.provisional_key(ContextId(0), &Params::new()),
        "a code change must change the key"
    );
}

#[test]
fn an_unset_parameter_is_a_value() {
    // `None` is a value, accepted by every type, and a `None` default is
    // optional while a missing default is required.
    //
    assert!(ParamType::Int.accepts(&ParamValue::None));
    assert!(ParamType::Sequence.accepts(&ParamValue::None));

    let required = ParamSpec::required("width", ParamType::Float);
    let optional = ParamSpec {
        name: "angle".to_owned(),
        ty: ParamType::Float,
        default: Some(ParamValue::None),
    };

    // A required parameter with no value is missing, even beside an optional
    // one.
    let missing = Params::resolve(&[required, optional.clone()], &Params::new()).unwrap_err();
    assert!(matches!(missing, DefinitionError::MissingParameter(name) if name == "width"));

    // An optional `None` default is applied; an explicit `None` is the same
    // value, and it keys differently from `0.0`.
    let defaulted = Params::resolve(std::slice::from_ref(&optional), &Params::new()).unwrap();
    assert_eq!(defaulted.get("angle"), Some(&ParamValue::None));

    let mut set = Params::new();
    set.set("angle", ParamValue::None);
    let as_none = Params::resolve(std::slice::from_ref(&optional), &set).unwrap();
    let mut zero = Params::new();
    zero.set("angle", ParamValue::Float(0.0));
    let as_zero = Params::resolve(&[optional], &zero).unwrap();
    assert_eq!(as_none.canonical_bytes(), defaulted.canonical_bytes());
    assert_ne!(as_none.canonical_bytes(), as_zero.canonical_bytes());
}

#[test]
fn schematic_module_records_instances_and_nets() {
    let module = ModuleBuilder::new("top")
        .port(PortSpec::new(
            "o1",
            gdsf_types::PortBinding::rectangle(1, 0, 500),
        ))
        .place("m1", definition_id("splitter"), ways_params(2))
        .connect(
            "n1",
            Terminal::Interface("o1".to_owned()),
            Terminal::Port {
                instance: "m1".to_owned(),
                port: "out0".to_owned(),
            },
        )
        .build();

    assert_eq!(module.name, "top");
    assert_eq!(module.interface.names().collect::<Vec<_>>(), ["o1"]);
    assert_eq!(module.body.instances.len(), 1);
    assert_eq!(module.body.instances[0].name, "m1");
    assert_eq!(module.body.nets.len(), 1);
    assert_eq!(module.body.nets[0].terminals.len(), 2);
}

#[test]
fn a_reference_value_is_kind_typed() {
    use gdsf_types::Reference;

    let schema = vec![ParamSpec::required("xs", ParamType::CrossSection)];
    let mut params = Params::new();
    params.set(
        "xs",
        ParamValue::CrossSection(Reference::new("components.strip", {
            let mut inner = Params::new();
            inner.set("width", ParamValue::Int(500));
            inner
        })),
    );
    assert!(Params::resolve(&schema, &params).is_ok());

    // A cross-section-typed parameter rejects a cell reference.
    let mut wrong = Params::new();
    wrong.set(
        "xs",
        ParamValue::Cell(Reference::new("components.bend", Params::new())),
    );
    assert!(matches!(
        Params::resolve(&schema, &wrong),
        Err(DefinitionError::ParamTypeMismatch { .. })
    ));
}

#[test]
fn a_lazy_string_default_still_takes_a_reference() {
    // A cross-section parameter declared by a lazy string default infers
    // `Str`, yet an instance or a circuit may hold it as a resolved reference;
    // the schematic contract must accept either spelling.
    //
    use gdsf_types::Reference;

    let schema = vec![ParamSpec::required("cross_section", ParamType::Str)];
    let mut params = Params::new();
    params.set(
        "cross_section",
        ParamValue::CrossSection(Reference::new("demo.xsections.strip", Params::new())),
    );
    assert!(
        Params::resolve(&schema, &params).is_ok(),
        "a Str-typed spec takes the resolved reference"
    );
}

#[test]
fn an_untyped_parameter_takes_anything() {
    // A signature with no annotation and a `None` default is unconstrained: a cross-section reference must not be rejected by a
    // scalar spelling the parameter never declared. This is what a `cross_section=None`
    // pcell (for example `demo.bends.bend_euler`) infers, and inferring `float`
    // used to reject the reference and empty the whole contract.
    //
    use gdsf_types::Reference;

    let spec = ParamSpec {
        name: "cross_section".into(),
        ty: ParamType::Any,
        default: Some(ParamValue::None),
    };
    let reference = ParamValue::CrossSection(Reference::new("demo.xsections.strip", Params::new()));
    let mut params = Params::new();
    params.set("cross_section", reference.clone());
    let resolved =
        Params::resolve(std::slice::from_ref(&spec), &params).expect("accepts a reference");
    assert_eq!(resolved.get("cross_section"), Some(&reference));
    // The `None` default resolves to the unset value, and every other value is
    // accepted too.
    let resolved =
        Params::resolve(std::slice::from_ref(&spec), &Params::new()).expect("the default holds");
    assert_eq!(resolved.get("cross_section"), Some(&ParamValue::None));
    assert!(ParamType::Any.accepts(&ParamValue::Float(1.5)));
    assert!(ParamType::Any.accepts(&ParamValue::Str("strip".into())));
}

#[test]
fn a_reference_drives_the_content_key_and_round_trips() {
    use gdsf_types::{CircuitParam, Reference};

    let reference = |width: i64| {
        let mut inner = Params::new();
        inner.set("width", ParamValue::Int(width));
        ParamValue::CrossSection(Reference::new("components.strip", inner))
    };

    // The nested parameters drive the key: a different bound width differs.
    let mut a = Params::new();
    a.set("xs", reference(500));
    let mut b = Params::new();
    b.set("xs", reference(300));
    assert_ne!(a.canonical_bytes(), b.canonical_bytes());

    // The canonical JSON form round-trips.
    let value = reference(500);
    let json = serde_json::to_string(&CircuitParam(value.clone())).unwrap();
    assert!(json.contains(r#""kind":"cross_section""#));
    assert!(json.contains(r#""definition":"components.strip""#));
    assert!(json.contains(r#""width":500"#));
    assert_eq!(
        serde_json::from_str::<CircuitParam>(&json).unwrap().0,
        value
    );
}

#[test]
fn a_reference_round_trips_through_its_summary() {
    use gdsf_types::{parse_reference, parse_reference_with, ParamValue, Params, Reference};

    let mut params = Params::new();
    params.set("width", ParamValue::Int(500));
    let reference = Reference::new("components.strip", params);

    let parsed = parse_reference(&reference.summary()).expect("parses");
    assert_eq!(parsed, reference);

    // A bare name has no parameters.
    let bare = parse_reference("components.mmi").expect("parses");
    assert_eq!(bare.definition, "components.mmi");
    assert!(bare.params.is_empty());

    // Scalars take their obvious type; strings may be quoted.
    let mixed = parse_reference("p(x=1, y=2.5, on=true, name=\"a\")").expect("parses");
    assert_eq!(mixed.params.get("x"), Some(&ParamValue::Int(1)));
    assert_eq!(mixed.params.get("y"), Some(&ParamValue::Float(2.5)));
    assert_eq!(mixed.params.get("on"), Some(&ParamValue::Bool(true)));
    assert_eq!(
        mixed.params.get("name"),
        Some(&ParamValue::Str("a".to_owned()))
    );

    // A positional argument is named from the parameter names; without names
    // it is rejected (a `Reference`'s parameters are keyed by name).
    let named =
        parse_reference_with("components.strip(400)", &["width".to_owned()]).expect("parses");
    assert_eq!(named.params.get("width"), Some(&ParamValue::Int(400)));
    assert!(parse_reference("components.strip(400)").is_none());

    // Not a reference.
    assert!(parse_reference("").is_none());
    assert!(parse_reference("p(broken)").is_none());
}

#[test]
fn mapping_parameters_are_not_sequences() {
    let mapping = ParamValue::Map(std::collections::BTreeMap::from([(
        "a".into(),
        ParamValue::Float(1.0),
    )]));
    let sequence = ParamValue::Sequence(vec![ParamValue::Float(1.0)]);
    assert!(ParamType::Map.accepts(&mapping));
    assert!(!ParamType::Sequence.accepts(&mapping));
    assert!(!ParamType::Map.accepts(&sequence));
    assert!(ParamType::Map.accepts(&ParamValue::None));
    let mut params = Params::new();
    params.set("symbols", mapping.clone());
    let resolved =
        Params::resolve(&[ParamSpec::required("symbols", ParamType::Map)], &params).unwrap();
    assert_eq!(resolved.get("symbols"), Some(&mapping));
    params.set("symbols", sequence);
    assert!(Params::resolve(&[ParamSpec::required("symbols", ParamType::Map)], &params).is_err());
}

#[test]
fn a_layer_parameter_takes_a_name_or_a_pair() {
    let pair = ParamValue::Sequence(vec![ParamValue::Int(1), ParamValue::Int(0)]);
    assert!(ParamType::Layer.accepts(&ParamValue::Str("WG".into())));
    assert!(ParamType::Layer.accepts(&pair));
    assert!(ParamType::Layer.accepts(&ParamValue::None));
    assert!(
        !ParamType::Layer.accepts(&ParamValue::Int(3)),
        "a bare int is gdsfactory9's KLayout layer index, which gdsfactory10 does not have"
    );
    assert!(!ParamType::Layer.accepts(&ParamValue::Float(1.0)));
    assert!(!ParamType::Layer.accepts(&ParamValue::Bool(true)));
    let mut params = Params::new();
    params.set("layer", ParamValue::Str("SLAB".into()));
    let resolved =
        Params::resolve(&[ParamSpec::required("layer", ParamType::Layer)], &params).unwrap();
    assert_eq!(resolved.get("layer"), Some(&ParamValue::Str("SLAB".into())));
}
