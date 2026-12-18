use gdsf_units::{Annotation, Error, Expression, Unit};

#[test]
fn named_arithmetic_is_separate_from_predicates() {
    let expr: Expression = "2 * (width_1 + gap) - width_1".parse().unwrap();
    assert_eq!(expr.names(), &["width_1", "gap"]);
    assert_eq!(expr.evaluate(&[0.5, 0.25]), Some(1.0));
    assert_eq!(expr.evaluate(&[0.5]), None);
    assert_eq!(expr.evaluate(&[f64::INFINITY, 0.0]), None);
    assert_eq!(
        "1 / n".parse::<Expression>().unwrap().evaluate(&[0.0]),
        None
    );
    assert_eq!(
        "1e-3 + .5".parse::<Expression>().unwrap().evaluate(&[]),
        Some(0.501)
    );
    for text in ["", ".", "a < b", "obj.x", "name()", "a[0]", "a ** 2"] {
        assert!(text.parse::<Expression>().is_err(), "{text}");
    }
    assert!("x".repeat(257).parse::<Expression>().is_err());
    assert!("> width".parse::<Annotation>().is_err());
}

fn unit(name: &str) -> Unit {
    name.parse().unwrap()
}

fn accepts(text: &str, value: f64) -> bool {
    text.parse::<Annotation>().unwrap().accepts(value)
}

#[test]
fn conversions_and_aliases() {
    for (source, value, target, expected) in [
        ("nm", 1550., "um", 1.55),
        ("µm", 0.5, "nm", 500.),
        ("μm", 1., "m", 1e-6),
        ("cm", 20., "mm", 200.),
        ("°", 180., "rad", std::f64::consts::PI),
        ("THz", 0.5, "GHz", 500.),
        ("MHz", 2., "kHz", 2000.),
        ("fs", 1000., "ps", 1.),
        ("us", 1., "ns", 1000.),
        ("V", -1., "mV", -1000.),
        ("mA", 1., "A", 0.001),
        ("W", 1., "mW", 1000.),
        ("Ω", 50., "ohm", 50.),
    ] {
        let (a, b) = (unit(source), unit(target));
        assert_eq!(a.convert(value, b).unwrap(), expected, "{a} to {b}");
        assert_eq!(b.convert(expected, a).unwrap(), value, "{b} to {a}");
        assert_eq!(unit(&a.to_string()), a);
    }
}

#[test]
fn incompatible_unknown_and_out_of_range() {
    for text in ["", "umm", "mhz", "KHz", "nm trailing"] {
        assert!(matches!(text.parse::<Unit>(), Err(Error::UnknownUnit(_))));
    }
    for (a, b) in [("V", "m"), ("Hz", "s"), ("GHz", "nm")] {
        assert_eq!(
            unit(a).convert(1., unit(b)),
            Err(Error::Incompatible(unit(a), unit(b)))
        );
    }
    assert_eq!(
        unit("m").convert(f64::MAX, unit("nm")),
        Err(Error::OutOfRange)
    );
    assert_eq!(
        unit("nm").convert(f64::from_bits(1), unit("m")),
        Err(Error::OutOfRange)
    );
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(unit("m").convert(bad, unit("m")), Err(Error::OutOfRange));
        assert!(accepts("um", bad));
        assert!(!accepts(". != 0", bad));
    }
}

#[test]
fn metadata_compose_in_the_declared_unit() {
    let width = Annotation::from_metadata(["um", "> 0", "µm", ".2 <= . <= 8E-1"]).unwrap();
    assert_eq!(width.unit(), Some(unit("um")));
    for nm in [200., 450., 800.] {
        assert!(!width.accepts(nm));
        assert!(width.accepts(unit("nm").convert(nm, unit("um")).unwrap()));
    }
    assert!(matches!(
        Annotation::from_metadata(["um", "nm"]),
        Err(Error::Conflict(..))
    ));
    let count = Annotation::from_metadata([". >= 2", ". % 2 == 0"]).unwrap();
    assert_eq!(count.unit(), None);
    assert!(count.accepts(4.));
    assert!(!count.accepts(3.));
    assert!(!count.accepts(0.));
}

#[test]
fn an_omitted_input_is_a_separate_leading_operand() {
    for (short, explicit, pass, fail) in [
        ("< 3", ". < 3", 2., 3.),
        (">= .5", ". >= .5", 0.5, 0.4),
        ("!= 0", ". != 0", 2., 0.),
        ("% 90 == 0", ". % 90 == 0", 180., 45.),
        ("* 2 + 1 < 10", ". * 2 + 1 < 10", 4., 5.),
        ("/ 2 >= 1", ". / 2 >= 1", 2., 1.),
        ("+ 1 <= 10", ". + 1 <= 10", 9., 10.),
        ("-1 < 3", ". - 1 < 3", 3., 4.),
    ] {
        for text in [short, explicit] {
            assert!(accepts(text, pass), "{text}");
            assert!(!accepts(text, fail), "{text}");
        }
    }
    assert!(!accepts("-1 < . < 3", -2.));
    assert!(accepts("-1 < . < 3", 0.));
    assert!(Annotation::from_metadata(["um", ">= 0.2", "<= 0.8"])
        .unwrap()
        .accepts(0.5));
    for text in ["< .", "* . < 10", "um 5 < 10", "um <"] {
        assert!(text.parse::<Annotation>().is_err(), "{text}");
    }
}

#[test]
fn chains_compare_adjacent_values() {
    for text in ["1.0<.<3.0", " 1 < . < 3 ", "3. > . > 1", "0 < 1 < . < 3"] {
        assert!(accepts(text, 2.));
        assert!(!accepts(text, 1.));
        assert!(!accepts(text, 3.));
    }
    assert!(accepts("-180 <= . < 180", -180.));
    assert!(!accepts("-180 <= . < 180", 180.));
    assert!(accepts(". >= 1e+9", 1e9));
}

#[test]
fn arithmetic_precedence_and_invalid_intermediates() {
    assert!(accepts("1 + . * 2 == 7", 3.));
    assert!(accepts("(1 + .) * 2 == 8", 3.));
    assert!(accepts(". / 2 / 3 == 1", 6.));
    assert!(accepts("-(-.) == +.", -3.));
    assert!(accepts("(. - 1) % 5 == 0", 11.));
    assert!(!accepts(". * . < 4", -2.));
    assert!(!accepts("1 / . != 0", 0.));
    assert!(!accepts(". % 0 != 1", 5.));
    assert!(!accepts("1 / (. * .) == 0", f64::MAX));
}

#[test]
fn malformed_or_non_numeric_metadata_is_rejected() {
    for text in [
        "",
        " ",
        "um .",
        "um > 0",
        "um 1 < . < 1000",
        "deg % 90 == 0",
        "um.>0",
        "1 < 2",
        "sqrt(.) < 2",
        "um . >= width",
        ". > 1e",
        ". > 1e-999",
        ". < 1e999",
        ". < 1 0",
        ".. > 1",
        ". < 2 <",
        ". = 1",
        ". < (1 + 2",
        ". <= 1)",
        ". < 1 garbage",
        ". >= 1nm",
        ". + 1",
        "1.0<.0<3.0",
    ] {
        assert!(text.parse::<Annotation>().is_err(), "{text}");
    }
    assert!(format!("{} . > 0", "-".repeat(256))
        .parse::<Annotation>()
        .is_err());
}
