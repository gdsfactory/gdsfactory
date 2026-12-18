use gdsf_scan::{analyze, Contract};
use gdsf_types::{ParamValue, Params};
use std::path::Path;

fn scan(source: &str) -> Result<Contract, String> {
    let a = analyze(Path::new("/p"), Path::new("/p/a.py"), source);
    let params = a
        .pcells
        .first()
        .map(|d| &d.params)
        .or_else(|| a.cross_sections.first().map(|d| &d.params))
        .or_else(|| a.materializers.first().map(|d| &d.params))
        .unwrap();
    Contract::compile(params)
}

#[test]
fn omitted_vs_overridden_and_nested_predicates() {
    let c = scan(r#"Length = Annotated[float, 'um']
type Positive = Annotated[Length, '> 0']
@gf.cell
def pair(width: Positive = 2, span: Positive = gf.expr('pitch + width'), pitch: Length = gf.expr('2 * width'), sizes: dict[str, list[Positive]] = {'a': [1]}): pass
"#).unwrap();
    assert_eq!(c.label("width"), Some("> 0, um"));
    let mut p = Params::new();
    p.set("width", ParamValue::Float(3.));
    assert_eq!(
        c.resolve(&p).unwrap().get("span"),
        Some(&ParamValue::Float(9.))
    );
    assert!(p.get("span").is_none());
    p.set("pitch", ParamValue::Float(4.));
    assert_eq!(
        c.resolve(&p).unwrap().get("span"),
        Some(&ParamValue::Float(7.))
    );
    p.set("width", ParamValue::Float(0.));
    assert!(c.resolve(&p).unwrap_err().contains("width"));
    assert!(scan(
        "@gf.xsection\ndef x(v: dict[str,list[Annotated[int, '% 2 == 0']]] = {'a':[2,3]}): pass"
    )
    .unwrap_err()
    .contains("[1]"));
}

#[test]
fn diagnostics_use_real_source_locations_and_skip_unknown_calls() {
    let source = r#"@gf.validate
def pair(n: Annotated[int, "% 2 == 0"]=2, width: Annotated[float, "> 0"]=gf.expr("n*2")): pass
a = pair(3)
pair(n=-2)
pair(-2, width=4)
pair(dynamic())
@gf.model
def model(y: Annotated[int, "> 0"]=0): pass
@gf.materializer
def route(c, spines, gap=gf.expr("missing")): pass
"#;
    let issues = gdsf_scan::contract_diagnostics(source);
    let spans: Vec<_> = issues.iter().map(|d| &source[d.offsets.clone()]).collect();
    assert_eq!(spans, ["pair(3)", "pair(n=-2)", "route"]);
}

#[test]
fn invalid_declarations_and_dynamic_inputs() {
    for (signature, reason) in [
        ("x=gf.expr('x')", "circular"),
        ("x=gf.expr('missing')", "unknown"),
        ("x=gf.expr('1 / 0')", "arithmetic"),
        ("x:int=gf.expr('1 / 2')", "integer"),
        (
            "x: Annotated[float,'um']=1, y=gf.expr('x'), z: Annotated[float,'nm']=gf.expr('y')",
            "mixed units",
        ),
        ("x: Annotated[float,'> 0']=gf.expr('-1')", "expected"),
    ] {
        assert!(scan(&format!("@gf.cell\ndef test({signature}): pass"))
            .unwrap_err()
            .contains(reason));
    }
    let c=scan("@gf.materializer\ndef route(c, spines, width=dynamic(), pitch=gf.expr('width * pi')): pass").unwrap();
    assert!(c.resolve(&Params::new()).unwrap().get("pitch").is_none());
    let mut args = Params::new();
    args.set("width", ParamValue::Int(1));
    assert_eq!(
        c.resolve(&args).unwrap().get("pitch"),
        Some(&ParamValue::Float(std::f64::consts::PI))
    );
}
