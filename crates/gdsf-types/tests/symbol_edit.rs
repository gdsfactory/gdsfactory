//! Symbol SVG import.

use gdsf_types::symbol_edit::import_svg;

#[test]
fn imported_visibility_and_dash_gaps_are_preserved() {
    let hidden=import_svg(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 20"><path visibility="hidden" stroke="black" d="M0 0L100 20"/><path stroke="black" d="M10 10L20 10"/></svg>"#).unwrap();
    assert_eq!(hidden.drawing_bounds(), Some(([10., 10.], [20., 10.])));
    let dashed=import_svg(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 20"><path fill="none" stroke="black" stroke-dasharray="10 10" d="M0 10L100 10"/></svg>"#).unwrap();
    assert_eq!(dashed.drawing.len(), 5);
    assert_eq!(dashed.drawing[0].points, vec![[0., 10.], [10., 10.]]);
}
