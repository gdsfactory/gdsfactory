//! The dry run and real rewrite must refer to the same original byte ranges.

use gdsf_migrate::edits::{analyze, apply};

fn rewrite(source: &str, expected: &str) {
    let (patches, gaps) = analyze("tech.py", source);
    assert!(gaps.is_empty());
    let output = apply(source, &patches);
    assert_eq!(output, expected);
    assert!(patches.windows(2).all(|pair| pair[0].end <= pair[1].start));
    assert!(analyze("tech.py", &output).0.is_empty());
}

#[test]
fn adjacent_final_fields_do_not_consume_the_closing_parenthesis() {
    rewrite(
        "p = Pdk(models=a, model_cards=b)\nkeep()\n",
        "p = Pdk()\nkeep()\n",
    );
    rewrite(
        "p = Pdk(name='a', model_cards=cards, models=data)\nkeep()\n",
        "p = Pdk(name='a', )\nkeep()\n",
    );
}

#[test]
fn dropping_an_outer_field_subsumes_its_inner_edits() {
    rewrite(
        "p = Pdk(models=make(Pdk(models=items)), name='µ')\nkeep()\n",
        "p = Pdk(name='µ')\nkeep()\n",
    );
}

#[test]
fn independent_nested_edits_survive() {
    rewrite(
        "p = Pdk(models=a, base=Pdk(name='b', models=b), model_cards=c)\n",
        "p = Pdk(base=Pdk(name='b'))\n",
    );
}
