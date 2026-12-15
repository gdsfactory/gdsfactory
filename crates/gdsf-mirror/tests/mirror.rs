//! Tests for the mirror surface and check.

use std::fs;
use std::path::Path;

use gdsf_mirror::{check, required_names, scaffold, surface};
use tempfile::TempDir;

fn write(root: &Path, relative: &str, body: &str) {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, body).unwrap();
}

#[test]
fn defined_names_are_required_but_incidental_kfactory_is_not() {
    let directory = TempDir::new().unwrap();
    let root = directory.path();
    write(
        root,
        "foo.py",
        "from kfactory import Instance\n\ndef a():\n    pass\n\nX = 1\n\ndef _private():\n    pass\n",
    );
    write(
        root,
        "__init__.py",
        "from gdsfactory.foo import a\nfrom kfactory import Instance\n\n__all__ = [\"a\", \"Instance\"]\n",
    );
    let modules = surface(root);

    let foo = &modules["foo.py"];
    assert!(foo.defined.contains("a"), "{foo:?}");
    assert!(foo.defined.contains("X"), "{foo:?}");
    assert!(!foo.defined.contains("_private"), "{foo:?}");
    // No `__all__`, not an `__init__`: the kfactory import is incidental.
    assert!(foo.refused.is_empty(), "{foo:?}");

    let init = &modules["__init__.py"];
    assert!(init.refused.contains_key("Instance"), "{init:?}");
    assert!(init.required.contains("a"), "{init:?}");
    assert!(init.required.contains("Instance"), "{init:?}");
}

#[test]
fn check_reports_a_missing_name_and_clears_when_bound() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "foo.py", "def a():\n    pass\n");
    write(
        gdsfactory.path(),
        "__init__.py",
        "from gdsfactory.foo import a\n\n__all__ = [\"a\"]\n",
    );

    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "foo.py",
        "def a():\n    raise NotImplementedError\n",
    );
    write(gdsf.path(), "__init__.py", "from gdsfactory.foo import a\n");
    assert!(check(gdsfactory.path(), gdsf.path()).is_complete());

    // Dropping the name from the mirror module is reported.
    write(gdsf.path(), "foo.py", "b = 1\n");
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(!report.is_complete());
    assert!(
        report
            .missing_names
            .contains(&("foo.py".to_owned(), "a".to_owned())),
        "{report:?}"
    );
}

#[test]
fn lazy_exports_unpack_dictionary_keys_and_category_names() {
    let original = TempDir::new().unwrap();
    let mirror = TempDir::new().unwrap();
    write(
        original.path(),
        "__init__.py",
        "bend = 1\nbends = 2\nmissing = 3\n",
    );
    write(
        mirror.path(),
        "__init__.py",
        "_cells = {'bend': 'missing'}\n_categories = ('bends',)\n__all__ = [*_cells, *_categories]\n",
    );
    let report = check(original.path(), mirror.path());
    assert_eq!(
        report.missing_names,
        vec![("__init__.py".into(), "missing".into())]
    );
}

#[test]
fn a_top_level_removed_call_satisfies_the_check() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "config.py", "CONF = 1\n");

    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "config.py",
        "from gdsfactory._removed import removed\n\nremoved(\"gdsfactory.config\", \"CONF\", \"no global config\")\n",
    );
    assert!(check(gdsfactory.path(), gdsf.path()).is_complete());

    // A call recorded for a different module does not cover it.
    write(
        gdsf.path(),
        "config.py",
        "from gdsfactory._removed import removed\n\nremoved(\"gdsfactory.other\", \"CONF\", \"no global config\")\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(
        report
            .missing_names
            .contains(&("config.py".to_owned(), "CONF".to_owned())),
        "{report:?}"
    );
}

#[test]
fn required_names_lists_the_surface() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "m.py", "def a():\n    pass\n\nX = 1\n");
    write(
        gdsfactory.path(),
        "__init__.py",
        "from gdsfactory.m import a\n\n__all__ = [\"a\"]\n",
    );
    let names = required_names(gdsfactory.path());
    assert!(
        names.contains(&("gdsfactory.m".to_owned(), "a".to_owned())),
        "{names:?}"
    );
    assert!(
        names.contains(&("gdsfactory.m".to_owned(), "X".to_owned())),
        "{names:?}"
    );
    assert!(
        names.contains(&("gdsfactory".to_owned(), "a".to_owned())),
        "{names:?}"
    );
}

#[test]
fn a_missing_mirror_module_is_reported() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "deep/thing.py", "def a():\n    pass\n");
    let gdsf = TempDir::new().unwrap();
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(report.missing_files.contains(&"deep/thing.py".to_owned()));
}

#[test]
fn scaffold_reexports_a_name_the_tree_already_binds() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "alpha.py", "def thing():\n    pass\n");
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "somewhere.py",
        "def thing():\n    raise NotImplementedError\n",
    );
    let written = scaffold(gdsfactory.path(), gdsf.path());
    assert_eq!(written, vec!["alpha.py".to_owned()]);
    let body = fs::read_to_string(gdsf.path().join("alpha.py")).unwrap();
    assert!(
        body.contains("from gdsfactory.somewhere import thing"),
        "{body}"
    );
    assert!(!body.contains("@stub"), "{body}");
}

#[test]
fn a_diverging_callable_without_mirrors_is_reported() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "m.py", "def f(a):\n    pass\n");
    let gdsf = TempDir::new().unwrap();
    write(gdsf.path(), "m.py", "def f(a):\n    pass\n");
    assert!(check(gdsfactory.path(), gdsf.path()).undecorated.is_empty());

    write(gdsf.path(), "m.py", "def f(a, b):\n    pass\n");
    let report = check(gdsfactory.path(), gdsf.path());
    assert_eq!(
        report.undecorated,
        vec![("m.py".to_owned(), "f".to_owned())]
    );

    write(
        gdsf.path(),
        "m.py",
        "@mirrors(\"gdsfactory.m.f\", adds=(\"b\",))\ndef f(a, b):\n    pass\n",
    );
    assert!(check(gdsfactory.path(), gdsf.path()).is_complete());
}

#[test]
fn every_mirrored_parameter_must_be_classified() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "m.py", "def f(a, b):\n    pass\n");
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "m.py",
        "@mirrors(\"gdsfactory.m.f\")\ndef f(a, c):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    let names: Vec<&str> = report
        .param_issues
        .iter()
        .map(|issue| issue.name.as_str())
        .collect();
    assert!(names.contains(&"b"), "{report:?}");
    assert!(names.contains(&"c"), "{report:?}");

    write(
        gdsf.path(),
        "m.py",
        "@mirrors(\"gdsfactory.m.f\", pending=(\"b\",), adds=(\"c\",))\ndef f(a, c):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(report.param_issues.is_empty(), "{report:?}");
}

#[test]
fn an_upstream_unpack_typed_dict_makes_its_fields_shared() {
    // gdsfactory9 accepts `**kwargs: Unpack[PortKwargs]`; gdsfactory10 names the fields
    // explicitly instead of a bag, so they are
    // **shared**, not extras — the checker must read gdsfactory9's `Unpack[...]`.
    let gdsfactory = TempDir::new().unwrap();
    write(
        gdsfactory.path(),
        "m.py",
        "from typing import TypedDict, Unpack\n\nclass PortKwargs(TypedDict, total=False):\n    layer: int\n    port_type: str\n\ndef f(a, **kwargs: Unpack[PortKwargs]):\n    pass\n",
    );
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "m.py",
        "def f(a, layer=None, port_type=None):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(report.param_issues.is_empty(), "{report:?}");
}

#[test]
fn a_removed_or_reviewed_argument_is_classified() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "m.py", "def f(a, b, d):\n    pass\n");
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "m.py",
        "@mirrors(\"gdsfactory.m.f\", removed={\"b\": \"gdsfactory10 refuses it\"}, review=(\"d\",))\ndef f(a):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(report.param_issues.is_empty(), "{report:?}");
}

#[test]
fn a_stale_removed_or_reviewed_argument_is_reported() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "m.py", "def f(a):\n    pass\n");
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "m.py",
        "@mirrors(\"gdsfactory.m.f\", removed={\"b\": \"x\"}, review=(\"d\",))\ndef f(a):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    let names: Vec<&str> = report
        .param_issues
        .iter()
        .map(|issue| issue.name.as_str())
        .collect();
    assert!(names.contains(&"b"), "{report:?}");
    assert!(names.contains(&"d"), "{report:?}");
}

fn unclassified(report: &gdsf_mirror::Report) -> Vec<&str> {
    report
        .param_issues
        .iter()
        .map(|issue| issue.name.as_str())
        .collect()
}

#[test]
fn an_upstream_alias_accepts_its_targets_arguments() {
    let gdsfactory = TempDir::new().unwrap();
    write(
        gdsfactory.path(),
        "m.py",
        "from functools import partial\n\ndef f(a, b):\n    pass\n\ng = partial(f, b=1)\nh = CellAlias(f, a=2)\n",
    );
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "m.py",
        "@mirrors(\"gdsfactory.m.g\")\ndef g(a):\n    pass\n\n@mirrors(\"gdsfactory.m.h\", review=(\"b\",))\ndef h(a):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert_eq!(unclassified(&report), vec!["b"], "{report:?}");
    assert_eq!(report.param_issues[0].function, "g", "{report:?}");
}

#[test]
fn the_mirrors_path_follows_a_reexport() {
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "inner.py", "def f(a, b):\n    pass\n");
    write(gdsfactory.path(), "__init__.py", "from .inner import f\n");
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "_impl.py",
        "@mirrors(\"gdsfactory.f\")\ndef f(a):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert_eq!(unclassified(&report), vec!["b"], "{report:?}");
}

#[test]
fn kwargs_forwarding_accepts_the_callees_unfilled_arguments() {
    // `f` fills `g`'s first positional and `c` explicitly, so only `d` and `e`
    // reach `g` through `**kwargs`; a callee that is a parameter is not followed.
    let gdsfactory = TempDir::new().unwrap();
    write(
        gdsfactory.path(),
        "m.py",
        "def g(x, c, d, e):\n    pass\n\ndef f(a, router=None, **kwargs):\n    g(a, c=1, **kwargs)\n    router(**kwargs)\n",
    );
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "m.py",
        "@mirrors(\"gdsfactory.m.f\")\ndef f(a, router=None):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    let mut names = unclassified(&report);
    names.sort();
    assert_eq!(names, vec!["d", "e"], "{report:?}");
}

#[test]
fn typing_an_open_keyword_bag_does_not_add_runtime_parameters() {
    let reference = TempDir::new().unwrap();
    write(reference.path(), "m.py", "def f(a, **kwargs): pass\n");
    let sdk = TempDir::new().unwrap();
    for (params, expected) in [("a", 0), ("a, b", 1), ("b", 1)] {
        write(
            sdk.path(),
            "m.py",
            &format!("from typing import TypedDict, Unpack\nclass Opt(TypedDict):\n    x: int\ndef f({params}, **kwargs: Unpack[Opt]): pass\n"),
        );
        assert_eq!(
            check(reference.path(), sdk.path()).undecorated.len(),
            expected
        );
    }
}

#[test]
fn overload_kwargs_do_not_leak_into_the_runtime_signature() {
    let reference = TempDir::new().unwrap();
    write(reference.path(), "m.py", "def f(a): pass\n");
    let sdk = TempDir::new().unwrap();
    write(
        sdk.path(),
        "m.py",
        "from typing import overload\n@overload\ndef f(**legacy): ...\n@mirrors(\"gdsfactory.m.f\")\ndef f(a): pass\n",
    );
    assert!(check(reference.path(), sdk.path()).param_issues.is_empty());
}

#[test]
fn a_mirrored_gdsf_callable_with_kwargs_is_reported() {
    // No gdsfactory10 callable takes a `**kwargs` pass-through, even
    // when everything it forwards would be classified.
    let gdsfactory = TempDir::new().unwrap();
    write(gdsfactory.path(), "m.py", "def f(a, d):\n    pass\n");
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "m.py",
        "def g(x, d):\n    pass\n\n@mirrors(\"gdsfactory.m.f\", review=(\"d\",))\ndef f(a, **kwargs):\n    g(a, **kwargs)\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    let kinds: Vec<&str> = report.param_issues.iter().map(|issue| issue.kind).collect();
    assert_eq!(kinds, vec!["takes **kwargs"], "{report:?}");
}

#[test]
fn scaffold_stubs_a_name_nothing_binds() {
    let gdsfactory = TempDir::new().unwrap();
    write(
        gdsfactory.path(),
        "alpha.py",
        "def brand_new():\n    pass\n",
    );
    let gdsf = TempDir::new().unwrap();
    scaffold(gdsfactory.path(), gdsf.path());
    let body = fs::read_to_string(gdsf.path().join("alpha.py")).unwrap();
    assert!(body.contains("@stub"), "{body}");
}

#[test]
fn only_keyword_only_defaultless_extras_are_injected_parts() {
    // An implementation may carry parts the wrapper does not inject — but only
    // when they are keyword-only and take no default. A plain
    // extra parameter is still a `components/component_functions` mismatch.
    let gdsfactory = TempDir::new().unwrap();
    let gdsf = TempDir::new().unwrap();
    write(gdsf.path(), "components/__init__.py", "");
    write(gdsf.path(), "component_functions/__init__.py", "");
    write(gdsf.path(), "components/m.py", "def f(a):\n    pass\n");

    write(
        gdsf.path(),
        "component_functions/m.py",
        "def f(a, *, part):\n    pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(report.signature_issues.is_empty(), "{report:?}");

    for extra in [
        "def f(a, part):\n    pass\n",
        "def f(a, *, part=None):\n    pass\n",
    ] {
        write(gdsf.path(), "component_functions/m.py", extra);
        let report = check(gdsfactory.path(), gdsf.path());
        assert!(
            report
                .signature_issues
                .iter()
                .any(|issue| issue.kind == "components/component_functions mismatch"),
            "{extra}: {report:?}"
        );
    }
}

#[test]
fn review_dict_and_type_divergence_are_parsed_and_checked() {
    let gdsfactory = TempDir::new().unwrap();
    write(
        gdsfactory.path(),
        "demo.py",
        "def f(a, b, old=False):\n    pass\n",
    );
    let gdsf = TempDir::new().unwrap();
    write(
        gdsf.path(),
        "demo.py",
        "@mirrors(\n\
            \"gdsfactory.demo.f\",\n\
            review={\"old\": \"removed: unused in gdsf\"},\n\
            type_divergence={\"a\": \"Instance vs ComponentReference\", \"return\": \"list[Instance] vs Route\"},\n\
        )\n\
        def f(a, b):\n\
            pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(report.param_issues.is_empty(), "{report:?}");

    // A stale type_divergence naming a non-existent local param is flagged.
    write(
        gdsf.path(),
        "demo.py",
        "@mirrors(\n\
            \"gdsfactory.demo.f\",\n\
            review={\"old\": \"removed: unused\"},\n\
            type_divergence={\"ghost\": \"no such param\"},\n\
        )\n\
        def f(a, b):\n\
            pass\n",
    );
    let report = check(gdsfactory.path(), gdsf.path());
    assert!(
        report.param_issues.iter().any(|i| i.kind
            == "stale type_divergence (not a gdsfactory10 parameter)"
            && i.name == "ghost"),
        "{report:?}"
    );
}
