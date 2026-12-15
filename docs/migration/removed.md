# Outright removed

These names are **not carried** by gdsfactory10 and have no replacement. They are the
parts of gdsfactory9 that belong to a different tool or to a model gdsfactory10 chose
not to have:

- **gdsfactory9's global state** — `config`, `CONF`, `PATH`, the paths and the
  plugin registry. gdsfactory10 has no process-global config; a project and its store
  own their paths and settings.
- **gdsfactory9's CLI, installers and watcher** — gdsfactory10 has its own command line
  (`gdsf`) and its app
  watches the project.
- **KLayout** — the DRC/LVS runners, `Region`, the `kdb` namespace, the
  technology installers and `KLayoutTechnology`. gdsfactory10 does not run KLayout;
  run DRC/LVS in KLayout itself.
- **The Python YAML stack** — the representers and the YAML/template importers.
  The Rust layer-stack crate owns the YAML; gdsfactory10's importer is the Rust
  `.pic.yml` path (`read.from_yaml`).

## The list

<!-- gen:removed:start -->

*Generated from [`mirror.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/mirror.toml) by `just docs-gen`; do not edit by hand.*

### gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself

| name | kind |
| --- | --- |
| `gdsfactory.generic_tech.klayout.drc.errors.errors` | - |
| `gdsfactory.generic_tech.klayout.drc.errors.layer` | - |
| `gdsfactory.generic_tech.klayout.drc.errors.nm` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.build_switches_string` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.check_drc_results` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.check_klayout_version` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.check_layout_path` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.generate_klayout_switches` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.get_rules_with_violations` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.get_run_top_cell_name` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.get_top_cell_names` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.main` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.run_check` | - |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.run_single_processor` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.build_switches_string` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.check_klayout_version` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.check_layout_type` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.check_lvs_results` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.generate_klayout_switches` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.get_run_top_cell_name` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.get_top_cell_names` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.main` | - |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.run_check` | - |
| `gdsfactory.generic_tech.klayout.python.kgdsfactory.shortcuts.set_shortcuts` | - |

### The `gdsf` command line for gdsfactory10 ships in a separate distribution

| name | kind |
| --- | --- |
| `gdsfactory.cli.Migration` | - |
| `gdsfactory.cli.app` | - |
| `gdsfactory.cli.diff` | - |
| `gdsfactory.cli.from_updk_command` | - |
| `gdsfactory.cli.gds_diff` | - |
| `gdsfactory.cli.install_git_diff` | - |
| `gdsfactory.cli.install_klayout_genericpdk` | - |
| `gdsfactory.cli.layermap_to_dataclass` | - |
| `gdsfactory.cli.merge_gds` | - |
| `gdsfactory.cli.show` | - |
| `gdsfactory.cli.version` | - |
| `gdsfactory.cli.watch` | - |
| `gdsfactory.cli.write_cells` | - |

### gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them

| name | kind |
| --- | --- |
| `gdsfactory.install.clone_or_update_repository` | - |
| `gdsfactory.install.convert_py_to_ipynb` | - |
| `gdsfactory.install.get_klayout_path` | - |
| `gdsfactory.install.home` | - |
| `gdsfactory.install.install_gdsdiff` | - |
| `gdsfactory.install.install_klayout_package` | - |
| `gdsfactory.install.install_klayout_technology` | - |
| `gdsfactory.install.py_files` | - |

### gdsfactory10 has no global path set; the project and store own their paths

| name | kind |
| --- | --- |
| `gdsfactory.PATH` | - |
| `gdsfactory.config.PATH` | - |
| `gdsfactory.config.PathType` | - |
| `gdsfactory.config.Paths` | - |
| `gdsfactory.config.diff_path` | - |
| `gdsfactory.config.sparameters_path` | - |
| `gdsfactory.gpdk.PATH` | - |

### gdsfactory10 does not carry Python YAML; the Rust layer-stack crate owns the YAML

| name | kind |
| --- | --- |
| `gdsfactory.technology.yaml_utils.TechnologyDumper` | - |
| `gdsfactory.technology.yaml_utils.add_color_yaml_representer` | - |
| `gdsfactory.technology.yaml_utils.add_multiline_str_yaml_representer` | - |
| `gdsfactory.technology.yaml_utils.add_tuple_yaml_representer` | - |

### YAML templates need PyYAML/jinja2, which gdsfactory10 does not carry; use the Rust `.pic.yml` importer

| name | kind |
| --- | --- |
| `gdsfactory.read.cell_from_yaml_template` | - |
| `gdsfactory.read.from_yaml_template.cell_from_yaml_template` | - |
| `gdsfactory.read.from_yaml_template.yaml_cell` | - |

### a host application watches the project; gdsfactory9's script watcher is not mirrored

| name | kind |
| --- | --- |
| `gdsfactory.watch.FileWatcher` | - |
| `gdsfactory.watch.show` | - |
| `gdsfactory.watch.watch` | - |

### gdsfactory10 has no plugin registry; import a package to read its version

| name | kind |
| --- | --- |
| `gdsfactory.config.plugins` | - |
| `gdsfactory.config.print_version_plugins` | - |
| `gdsfactory.config.print_version_plugins_raw` | - |

### gdsfactory10 does not expose the process home directory

| name | kind |
| --- | --- |
| `gdsfactory.config.home` | - |
| `gdsfactory.config.home_path` | - |

### gdsfactory10's importer is the Rust `.pic.yml` path (gdsfactory.read.from_yaml); the uPDK (OpenEPDA) importer is not carried

| name | kind |
| --- | --- |
| `gdsfactory.read.from_updk`<br><small>`gdsfactory.read.from_updk.from_updk`</small> | - |

### gdsfactory10's placed reference is `Instance`; the old ComponentReference name is not carried

| name | kind |
| --- | --- |
| `gdsfactory.ComponentReference` | - |
| `gdsfactory.component.ComponentReference` | - |

### YAML-to-code generation needs PyYAML, which gdsfactory10 does not carry

| name | kind |
| --- | --- |
| `gdsfactory.read.from_yaml_gen.from_yaml_to_code` | - |

### gdsfactory10 does not configure rich output; it does not depend on rich

| name | kind |
| --- | --- |
| `gdsfactory.config.rich_output` | - |

### gdsfactory10 does not depend on klayout; there is no KLayoutTechnology

| name | kind |
| --- | --- |
| `gdsfactory.technology.klayout_tech.KLayoutTechnology` | - |

### gdsfactory10 does not depend on klayout; there is no Region type

| name | kind |
| --- | --- |
| `gdsfactory.Region` | - |

### gdsfactory10 does not depend on klayout; there is no kdb namespace

| name | kind |
| --- | --- |
| `gdsfactory.functions.kdb` | - |

### gdsfactory10 does not expose its install path

| name | kind |
| --- | --- |
| `gdsfactory.config.module_path` | - |

### gdsfactory10 does not expose its source path

| name | kind |
| --- | --- |
| `gdsfactory.config.repo_path` | - |

### gdsfactory10 does not expose the process working directory; paths are project-relative

| name | kind |
| --- | --- |
| `gdsfactory.config.cwd` | - |

### gdsfactory10 has no fixed temp directory; the store chooses its own

| name | kind |
| --- | --- |
| `gdsfactory.config.GDSDIR_TEMP` | - |

### gdsfactory10 has no global config; open a store with gdsfactory.open_store / gdsfactory.build and keep settings with the project

| name | kind |
| --- | --- |
| `gdsfactory.config.Config` | - |

### gdsfactory10 has no global log file; it logs through the host application

| name | kind |
| --- | --- |
| `gdsfactory.config.logpath` | - |

### gdsfactory10 has no kfactory cell; imported GDS comes back as gdsfactory10 components

| name | kind |
| --- | --- |
| `gdsfactory.read.import_gds.kcell_to_component` | - |

### gdsfactory10's diff tooling owns GDS comparison; gdsfactory9's git diff driver is not mirrored

| name | kind |
| --- | --- |
| `gdsfactory.difftest_git.gdsdiff_git` | - |

### gdsfactory10's ports are read-only and carry their own orientation

| name | kind |
| --- | --- |
| `gdsfactory.config.valid_port_orientations` | - |

### it was `gdsfactory.cell` under another name; decorate with `@gf.cell`

| name | kind |
| --- | --- |
| `gdsfactory.symbols.symbol` | - |

### the `.pic.yml` importer is Rust (gdsfactory.read.from_yaml); the Python placement helper is obsolete

| name | kind |
| --- | --- |
| `gdsfactory.read.from_yaml.place` | - |

<!-- gen:removed:end -->
