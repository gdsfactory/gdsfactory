//! Microns at the Python boundary, database units inside.

use gdsf_types::{UnitError, Units};

#[test]
fn the_default_grid_is_a_nanometre() {
    let units = Units::default();
    assert_eq!(units.dbu_per_um(), 1000.0);
    assert_eq!(units.um_to_dbu(0.5), Ok(500));
    assert_eq!(units.um_to_dbu(10.0), Ok(10_000));
    assert_eq!(units.um_to_dbu(-0.25), Ok(-250));
    // A decimal that binary floating point cannot hold exactly still lands on
    // its grid point.
    assert_eq!(units.um_to_dbu(0.3), Ok(300));
    assert_eq!(units.dbu_to_um(500), 0.5);
    assert_eq!(units.dbu_to_um(-250), -0.25);
}

#[test]
fn every_grid_value_round_trips() {
    let units = Units::default();
    for dbu in [-123_457, -1, 0, 1, 7, 999, 1001, 250_000, 2_000_000_000] {
        assert_eq!(units.um_to_dbu(units.dbu_to_um(dbu)), Ok(dbu as i32));
    }
}

#[test]
fn off_grid_values_snap_to_the_nearest_unit() {
    let units = Units::default();
    assert_eq!(units.um_to_dbu(0.5001), Ok(500));
    assert_eq!(units.um_to_dbu(0.5004), Ok(500));
    assert_eq!(units.um_to_dbu(0.5006), Ok(501));
    // Ties go away from zero.
    assert_eq!(units.um_to_dbu(0.0005), Ok(1));
    assert_eq!(units.um_to_dbu(-0.0005), Ok(-1));
}

#[test]
fn another_grid_follows_the_store_units() {
    // A 5 nm grid: 200 units per micron.
    let units = Units {
        db_in_user: 5e-3,
        db_in_meters: 5e-9,
    };
    assert_eq!(units.dbu_per_um(), 200.0);
    assert_eq!(units.um_to_dbu(0.5), Ok(100));
    assert_eq!(units.dbu_to_um(100), 0.5);
}

#[test]
fn a_length_with_no_grid_value_is_refused() {
    let units = Units::default();
    assert!(matches!(
        units.um_to_dbu(f64::NAN),
        Err(UnitError::NotFinite(_))
    ));
    assert!(matches!(
        units.um_to_dbu(f64::INFINITY),
        Err(UnitError::NotFinite(_))
    ));
    assert!(matches!(
        units.um_to_dbu(3.0e6),
        Err(UnitError::OutOfRange(_))
    ));
}
