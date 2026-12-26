//! The grid contract is stated in DBU, independent of any working scale.
use gdsf_types::{
    boolean::{
        combine, combine_polygons, combine_unsettled, fix_spacing, union_polygons, union_rings, Op,
        Ring,
    },
    Contours,
};

fn polygon(r: &Ring) -> Contours {
    Contours::from(
        r.iter()
            .chain(&r[..1])
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
    )
}

#[test]
fn grid_intersections_translate_even_across_zero() {
    let a = vec![vec![[0, 0], [100, 0], [100, 100]]];
    let b = vec![vec![[0, 51], [51, 0], [110, 0], [110, 110], [0, 110]]];
    for (x, y) in [
        (-200, 0),
        (0, -200),
        (1, 1),
        (-2_147_483_648, 2_147_483_500),
    ] {
        let shift = |rings: &[Ring]| -> Vec<Ring> {
            rings
                .iter()
                .map(|r| r.iter().map(|[u, v]| [u + x, v + y]).collect())
                .collect()
        };
        for op in [Op::And, Op::Or, Op::Not, Op::Xor] {
            let actual = combine(&shift(&a), &shift(&b), op);
            assert_eq!(actual, shift(&combine(&a, &b, op)));
            let native = combine_polygons(&[polygon(&shift(&a)[0])], &[polygon(&shift(&b)[0])], op);
            assert_eq!(native, actual.iter().map(polygon).collect::<Vec<_>>());
        }
        let both = [a[0].clone(), b[0].clone()];
        let merged = union_rings(&shift(&both));
        assert_eq!(merged, shift(&union_rings(&both)));
        let input: Vec<_> = shift(&both).iter().map(polygon).collect();
        assert_eq!(
            union_polygons(&input, false),
            merged.iter().map(polygon).collect::<Vec<_>>()
        );
    }
    assert!(combine(&a, &b, Op::And)[0].contains(&[25, 25]));
}

#[test]
fn opposite_lobes_of_independent_walks_do_not_cancel() {
    // Each bow tie has zero signed area, but two filled lobes. They are
    // independent operands, not a pair of contours of a single polygon.
    let a = vec![[0, 0], [10, 10], [0, 10], [10, 0]];
    let b = a.iter().rev().copied().collect();
    let merged = union_rings(&[a, b]);
    assert_eq!(
        merged
            .iter()
            .map(|r| polygon(r).twice_area().abs())
            .sum::<i128>(),
        100
    );
}

#[test]
fn snapped_sliver_does_not_emit_a_two_vertex_boundary() {
    // The tip of the cut is (0,1/3); on the grid the triangle has
    // become an out-and-back edge, not a legal GDS boundary.
    let a = vec![vec![[0, 0], [1, 0], [-2, 1]]];
    let b = vec![vec![[0, -1], [2, -1], [2, 2], [0, 2]]];
    assert!(combine(&a, &b, Op::And).is_empty());
    assert!(combine_polygons(&[polygon(&a[0])], &[polygon(&b[0])], Op::And).is_empty());
}

#[test]
fn full_span_diagonals_and_one_dbu_edges() {
    let (l, h) = (i32::MIN, i32::MAX);
    let a = vec![vec![[l, l], [h, l], [h, h]]];
    let b = vec![vec![[l, h], [l, l], [h, l]]];
    let cut = combine(&a, &b, Op::And);
    assert_eq!(cut.len(), 1);
    assert!(cut[0].contains(&[-1, -1]));
    let bars = [
        vec![[l, l], [l + 1, l], [l + 1, h], [l, h]],
        vec![[h - 1, l], [h, l], [h, h], [h - 1, h]],
    ];
    let both = union_rings(&bars);
    assert_eq!(both.len(), 2);
    for bar in both {
        assert_eq!(polygon(&bar).twice_area().abs(), 2 * i128::from(u32::MAX));
    }
}

#[test]
fn intersections_are_not_snapped_to_nearby_input_vertices() {
    // The exact upper corner (87/25,186/25) snaps to (3,7), not (3,8).
    let a = vec![vec![[5, 12], [1, 0], [7, 9]]];
    let b = vec![vec![[3, 8], [1, 8], [9, 1]]];
    let cut = combine(&a, &b, Op::And);
    assert_eq!(cut.len(), 1);
    assert_eq!(polygon(&cut[0]).twice_area().abs(), 4);
    assert!(cut[0].contains(&[3, 7]));
}

#[test]
fn nearly_half_is_not_a_tie() {
    // x = 1/2 + 1/(2(n²-1)). Even 31 fractional bits can lose the
    // distinction between this intersection and an exact half.
    let n = 50_000;
    for dx in [0, -1_000_000_000, 2_000_000_000] {
        let a = vec![vec![[dx, 0], [dx + n, 0], [dx + n, n], [dx + 1, n]]];
        let b = vec![vec![
            [dx, -1],
            [dx + n, -1],
            [dx + n, n / 2 + 1],
            [dx, n / 2],
        ]];
        assert!(combine(&a, &b, Op::And)[0].contains(&[dx + 1, n / 2]));
    }
    for run in [1001, 1_000_001, 536_870_913] {
        let a = vec![vec![[0, 0], [run, 0], [run, 21], [0, 20]]];
        for j in [run / 2, run / 2 + 1] {
            let b = vec![vec![[-1, -1], [j, -1], [j, 22], [-1, 22]]];
            let expected = if j > run / 2 { 21 } else { 20 };
            assert!(combine(&a, &b, Op::And)[0].contains(&[j, expected]));
        }
    }
}

#[test]
fn exact_closure_is_not_decided_by_rounded_endpoints() {
    let ring = vec![[0.1, 0.1], [0.4, 0.1], [0.2, 0.4]];
    let g = Contours::checked(vec![ring]).unwrap();
    let merged = union_polygons([&g], true);
    let points: Vec<_> = merged[0].exterior().coordinates().collect();
    assert_eq!(points.len(), 4);
    assert_eq!(points.first(), points.last());
    assert_eq!(merged[0].transform(|p| p.map(|x| x * 10.)).twice_area(), 9);
}

#[test]
fn validate_unrounded_contours_before_grid_projection() {
    let shell = vec![[0., 0.], [10., 0.], [10., 10.], [0., 10.]];
    let h = vec![[1., 1.], [2., 1.], [2., 2.], [1., 2.]];
    for invalid in [
        vec![[2., 2.], [3., 2.], [3., 3.]],
        vec![[2., 1.], [3., 1.], [2., 2.]],
        vec![[3., 3.], [5., 5.], [5., 3.], [4., 5.]],
        vec![[3., 3.], [4., 3.], [3.5, 3.], [4., 4.]],
        vec![[3., 3.], [5., 3.], [5., 5.], [3., 3.], [4., 6.]],
        vec![[0., 1.], [0.1, 2.], [0.1, 3.]],
    ] {
        assert!(Contours::checked(vec![shell.clone(), h.clone(), invalid]).is_err());
    }
    let p = Contours::checked(vec![shell, h, vec![[0.1, 3.], [1., 4.], [1., 5.]]]).unwrap();
    assert_eq!(p.hole_count(), 2);
    assert!(p.has_exact());
}

fn is_simple(r: &Ring) -> bool {
    Contours::checked(vec![r.iter().map(|p| p.map(f64::from)).collect()]).is_ok()
}

#[test]
fn rounding_a_nearly_collinear_cut_does_not_cross_the_outline() {
    let cases = [
        (
            Op::Xor,
            vec![[6401, 5592], [5592, 6401], [5300, 6646]],
            vec![[5633, 6364], [5499, 6481], [5361, 6595], [5222, 6706]],
        ),
        (
            Op::Not,
            vec![[2555, 4587], [2448, 4644], [2340, 4700]],
            vec![[2498, 4618], [2388, 4675], [-2071, 4824]],
        ),
        (
            Op::Not,
            vec![[-2512, 8120], [-472, 6483], [-338, 6491], [-203, 6497]],
            vec![
                [-2957, 7971],
                [-572, 6475],
                [-457, 6484],
                [-341, 6491],
                [-226, 6496],
                [2162, 6130],
            ],
        ),
    ];
    for (op, a, b) in cases {
        let result = combine(&[a], &[b], op);
        assert!(!result.is_empty());
        for ring in &result {
            assert!(is_simple(ring), "{op:?} wrote a crossing outline {ring:?}");
        }
    }
}

fn is_valid_contours(g: &Contours) -> bool {
    let rings: Vec<Vec<[f64; 2]>> = g
        .contours()
        .map(|r| {
            let pts = r.points();
            let open = if pts.len() > 1 && pts.first() == pts.last() {
                &pts[..pts.len() - 1]
            } else {
                pts
            };
            open.iter().map(|p| p.map(f64::from)).collect()
        })
        .collect();
    Contours::checked(rings).is_ok()
}

#[test]
fn retracing_three_point_cut_is_empty_immediately() {
    let a = vec![[0, 0], [1, 0], [10, 1]];
    let b = vec![[-1, -1], [2, -1], [2, 2], [-1, 2]];
    assert!(combine(&[a.clone()], &[b.clone()], Op::And).is_empty());
    assert!(combine_polygons(&[polygon(&a)], &[polygon(&b)], Op::And).is_empty());
}

#[test]
fn zero_signed_area_bow_tie_keeps_its_material_as_simple_outlines() {
    // Intersecting `a` with `b1 | b2` creates a simple CCW quad on the fine
    // grid whose two interior cuts (1000/191, 90/191) and (989/188, 98/188)
    // snap to (5, 0) and (5, 1), producing the zero-signed-area bow tie
    // [(0, 0), (5, 0), (5, 1), (10, 1)] with two real material lobes.
    let a = vec![[0, 0], [100, 9], [10, 1]];
    let b1 = vec![[-10, -2], [4, -2], [6, 2], [-10, 2]];
    let b2 = vec![[-89, -9], [10, 1], [10, 10], [-89, 10]];

    let unsettled = combine_unsettled(&[polygon(&a)], &[polygon(&b1), polygon(&b2)], Op::And);
    assert_eq!(unsettled.len(), 1);
    assert_eq!(unsettled[0].exterior().twice_area(), 0);

    let settled = combine_polygons(&[polygon(&a)], &[polygon(&b1), polygon(&b2)], Op::And);
    assert!(!settled.is_empty());
    assert!(settled.iter().map(Contours::twice_area).sum::<i128>() > 0);
    for shape in &settled {
        assert!(is_valid_contours(shape), "non-simple shape {shape:?}");
    }

    let rings = combine(&[a], &[b1, b2], Op::And);
    assert!(!rings.is_empty());
    for ring in &rings {
        assert!(is_simple(ring), "non-simple ring {ring:?}");
    }
}

#[test]
fn settling_a_crossing_shape_preserves_unrelated_material() {
    let crossing_a = vec![[6401, 5592], [5592, 6401], [5300, 6646]];
    let crossing_b = vec![[5633, 6364], [5499, 6481], [5361, 6595], [5222, 6706]];
    let unrelated = vec![
        [100, 100],
        [140, 100],
        [140, 120],
        [120, 120],
        [120, 150],
        [100, 150],
    ];
    let retracing = vec![[0, 0], [1, 0], [10, 1]];
    let box_cut = vec![[-1, -1], [2, -1], [2, 2], [-1, 2]];
    let expected_unrelated = combine_polygons(&[polygon(&unrelated)], &[], Op::Or);
    assert_eq!(expected_unrelated.len(), 1);

    // Unrelated material alongside a shape that triggers `settle`.
    let xor = combine_polygons(
        &[polygon(&crossing_a), polygon(&unrelated)],
        &[polygon(&crossing_b)],
        Op::Xor,
    );
    assert!(xor.iter().all(is_valid_contours));
    assert!(
        xor.contains(&expected_unrelated[0]),
        "unrelated polygon was altered: {xor:?}"
    );

    // Unrelated material alongside a retracing sliver that disappears.
    let and = combine_polygons(
        &[polygon(&retracing), polygon(&unrelated)],
        &[polygon(&box_cut), polygon(&unrelated)],
        Op::And,
    );
    assert_eq!(and, expected_unrelated);
}

#[test]
fn narrow_triangular_hole_winding_reversal_stays_visible_until_spacing_repair() {
    // The union of these three polygons leaves the narrow CW triangular hole
    // [(0, 0), (8/3, 1/3), (10, 1)] (twice_area = -2/3). Snapping moves
    // (8/3, 1/3) to (3, 0), reversing the hole's winding to CCW (+3) on the
    // grid. It must remain a visible gap until spacing repair closes it.
    let bottom = polygon(&vec![[-5, -5], [15, -5], [15, 2], [10, 1], [0, 0], [-5, 2]]);
    let top_left = polygon(&vec![[-5, 0], [0, 0], [8, 1], [8, 6], [-5, 6]]);
    let top_right = polygon(&vec![[-1, 0], [10, 1], [15, 1], [15, 6], [-1, 6]]);
    let polys = [bottom, top_left, top_right];

    let merged = union_polygons(&polys, false);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].hole_count(), 1, "gap disappeared before repair");
    assert!(
        merged[0].holes().next().unwrap().twice_area() < 0,
        "hole must keep CW orientation"
    );
    assert!(is_valid_contours(&merged[0]));
    assert_eq!(merged[0].twice_area(), 440 - 3);

    // Repairing the unmerged input closes the reversed-winding hole on the
    // first call, and a second repair leaves the result unchanged.
    let repaired = fix_spacing(&polys, 2.0).unwrap();
    assert_eq!(repaired.len(), 1);
    assert_eq!(repaired[0].hole_count(), 0);
    assert_eq!(repaired[0].twice_area(), 440);
    assert_eq!(fix_spacing(&repaired, 2.0).unwrap(), repaired);

    // Repairing the already-merged polygon behaves identically.
    let repaired_merged = fix_spacing(&merged, 2.0).unwrap();
    assert_eq!(repaired_merged.len(), 1);
    assert_eq!(repaired_merged[0].hole_count(), 0);
    assert_eq!(repaired_merged[0].twice_area(), 440);
    assert_eq!(fix_spacing(&repaired_merged, 2.0).unwrap(), repaired_merged);

    // Even when `settle` runs on the same polygon because of an exterior
    // crossing cut, the reversed-winding hole must stay open until repair.
    let shift = |ring: &[[i32; 2]]| -> Contours {
        polygon(&ring.iter().map(|&[x, y]| [x + 2450, y + 4550]).collect())
    };
    let plate = vec![polygon(&vec![
        [2340, 4500],
        [2555, 4500],
        [2555, 4587],
        [2448, 4644],
        [2340, 4700],
    ])];
    let hole_frame = vec![
        shift(&[[-5, -5], [15, -5], [15, 2], [10, 1], [0, 0], [-5, 2]]),
        shift(&[[-5, 0], [0, 0], [8, 1], [8, 6], [-5, 6]]),
        shift(&[[-1, 0], [10, 1], [15, 1], [15, 6], [-1, 6]]),
    ];
    // Punch a box out of `plate` and fill it with `hole_frame`, leaving only
    // the narrow triangular hole while keeping the nearly collinear top edge.
    let window = shift(&[[-5, -5], [15, -5], [15, 6], [-5, 6]]);
    let mut with_hole = combine_polygons(&plate, &[window], Op::Not);
    with_hole.extend(hole_frame);
    let cutter = polygon(&vec![[2498, 4618], [2388, 4675], [-2071, 4824]]);

    let unsettled = combine_unsettled(&with_hole, &[cutter.clone()], Op::Not);
    assert!(
        unsettled.iter().any(|g| !is_valid_contours(g)),
        "expected the top cut to require settling"
    );

    let settled = combine_polygons(&with_hole, &[cutter], Op::Not);
    assert!(settled.iter().all(is_valid_contours));
    let holed: Vec<_> = settled.iter().filter(|g| g.hole_count() > 0).collect();
    assert_eq!(holed.len(), 1, "settle swallowed the reversed-winding hole");
    assert_eq!(holed[0].hole_count(), 1);

    let closed = fix_spacing(&settled, 2.0).unwrap();
    assert!(closed.iter().all(|g| g.hole_count() == 0));
    assert_eq!(fix_spacing(&closed, 2.0).unwrap(), closed);
}
