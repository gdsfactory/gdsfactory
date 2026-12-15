//! A uniform-grid spatial index over cell bounding boxes.
//!
//! Built from the store's per-cell bounding boxes, it answers "which cells
//! overlap this region" without scanning everything. Most entries are bucketed
//! into every tile their box touches. Boxes spanning more tiles than a cap are
//! kept in a small `oversized` list instead, so the grid stays bounded; every
//! query also tests that list, so results remain complete.

use std::collections::{HashMap, HashSet};

use gdsf_types::{geometry, Bbox};

const TARGET_TILES_PER_AXIS: i64 = 32;
const MAX_TILES_PER_ENTRY: i64 = 256;

/// A grid index over named cells.
pub struct SpatialIndex {
    entries: Vec<(String, Bbox)>,
    origin: [i64; 2],
    tile: i64,
    grid: HashMap<(i64, i64), Vec<usize>>,
    /// Boxes too large to bucket, always tested by [`SpatialIndex::query_region`].
    oversized: Vec<usize>,
}

impl SpatialIndex {
    /// Builds an index from `(name, bbox)` pairs.
    #[must_use]
    pub fn build(entries: Vec<(String, Bbox)>) -> Self {
        let mut overall = Bbox::EMPTY;
        for (_, bbox) in &entries {
            overall = overall.union(*bbox);
        }

        let tile = if overall.is_empty() {
            1
        } else {
            (i64::from(overall.width().max(overall.height())) / TARGET_TILES_PER_AXIS).max(1)
        };
        let origin = if overall.is_empty() {
            [0, 0]
        } else {
            [i64::from(overall.min[0]), i64::from(overall.min[1])]
        };

        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let mut oversized = Vec::new();
        for (index, (_, bbox)) in entries.iter().enumerate() {
            if bbox.is_empty() {
                continue;
            }
            let low = tile_of(bbox.min, origin, tile);
            let high = tile_of(bbox.max, origin, tile);
            if (high.0 - low.0 + 1) * (high.1 - low.1 + 1) > MAX_TILES_PER_ENTRY {
                // Too many tiles to bucket cheaply. Keep it aside and test it
                // on every query so it is never missed.
                oversized.push(index);
            } else {
                for tx in low.0..=high.0 {
                    for ty in low.1..=high.1 {
                        grid.entry((tx, ty)).or_default().push(index);
                    }
                }
            }
        }

        SpatialIndex {
            entries,
            origin,
            tile,
            grid,
            oversized,
        }
    }

    /// Names of cells whose bounding box overlaps `region`.
    #[must_use]
    pub fn query_region(&self, region: Bbox) -> Vec<&str> {
        if region.is_empty() || self.entries.is_empty() {
            return Vec::new();
        }
        let low = tile_of(region.min, self.origin, self.tile);
        let high = tile_of(region.max, self.origin, self.tile);
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for tx in low.0..=high.0 {
            for ty in low.1..=high.1 {
                let Some(bucket) = self.grid.get(&(tx, ty)) else {
                    continue;
                };
                for &index in bucket {
                    if seen.insert(index) {
                        let (name, bbox) = &self.entries[index];
                        if geometry::bboxes_overlap(*bbox, region) {
                            out.push(name.as_str());
                        }
                    }
                }
            }
        }
        // Boxes too large to bucket are checked directly so they cannot be
        // missed when the region does not touch their (few) grid tiles.
        for &index in &self.oversized {
            if seen.insert(index) {
                let (name, bbox) = &self.entries[index];
                if geometry::bboxes_overlap(*bbox, region) {
                    out.push(name.as_str());
                }
            }
        }
        out
    }

    /// Number of indexed cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

fn tile_of(point: [i32; 2], origin: [i64; 2], tile: i64) -> (i64, i64) {
    (
        (i64::from(point[0]) - origin[0]).div_euclid(tile),
        (i64::from(point[1]) - origin[1]).div_euclid(tile),
    )
}
