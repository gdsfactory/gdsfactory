//! A static bounding-box index for "which boxes touch this box" queries.

use super::Bbox;

const FANOUT: usize = 8;

/// A packed R-tree over a fixed list of boxes, built once and queried many
/// times. Items are ordered by Sort-Tile-Recursive packing, so construction is
/// O(n log n) and a query visits O(log n + k) nodes for well-spread boxes.
/// Empty boxes are never reported.
pub(crate) struct BoxTree {
    /// Item boxes in packed order, with the caller's id for each.
    items: Vec<(Bbox, u32)>,
    /// `levels[0]` holds one box per `FANOUT` consecutive items, `levels[1]`
    /// one per `FANOUT` entries of `levels[0]`, up to a single root entry.
    levels: Vec<Vec<Bbox>>,
}

impl BoxTree {
    /// Indexes `boxes`; ids are positions in the input.
    pub(crate) fn new(boxes: impl IntoIterator<Item = Bbox>) -> Self {
        let mut items: Vec<(Bbox, u32)> = boxes
            .into_iter()
            .enumerate()
            .filter(|(_, bbox)| !bbox.is_empty())
            .map(|(id, bbox)| {
                let id = u32::try_from(id).expect("more than u32::MAX boxes in one index");
                (bbox, id)
            })
            .collect();
        let center_x = |bbox: &Bbox| i128::from(bbox.min.x) + i128::from(bbox.max.x);
        let center_y = |bbox: &Bbox| i128::from(bbox.min.y) + i128::from(bbox.max.y);
        items.sort_unstable_by_key(|(bbox, id)| (center_x(bbox), *id));
        let leaves = items.len().div_ceil(FANOUT).max(1);
        let slabs = (leaves as f64).sqrt().ceil() as usize;
        let slab_len = (leaves.div_ceil(slabs) * FANOUT).max(1);
        for slab in items.chunks_mut(slab_len) {
            slab.sort_unstable_by_key(|(bbox, id)| (center_y(bbox), *id));
        }

        let mut levels: Vec<Vec<Bbox>> = Vec::new();
        let mut current: Vec<Bbox> = items.iter().map(|(bbox, _)| *bbox).collect();
        while current.len() > 1 {
            current = current
                .chunks(FANOUT)
                .map(|group| group.iter().fold(Bbox::EMPTY, |acc, bbox| acc.union(*bbox)))
                .collect();
            levels.push(current.clone());
        }
        Self { items, levels }
    }

    /// Calls `visit` with the id of every indexed box that shares a point
    /// with `query` (boundaries count), in no particular order.
    pub(crate) fn query(&self, query: Bbox, mut visit: impl FnMut(u32)) {
        self.query_while(query, |id| {
            visit(id);
            false
        });
    }

    /// Calls `visit` until it returns true, then stops. Returns whether a
    /// visit asked to stop.
    pub(crate) fn query_while(&self, query: Bbox, mut visit: impl FnMut(u32) -> bool) -> bool {
        !self.items.is_empty()
            && !query.is_empty()
            && self.descend(self.levels.len(), 0, &query, &mut visit)
    }

    /// Whether any indexed box shares a point with `query`.
    pub(crate) fn any_overlap(&self, query: Bbox) -> bool {
        self.query_while(query, |_| true)
    }

    /// Visits node `index` of `level`, where level 0 is the item list.
    /// Returns whether a visit asked to stop.
    fn descend(
        &self,
        level: usize,
        index: usize,
        query: &Bbox,
        visit: &mut impl FnMut(u32) -> bool,
    ) -> bool {
        if level == 0 {
            let (bbox, id) = &self.items[index];
            return bbox.overlaps(query) && visit(*id);
        }
        let nodes = &self.levels[level - 1];
        if !nodes[index].overlaps(query) {
            return false;
        }
        let child_count = if level == 1 {
            self.items.len()
        } else {
            self.levels[level - 2].len()
        };
        for child in index * FANOUT..((index + 1) * FANOUT).min(child_count) {
            if self.descend(level - 1, child, query, visit) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Scalar, Vec2};

    fn boxed(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Bbox {
        Bbox {
            min: Vec2::new(x0, y0),
            max: Vec2::new(x1, y1),
        }
    }

    #[test]
    fn queries_match_a_linear_scan() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |modulus: i32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % modulus as u64) as Scalar
        };
        for count in [0, 1, 2, 7, 8, 9, 63, 64, 65, 500] {
            let boxes: Vec<Bbox> = (0..count)
                .map(|_| {
                    let (x, y) = (next(200), next(200));
                    boxed(x, y, x + next(30), y + next(30))
                })
                .collect();
            let tree = BoxTree::new(boxes.iter().copied());
            for _ in 0..50 {
                let (x, y) = (next(220), next(220));
                let query = boxed(x, y, x + next(40), y + next(40));
                let mut found = Vec::new();
                tree.query(query, |id| found.push(id));
                found.sort_unstable();
                let expected: Vec<u32> = (0..count)
                    .filter(|&i| boxes[i].overlaps(&query))
                    .map(|i| i as u32)
                    .collect();
                assert_eq!(found, expected);
            }
        }
    }

    #[test]
    fn empty_boxes_are_skipped() {
        let tree = BoxTree::new([Bbox::EMPTY, boxed(0, 0, 1, 1)]);
        let mut found = Vec::new();
        tree.query(boxed(-5, -5, 5, 5), |id| found.push(id));
        assert_eq!(found, vec![1]);
    }
}
