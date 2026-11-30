//! Undo and redo. Each finished brush stroke becomes one `Edit` on a stack.

use std::collections::HashMap;

use super::sculpt::VertexRect;
use crate::terrain::heightmap::Heightmap;
use crate::terrain::layers::ChunkLayers;
use crate::terrain::tile::TerrainTile;

/// What an edit (or its undo) changed, so the renderer knows what to upload.
#[derive(Debug, Default, PartialEq)]
pub struct Changed {
    pub heights: Option<VertexRect>,
    pub layers: Vec<(usize, usize)>,
}

impl Changed {
    pub fn is_empty(&self) -> bool {
        self.heights.is_none() && self.layers.is_empty()
    }
}

/// Something that can be undone and redone.
pub trait Edit {
    fn undo(&self, tile: &mut TerrainTile) -> Changed;
    fn redo(&self, tile: &mut TerrainTile) -> Changed;
    fn name(&self) -> &'static str;
}

/// A sculpt stroke: the heights in a rectangle, before and after.
pub struct HeightEdit {
    rect: VertexRect,
    before: Vec<f32>,
    after: Vec<f32>,
}

impl HeightEdit {
    /// `before` is the whole heightmap at the start of the stroke; `now` is the tile at the end.
    pub fn new(rect: VertexRect, before: &Heightmap, now: &Heightmap) -> Self {
        Self {
            rect,
            before: copy_rect(before, rect),
            after: copy_rect(now, rect),
        }
    }

    fn write(&self, tile: &mut TerrainTile, values: &[f32]) -> Changed {
        let mut values = values.iter();
        for z in self.rect.z0..=self.rect.z1 {
            for x in self.rect.x0..=self.rect.x1 {
                tile.heights.set(x, z, *values.next().unwrap());
            }
        }
        Changed {
            heights: Some(self.rect),
            layers: Vec::new(),
        }
    }
}

fn copy_rect(map: &Heightmap, r: VertexRect) -> Vec<f32> {
    let mut out = Vec::with_capacity((r.x1 - r.x0 + 1) * (r.z1 - r.z0 + 1));
    for z in r.z0..=r.z1 {
        for x in r.x0..=r.x1 {
            out.push(map.get(x as isize, z as isize));
        }
    }
    out
}

impl Edit for HeightEdit {
    fn undo(&self, tile: &mut TerrainTile) -> Changed {
        self.write(tile, &self.before)
    }
    fn redo(&self, tile: &mut TerrainTile) -> Changed {
        self.write(tile, &self.after)
    }
    fn name(&self) -> &'static str {
        "sculpt"
    }
}

/// A paint stroke: the layers of each touched chunk, before and after.
pub struct PaintEdit {
    chunks: Vec<(usize, ChunkLayers, ChunkLayers)>,
}

impl PaintEdit {
    pub fn new(before: HashMap<usize, ChunkLayers>, tile: &TerrainTile) -> Self {
        let chunks = before
            .into_iter()
            .map(|(index, old)| (index, old, tile.layers[index].clone()))
            .collect();
        Self { chunks }
    }

    fn write(&self, tile: &mut TerrainTile, use_after: bool) -> Changed {
        let mut changed = Changed::default();
        for (index, before, after) in &self.chunks {
            tile.layers[*index] = if use_after {
                after.clone()
            } else {
                before.clone()
            };
            changed.layers.push(TerrainTile::chunk_coords(*index));
        }
        changed
    }
}

impl Edit for PaintEdit {
    fn undo(&self, tile: &mut TerrainTile) -> Changed {
        self.write(tile, false)
    }
    fn redo(&self, tile: &mut TerrainTile) -> Changed {
        self.write(tile, true)
    }
    fn name(&self) -> &'static str {
        "paint"
    }
}

/// Two stacks: edits that can be undone, and undone edits that can be redone.
#[derive(Default)]
pub struct UndoStack {
    done: Vec<Box<dyn Edit>>,
    undone: Vec<Box<dyn Edit>>,
}

impl UndoStack {
    /// Record a finished edit. A new edit clears the redo stack.
    pub fn push(&mut self, edit: Box<dyn Edit>) {
        self.done.push(edit);
        self.undone.clear();
    }

    pub fn undo(&mut self, tile: &mut TerrainTile) -> Option<Changed> {
        let edit = self.done.pop()?;
        let changed = edit.undo(tile);
        self.undone.push(edit);
        Some(changed)
    }

    pub fn redo(&mut self, tile: &mut TerrainTile) -> Option<Changed> {
        let edit = self.undone.pop()?;
        let changed = edit.redo(tile);
        self.done.push(edit);
        Some(changed)
    }

    pub fn can_undo(&self) -> Option<&'static str> {
        self.done.last().map(|e| e.name())
    }

    pub fn can_redo(&self) -> Option<&'static str> {
        self.undone.last().map(|e| e.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_and_redo_a_height_edit() {
        let mut tile = TerrainTile::flat();
        let before = tile.heights.clone();
        tile.heights.set(5, 6, 3.0);
        let rect = VertexRect {
            x0: 4,
            z0: 4,
            x1: 7,
            z1: 7,
        };

        let mut stack = UndoStack::default();
        stack.push(Box::new(HeightEdit::new(rect, &before, &tile.heights)));
        assert_eq!(stack.can_undo(), Some("sculpt"));

        let changed = stack.undo(&mut tile).unwrap();
        assert_eq!(changed.heights, Some(rect));
        assert_eq!(tile.heights.get(5, 6), 0.0);

        stack.redo(&mut tile).unwrap();
        assert_eq!(tile.heights.get(5, 6), 3.0);
        assert!(stack.redo(&mut tile).is_none(), "nothing left to redo");
    }

    #[test]
    fn a_new_edit_clears_redo() {
        let mut tile = TerrainTile::flat();
        let rect = VertexRect {
            x0: 0,
            z0: 0,
            x1: 1,
            z1: 1,
        };
        let flat = tile.heights.clone();
        let mut stack = UndoStack::default();
        stack.push(Box::new(HeightEdit::new(rect, &flat, &flat)));
        stack.undo(&mut tile);
        assert!(stack.can_redo().is_some());
        stack.push(Box::new(HeightEdit::new(rect, &flat, &flat)));
        assert!(stack.can_redo().is_none());
    }

    #[test]
    fn undo_a_paint_edit() {
        let mut tile = TerrainTile::flat();
        let mut before = HashMap::new();
        before.insert(17, tile.layers[17].clone());
        tile.layers[17].ids = [9, 9, 9, 9];

        let mut stack = UndoStack::default();
        stack.push(Box::new(PaintEdit::new(before, &tile)));
        let changed = stack.undo(&mut tile).unwrap();
        assert_eq!(changed.layers, vec![(1, 1)]); // chunk 17 = (1, 1)
        assert_eq!(tile.layers[17].ids, [0, 0, 0, 0]);
    }
}
