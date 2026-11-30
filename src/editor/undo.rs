//! Undo and redo. Each finished brush stroke becomes one `Edit` on a stack.

use std::collections::HashMap;

use super::sculpt::VertexRect;
use crate::objects::ObjectInstance;
use crate::terrain::heightmap::Heightmap;
use crate::terrain::layers::ChunkLayers;
use crate::terrain::tile::TerrainTile;
use crate::world::TileCoord;
use crate::world::tiles::TileMap;

/// What an edit (or its undo) changed, so the renderer knows what to upload.
#[derive(Debug, Default, PartialEq)]
pub struct Changed {
    pub heights: Option<VertexRect>,
    pub layers: Vec<(usize, usize)>,
    /// The tile's object list changed.
    pub objects: bool,
    /// The tile's chunk zone ids changed.
    pub zones: bool,
    /// The tile's water changed.
    pub water: bool,
    /// The tile's holes changed.
    pub holes: bool,
}

impl Changed {
    pub fn is_empty(&self) -> bool {
        self.heights.is_none()
            && self.layers.is_empty()
            && !self.objects
            && !self.zones
            && !self.water
    }
}

/// What changed in which tile.
pub type TileChanges = Vec<(TileCoord, Changed)>;

/// Something that can be undone and redone.
pub trait Edit {
    fn undo(&self, tiles: &mut TileMap) -> TileChanges;
    fn redo(&self, tiles: &mut TileMap) -> TileChanges;
    fn name(&self) -> &'static str;
}

/// Run `f` on a loaded tile and mark it unsaved. If the tile was unloaded since the edit, the
/// edit cannot be applied: log it and change nothing.
fn with_tile(
    tiles: &mut TileMap,
    coord: TileCoord,
    f: impl FnOnce(&mut TerrainTile) -> Changed,
) -> TileChanges {
    match tiles.tiles.get_mut(&coord) {
        Some(loaded) => {
            loaded.unsaved = true;
            vec![(coord, f(&mut loaded.tile))]
        }
        None => {
            log::warn!("tile {coord:?} is not loaded: cannot undo/redo there");
            Vec::new()
        }
    }
}

/// A sculpt stroke on one tile: the heights in a rectangle, before and after.
pub struct HeightEdit {
    coord: TileCoord,
    rect: VertexRect,
    before: Vec<f32>,
    after: Vec<f32>,
}

impl HeightEdit {
    /// `before` is the whole heightmap at the start of the stroke; `now` is the tile at the end.
    pub fn new(coord: TileCoord, rect: VertexRect, before: &Heightmap, now: &Heightmap) -> Self {
        Self {
            coord,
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
            ..Default::default()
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
    fn undo(&self, tiles: &mut TileMap) -> TileChanges {
        with_tile(tiles, self.coord, |tile| self.write(tile, &self.before))
    }
    fn redo(&self, tiles: &mut TileMap) -> TileChanges {
        with_tile(tiles, self.coord, |tile| self.write(tile, &self.after))
    }
    fn name(&self) -> &'static str {
        "sculpt"
    }
}

/// A paint stroke on one tile: the layers of each touched chunk, before and after.
pub struct PaintEdit {
    coord: TileCoord,
    chunks: Vec<(usize, ChunkLayers, ChunkLayers)>,
}

impl PaintEdit {
    pub fn new(coord: TileCoord, before: HashMap<usize, ChunkLayers>, tile: &TerrainTile) -> Self {
        let chunks = before
            .into_iter()
            .map(|(index, old)| (index, old, tile.layers[index].clone()))
            .collect();
        Self { coord, chunks }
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
    fn undo(&self, tiles: &mut TileMap) -> TileChanges {
        with_tile(tiles, self.coord, |tile| self.write(tile, false))
    }
    fn redo(&self, tiles: &mut TileMap) -> TileChanges {
        with_tile(tiles, self.coord, |tile| self.write(tile, true))
    }
    fn name(&self) -> &'static str {
        "paint"
    }
}

/// An object stroke on one tile: the tile's whole object list, before and after.
pub struct ObjectEdit {
    pub coord: TileCoord,
    pub before: Vec<ObjectInstance>,
    pub after: Vec<ObjectInstance>,
}

impl ObjectEdit {
    fn write(&self, tiles: &mut TileMap, objects: &[ObjectInstance]) -> TileChanges {
        with_tile(tiles, self.coord, |tile| {
            tile.objects = objects.to_vec();
            Changed {
                objects: true,
                ..Default::default()
            }
        })
    }
}

impl Edit for ObjectEdit {
    fn undo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.before)
    }
    fn redo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.after)
    }
    fn name(&self) -> &'static str {
        "objects"
    }
}

/// A zone-painting stroke on one tile: the chunk zone ids, before and after.
pub struct ZoneEdit {
    pub coord: TileCoord,
    pub before: Vec<u8>,
    pub after: Vec<u8>,
}

impl ZoneEdit {
    fn write(&self, tiles: &mut TileMap, zones: &[u8]) -> TileChanges {
        with_tile(tiles, self.coord, |tile| {
            tile.zones = zones.to_vec();
            Changed {
                zones: true,
                ..Default::default()
            }
        })
    }
}

impl Edit for ZoneEdit {
    fn undo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.before)
    }
    fn redo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.after)
    }
    fn name(&self) -> &'static str {
        "zones"
    }
}

/// A water stroke on one tile: each chunk's water level, before and after.
pub struct WaterEdit {
    pub coord: TileCoord,
    pub before: Vec<Option<f32>>,
    pub after: Vec<Option<f32>>,
}

impl WaterEdit {
    fn write(&self, tiles: &mut TileMap, water: &[Option<f32>]) -> TileChanges {
        with_tile(tiles, self.coord, |tile| {
            tile.water = water.to_vec();
            Changed {
                water: true,
                ..Default::default()
            }
        })
    }
}

impl Edit for WaterEdit {
    fn undo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.before)
    }
    fn redo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.after)
    }
    fn name(&self) -> &'static str {
        "water"
    }
}

/// A hole stroke on one tile: each chunk's hole mask, before and after.
pub struct HoleEdit {
    pub coord: TileCoord,
    pub before: Vec<u64>,
    pub after: Vec<u64>,
}

impl HoleEdit {
    fn write(&self, tiles: &mut TileMap, holes: &[u64]) -> TileChanges {
        with_tile(tiles, self.coord, |tile| {
            tile.holes = holes.to_vec();
            Changed {
                holes: true,
                ..Default::default()
            }
        })
    }
}

impl Edit for HoleEdit {
    fn undo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.before)
    }
    fn redo(&self, tiles: &mut TileMap) -> TileChanges {
        self.write(tiles, &self.after)
    }
    fn name(&self) -> &'static str {
        "holes"
    }
}

/// Several edits that undo and redo together: a stroke that crossed a tile edge.
pub struct EditGroup {
    pub name: &'static str,
    pub edits: Vec<Box<dyn Edit>>,
}

impl Edit for EditGroup {
    fn undo(&self, tiles: &mut TileMap) -> TileChanges {
        // Undo in reverse order, in case the edits overlap.
        self.edits
            .iter()
            .rev()
            .flat_map(|e| e.undo(tiles))
            .collect()
    }
    fn redo(&self, tiles: &mut TileMap) -> TileChanges {
        self.edits.iter().flat_map(|e| e.redo(tiles)).collect()
    }
    fn name(&self) -> &'static str {
        self.name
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

    pub fn undo(&mut self, tiles: &mut TileMap) -> TileChanges {
        let Some(edit) = self.done.pop() else {
            return Vec::new();
        };
        let changed = edit.undo(tiles);
        self.undone.push(edit);
        changed
    }

    pub fn redo(&mut self, tiles: &mut TileMap) -> TileChanges {
        let Some(edit) = self.undone.pop() else {
            return Vec::new();
        };
        let changed = edit.redo(tiles);
        self.done.push(edit);
        changed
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
    use crate::world::tiles::LoadedTile;

    const HOME: TileCoord = TileCoord { x: 0, z: 0 };

    fn one_tile() -> TileMap {
        let mut tiles = TileMap::default();
        tiles.tiles.insert(
            HOME,
            LoadedTile {
                tile: TerrainTile::flat(),
                unsaved: false,
            },
        );
        tiles
    }

    fn heights(tiles: &TileMap) -> &Heightmap {
        &tiles.get(HOME).unwrap().heights
    }

    #[test]
    fn undo_and_redo_a_height_edit() {
        let mut tiles = one_tile();
        let before = heights(&tiles).clone();
        tiles
            .tiles
            .get_mut(&HOME)
            .unwrap()
            .tile
            .heights
            .set(5, 6, 3.0);
        let rect = VertexRect {
            x0: 4,
            z0: 4,
            x1: 7,
            z1: 7,
        };

        let mut stack = UndoStack::default();
        stack.push(Box::new(HeightEdit::new(
            HOME,
            rect,
            &before,
            heights(&tiles),
        )));
        assert_eq!(stack.can_undo(), Some("sculpt"));

        let changed = stack.undo(&mut tiles);
        assert_eq!(
            changed,
            vec![(
                HOME,
                Changed {
                    heights: Some(rect),
                    ..Default::default()
                }
            )]
        );
        assert_eq!(heights(&tiles).get(5, 6), 0.0);
        assert!(tiles.tiles[&HOME].unsaved, "undo is a change to save");

        stack.redo(&mut tiles);
        assert_eq!(heights(&tiles).get(5, 6), 3.0);
        assert!(stack.redo(&mut tiles).is_empty(), "nothing left to redo");
    }

    #[test]
    fn a_new_edit_clears_redo() {
        let mut tiles = one_tile();
        let rect = VertexRect {
            x0: 0,
            z0: 0,
            x1: 1,
            z1: 1,
        };
        let flat = heights(&tiles).clone();
        let mut stack = UndoStack::default();
        stack.push(Box::new(HeightEdit::new(HOME, rect, &flat, &flat)));
        stack.undo(&mut tiles);
        assert!(stack.can_redo().is_some());
        stack.push(Box::new(HeightEdit::new(HOME, rect, &flat, &flat)));
        assert!(stack.can_redo().is_none());
    }

    #[test]
    fn undo_a_paint_edit() {
        let mut tiles = one_tile();
        let mut before = HashMap::new();
        before.insert(17, tiles.get(HOME).unwrap().layers[17].clone());
        tiles.tiles.get_mut(&HOME).unwrap().tile.layers[17].ids = [9, 9, 9, 9];

        let mut stack = UndoStack::default();
        stack.push(Box::new(PaintEdit::new(
            HOME,
            before,
            tiles.get(HOME).unwrap(),
        )));
        let changed = stack.undo(&mut tiles);
        assert_eq!(changed[0].1.layers, vec![(1, 1)]); // chunk 17 = (1, 1)
        assert_eq!(tiles.get(HOME).unwrap().layers[17].ids, [0, 0, 0, 0]);
    }

    #[test]
    fn undo_on_an_unloaded_tile_changes_nothing() {
        let mut tiles = one_tile();
        let flat = heights(&tiles).clone();
        let rect = VertexRect {
            x0: 0,
            z0: 0,
            x1: 1,
            z1: 1,
        };
        let far = TileCoord { x: 9, z: 9 };
        let mut stack = UndoStack::default();
        stack.push(Box::new(HeightEdit::new(far, rect, &flat, &flat)));
        assert!(stack.undo(&mut tiles).is_empty());
    }
}
