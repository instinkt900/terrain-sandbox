//! The terrain editor: tools that change the world under the mouse.

pub mod paint;
pub mod pick;
pub mod sculpt;
pub mod undo;

use std::collections::HashMap;

use glam::{Vec2, Vec3};

use crate::terrain::heightmap::Heightmap;
use crate::terrain::layers::ChunkLayers;
use crate::terrain::textures::{GROUND_TYPES, ROCK};
use crate::world::TileCoord;
use crate::world::consts::TILE_SIZE;
use crate::world::tiles::TileMap;
use sculpt::{Brush, SculptTool, VertexRect};
use undo::{Changed, Edit, EditGroup, HeightEdit, PaintEdit, TileChanges, UndoStack};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Sculpt,
    Paint,
}

/// What the current stroke has changed so far in one tile.
#[derive(Default)]
struct TileStroke {
    /// The tile's whole heightmap when the stroke first touched it (sculpt only).
    heights_before: Option<Heightmap>,
    /// All vertices the stroke has touched.
    rect: Option<VertexRect>,
    /// Each touched chunk's layers, as they were before the stroke (paint only).
    layers_before: HashMap<usize, ChunkLayers>,
}

/// The current stroke, so it can become one undo step.
#[derive(Default)]
struct Stroke {
    tiles: HashMap<TileCoord, TileStroke>,
    /// Flatten pulls towards the height where the stroke started.
    flatten_height: Option<f32>,
}

/// Editor state: the chosen tool and brush, the current stroke, and the undo history.
pub struct Editor {
    pub mode: Mode,
    pub tool: SculptTool,
    /// Ground texture id for the paint brush.
    pub paint_id: u8,
    pub brush: Brush,
    /// Where the mouse ray hits the terrain this frame.
    pub hit: Option<Vec3>,
    stroke: Option<Stroke>,
    pub history: UndoStack,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            mode: Mode::Sculpt,
            tool: SculptTool::Raise,
            paint_id: ROCK,
            brush: Brush::default(),
            hit: None,
            stroke: None,
            history: UndoStack::default(),
        }
    }
}

impl Editor {
    /// Run the tool for one frame. Returns what changed in each tile, for the GPU.
    pub fn update(
        &mut self,
        tiles: &mut TileMap,
        hit: Option<Vec3>,
        mouse_down: bool,
        dt: f32,
    ) -> TileChanges {
        self.hit = hit;
        if !mouse_down {
            self.finish_stroke(tiles);
            return Vec::new();
        }
        let Some(hit) = hit else {
            return Vec::new();
        };
        let stroke = self.stroke.get_or_insert_with(Stroke::default);
        let flatten_height = *stroke.flatten_height.get_or_insert(hit.y);

        // Every loaded tile the brush square overlaps, including tiles that only share an edge
        // with it: the shared edge vertices belong to both.
        let r = self.brush.radius;
        let mut changes = Vec::new();
        for coord in tiles_under(hit, r) {
            let Some(loaded) = tiles.tiles.get_mut(&coord) else {
                continue;
            };
            let (ox, oz) = coord.origin();
            let local = Vec3::new(hit.x - ox, hit.y, hit.z - oz);
            let tile_stroke = stroke.tiles.entry(coord).or_default();
            let changed = match self.mode {
                Mode::Sculpt => {
                    if tile_stroke.heights_before.is_none() {
                        tile_stroke.heights_before = Some(loaded.tile.heights.clone());
                    }
                    let rect = sculpt::sculpt(
                        &mut loaded.tile.heights,
                        self.tool,
                        &self.brush,
                        local,
                        flatten_height,
                        dt,
                    );
                    if let Some(r) = rect {
                        tile_stroke.rect = Some(tile_stroke.rect.map_or(r, |old| old.union(r)));
                    }
                    Changed {
                        heights: rect,
                        layers: Vec::new(),
                    }
                }
                Mode::Paint => {
                    let center = Vec2::new(local.x, local.z);
                    let before = &mut tile_stroke.layers_before;
                    let layers = paint::paint(
                        &mut loaded.tile,
                        self.paint_id,
                        &self.brush,
                        center,
                        dt,
                        before,
                    );
                    Changed {
                        heights: None,
                        layers,
                    }
                }
            };
            if !changed.is_empty() {
                loaded.unsaved = true;
                changes.push((coord, changed));
            }
        }

        // Smoothing near a tile edge gives slightly different results on the two sides
        // (each side only sees its own tile). Average the shared edges so they match again.
        if self.mode == Mode::Sculpt {
            for (coord, _) in &changes {
                tiles.stitch(*coord, 0.5);
            }
        }
        changes
    }

    /// The mouse button was released: turn the stroke into one undo step.
    fn finish_stroke(&mut self, tiles: &TileMap) {
        let Some(stroke) = self.stroke.take() else {
            return;
        };
        let mut edits: Vec<Box<dyn Edit>> = Vec::new();
        for (coord, tile_stroke) in stroke.tiles {
            let Some(tile) = tiles.get(coord) else {
                continue;
            };
            if let (Some(before), Some(rect)) = (&tile_stroke.heights_before, tile_stroke.rect) {
                edits.push(Box::new(HeightEdit::new(
                    coord,
                    rect,
                    before,
                    &tile.heights,
                )));
            }
            if !tile_stroke.layers_before.is_empty() {
                edits.push(Box::new(PaintEdit::new(
                    coord,
                    tile_stroke.layers_before,
                    tile,
                )));
            }
        }
        match edits.len() {
            0 => {}
            1 => self.history.push(edits.pop().unwrap()),
            _ => {
                let name = edits[0].name();
                self.history.push(Box::new(EditGroup { name, edits }));
            }
        }
    }

    pub fn undo(&mut self, tiles: &mut TileMap) -> TileChanges {
        self.history.undo(tiles)
    }

    pub fn redo(&mut self, tiles: &mut TileMap) -> TileChanges {
        self.history.redo(tiles)
    }

    /// The editor panel. Returns what an undo or redo button changed.
    pub fn ui(&mut self, ui: &mut egui::Ui, tiles: &mut TileMap) -> TileChanges {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, Mode::Sculpt, "Sculpt");
            ui.selectable_value(&mut self.mode, Mode::Paint, "Paint");
        });
        ui.separator();
        match self.mode {
            Mode::Sculpt => {
                ui.horizontal(|ui| {
                    for tool in SculptTool::ALL {
                        ui.selectable_value(&mut self.tool, tool, tool.name());
                    }
                });
            }
            Mode::Paint => {
                ui.horizontal_wrapped(|ui| {
                    for (id, ground) in GROUND_TYPES.iter().enumerate() {
                        ui.selectable_value(&mut self.paint_id, id as u8, ground.name);
                    }
                });
            }
        }
        ui.add(egui::Slider::new(&mut self.brush.radius, 1.0..=60.0).text("radius m"));
        ui.add(egui::Slider::new(&mut self.brush.strength, 0.5..=30.0).text("strength"));
        match self.hit {
            Some(p) => ui.label(format!("cursor: {:.1}, {:.1}, {:.1}", p.x, p.y, p.z)),
            None => ui.label("cursor: -"),
        };

        ui.separator();
        let mut changed = Vec::new();
        ui.horizontal(|ui| {
            let undo = self.history.can_undo();
            let redo = self.history.can_redo();
            let undo_label = format!("Undo {}", undo.unwrap_or(""));
            let redo_label = format!("Redo {}", redo.unwrap_or(""));
            if ui
                .add_enabled(undo.is_some(), egui::Button::new(undo_label))
                .clicked()
            {
                changed = self.undo(tiles);
            }
            if ui
                .add_enabled(redo.is_some(), egui::Button::new(redo_label))
                .clicked()
            {
                changed = self.redo(tiles);
            }
        });
        changed
    }
}

/// The tiles a square brush of radius `r` at `hit` overlaps. A brush exactly on a tile edge
/// overlaps the tiles on both sides.
fn tiles_under(hit: Vec3, r: f32) -> Vec<TileCoord> {
    let first = TileCoord::at(hit.x - r, hit.z - r);
    let last = TileCoord::at(hit.x + r, hit.z + r);
    let mut out = Vec::new();
    for z in first.z..=last.z {
        for x in first.x..=last.x {
            out.push(TileCoord { x, z });
        }
    }
    // A brush that reaches exactly x = 256 (say) is in tile 1's first column, but tile 0 has
    // that column too, as its last. `TileCoord::at` already includes tile 1; add tile 0.
    let on_low_edge = |v: f32| v.rem_euclid(TILE_SIZE) == 0.0;
    if on_low_edge(hit.x - r) || on_low_edge(hit.z - r) {
        let extra = TileCoord::at(hit.x - r - 0.5, hit.z - r - 0.5);
        for z in extra.z..=last.z {
            for x in extra.x..=last.x {
                let c = TileCoord { x, z };
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::tile::TerrainTile;
    use crate::world::tiles::LoadedTile;

    fn map_with(coords: &[TileCoord]) -> TileMap {
        let mut map = TileMap::default();
        for &c in coords {
            map.tiles.insert(
                c,
                LoadedTile {
                    tile: TerrainTile::flat(),
                    unsaved: false,
                },
            );
        }
        map
    }

    const A: TileCoord = TileCoord { x: 0, z: 0 };
    const B: TileCoord = TileCoord { x: 1, z: 0 };

    #[test]
    fn one_stroke_is_one_undo_step() {
        let mut tiles = map_with(&[A]);
        let mut editor = Editor::default();
        let hit = Some(Vec3::new(50.0, 0.0, 50.0));
        for _ in 0..10 {
            editor.update(&mut tiles, hit, true, 0.1);
        }
        editor.update(&mut tiles, hit, false, 0.1); // release
        assert!(tiles.get(A).unwrap().heights.get(50, 50) > 0.0);
        assert!(tiles.tiles[&A].unsaved);

        let changed = editor.undo(&mut tiles);
        assert!(changed[0].1.heights.is_some());
        assert_eq!(
            tiles.get(A).unwrap().heights.get(50, 50),
            0.0,
            "the whole stroke is undone"
        );
        assert!(editor.history.can_undo().is_none());
    }

    #[test]
    fn paint_stroke_can_be_undone() {
        let mut tiles = map_with(&[A]);
        let original = tiles.get(A).unwrap().layers.clone();
        let mut editor = Editor {
            mode: Mode::Paint,
            ..Default::default()
        };
        let hit = Some(Vec3::new(8.0, 0.0, 8.0));
        editor.update(&mut tiles, hit, true, 0.5);
        editor.update(&mut tiles, hit, false, 0.0);
        assert_ne!(tiles.get(A).unwrap().layers, original);
        editor.undo(&mut tiles);
        assert_eq!(tiles.get(A).unwrap().layers, original);
    }

    #[test]
    fn stroke_across_a_tile_edge_edits_both_and_keeps_the_edge_shared() {
        let mut tiles = map_with(&[A, B]);
        let mut editor = Editor {
            tool: SculptTool::Smooth,
            ..Default::default()
        };
        // A bump on the edge, then smooth over it: each side smooths differently.
        tiles
            .tiles
            .get_mut(&A)
            .unwrap()
            .tile
            .heights
            .set(255, 40, 8.0);
        tiles
            .tiles
            .get_mut(&A)
            .unwrap()
            .tile
            .heights
            .set(256, 40, 8.0);
        tiles
            .tiles
            .get_mut(&B)
            .unwrap()
            .tile
            .heights
            .set(0, 40, 8.0);
        let hit = Some(Vec3::new(256.0, 0.0, 40.0));
        for _ in 0..5 {
            editor.update(&mut tiles, hit, true, 0.1);
        }
        editor.update(&mut tiles, hit, false, 0.0);
        for z in 0..=256 {
            let a = tiles.get(A).unwrap().heights.get(256, z);
            let b = tiles.get(B).unwrap().heights.get(0, z);
            assert_eq!(a, b, "edge differs at z = {z}");
        }
        // One undo step for both tiles.
        assert_eq!(editor.history.can_undo(), Some("sculpt"));
        let changed = editor.undo(&mut tiles);
        assert_eq!(changed.len(), 2);
        assert_eq!(tiles.get(B).unwrap().heights.get(0, 40), 8.0);
    }

    #[test]
    fn tiles_under_a_brush() {
        assert_eq!(tiles_under(Vec3::new(100.0, 0.0, 100.0), 10.0), vec![A]);
        let both = tiles_under(Vec3::new(250.0, 0.0, 100.0), 10.0);
        assert!(both.contains(&A) && both.contains(&B) && both.len() == 2);
        // Touching x = 256 exactly from the right still includes tile A (its last column).
        let edge = tiles_under(Vec3::new(266.0, 0.0, 100.0), 10.0);
        assert!(edge.contains(&A) && edge.contains(&B), "{edge:?}");
    }
}
