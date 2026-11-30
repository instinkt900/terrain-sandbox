//! The terrain editor: tools that change the world under the mouse.

pub mod paint;
pub mod pick;
pub mod place;
pub mod sculpt;
pub mod undo;

use std::collections::HashMap;

use glam::{Vec2, Vec3};

use crate::objects::ObjectInstance;
use crate::terrain::heightmap::Heightmap;
use crate::terrain::layers::ChunkLayers;
use crate::terrain::textures::{GROUND_TYPES, ROCK};
use crate::terrain::tile::{TerrainTile, hole_bit};
use crate::world::TileCoord;
use crate::world::consts::{CHUNK_SIZE, HOLE_CELLS, TILE_SIZE};
use crate::world::tiles::TileMap;
use place::ObjectTool;
use rand::SeedableRng;
use rand::rngs::StdRng;
use sculpt::{Brush, SculptTool, VertexRect};
use undo::{
    Changed, Edit, EditGroup, HeightEdit, HoleEdit, ObjectEdit, PaintEdit, TileChanges, UndoStack,
    WaterEdit, ZoneEdit,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Sculpt,
    Paint,
    Objects,
    Zones,
    Water,
    Holes,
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
    /// The tile's objects before the stroke first changed them (object tools only).
    objects_before: Option<Vec<ObjectInstance>>,
    /// The tile's chunk zones before the stroke (zone brush only).
    zones_before: Option<Vec<u8>>,
    /// The tile's water before the stroke (water brush only).
    water_before: Option<Vec<Option<f32>>>,
    /// The tile's holes before the stroke (hole brush only).
    holes_before: Option<Vec<u64>>,
}

/// The current stroke, so it can become one undo step.
#[derive(Default)]
struct Stroke {
    tiles: HashMap<TileCoord, TileStroke>,
    /// Flatten pulls towards the height where the stroke started. The water brush uses it as
    /// the water level: you click on the bank where the water line should be.
    flatten_height: Option<f32>,
}

/// Editor state: the chosen tool and brush, the current stroke, and the undo history.
pub struct Editor {
    pub mode: Mode,
    pub tool: SculptTool,
    /// Ground texture id for the paint brush.
    pub paint_id: u8,
    pub brush: Brush,
    pub object_tool: ObjectTool,
    /// Model to place or scatter.
    pub object_model: String,
    /// Scatter density: objects per 100 m² per second.
    pub scatter_density: f32,
    /// Zone id the zone brush paints.
    pub zone_id: u8,
    /// Water brush: true fills chunks with water, false removes it.
    pub water_fill: bool,
    /// Hole brush: true cuts holes, false fills them in.
    pub hole_cut: bool,
    rng: StdRng,
    /// The mouse button was down last frame (to place one object per click).
    was_down: bool,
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
            object_tool: ObjectTool::Place,
            object_model: "tree_pine".into(),
            scatter_density: 2.0,
            zone_id: 1,
            water_fill: true,
            hole_cut: true,
            rng: StdRng::seed_from_u64(1),
            was_down: false,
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
        let pressed_now = mouse_down && !self.was_down;
        self.was_down = mouse_down;
        if !mouse_down {
            self.finish_stroke(tiles);
            return Vec::new();
        }
        let Some(hit) = hit else {
            return Vec::new();
        };
        if self.mode == Mode::Objects {
            return self.update_objects(tiles, hit, pressed_now, dt);
        }
        if self.mode == Mode::Zones {
            return self.update_zones(tiles, hit);
        }
        if self.mode == Mode::Water {
            return self.update_water(tiles, hit);
        }
        if self.mode == Mode::Holes {
            return self.update_holes(tiles, hit);
        }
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
                        ..Default::default()
                    }
                }
                Mode::Objects | Mode::Zones | Mode::Water | Mode::Holes => {
                    unreachable!("handled above")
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
                        layers,
                        ..Default::default()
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

    /// One frame of the object tools.
    fn update_objects(
        &mut self,
        tiles: &mut TileMap,
        hit: Vec3,
        pressed_now: bool,
        dt: f32,
    ) -> TileChanges {
        let stroke = self.stroke.get_or_insert_with(Stroke::default);
        // Copy each tile's objects before the tool changes them, for undo. The tools can touch
        // any tile under the brush, so copy all of those that the stroke has not seen yet.
        for coord in tiles_under(hit, self.brush.radius) {
            if let Some(tile) = tiles.get(coord) {
                let tile_stroke = stroke.tiles.entry(coord).or_default();
                if tile_stroke.objects_before.is_none() {
                    tile_stroke.objects_before = Some(tile.objects.clone());
                }
            }
        }
        let changed: Vec<TileCoord> = match self.object_tool {
            ObjectTool::Place if pressed_now => {
                place::place(tiles, &self.object_model, hit, &mut self.rng)
                    .into_iter()
                    .collect()
            }
            ObjectTool::Place => Vec::new(),
            ObjectTool::Scatter => place::scatter(
                tiles,
                &self.object_model,
                hit,
                self.brush.radius,
                self.scatter_density,
                dt,
                &mut self.rng,
            ),
            ObjectTool::Erase => place::erase(tiles, hit, self.brush.radius),
        };
        changed
            .into_iter()
            .map(|coord| {
                if let Some(loaded) = tiles.tiles.get_mut(&coord) {
                    loaded.unsaved = true;
                }
                (
                    coord,
                    Changed {
                        objects: true,
                        ..Default::default()
                    },
                )
            })
            .collect()
    }

    /// One frame of the zone brush: every chunk whose centre is inside the brush gets the zone.
    fn update_zones(&mut self, tiles: &mut TileMap, hit: Vec3) -> TileChanges {
        let stroke = self.stroke.get_or_insert_with(Stroke::default);
        let mut changes = Vec::new();
        for coord in tiles_under(hit, self.brush.radius) {
            let Some(loaded) = tiles.tiles.get_mut(&coord) else {
                continue;
            };
            let (ox, oz) = coord.origin();
            let before = loaded.tile.zones.clone();
            for (index, zone) in loaded.tile.zones.iter_mut().enumerate() {
                let (cx, cz) = crate::terrain::tile::TerrainTile::chunk_coords(index);
                let centre = Vec2::new(
                    ox + (cx as f32 + 0.5) * CHUNK_SIZE,
                    oz + (cz as f32 + 0.5) * CHUNK_SIZE,
                );
                if centre.distance(Vec2::new(hit.x, hit.z)) <= self.brush.radius {
                    *zone = self.zone_id;
                }
            }
            if loaded.tile.zones != before {
                stroke
                    .tiles
                    .entry(coord)
                    .or_default()
                    .zones_before
                    .get_or_insert(before);
                loaded.unsaved = true;
                changes.push((
                    coord,
                    Changed {
                        zones: true,
                        ..Default::default()
                    },
                ));
            }
        }
        changes
    }

    /// One frame of the water brush: chunks whose centre is inside the brush get water at the
    /// height where the stroke started (or lose their water).
    fn update_water(&mut self, tiles: &mut TileMap, hit: Vec3) -> TileChanges {
        let stroke = self.stroke.get_or_insert_with(Stroke::default);
        let level = *stroke.flatten_height.get_or_insert(hit.y);
        let new = if self.water_fill { Some(level) } else { None };
        let mut changes = Vec::new();
        for coord in tiles_under(hit, self.brush.radius) {
            let Some(loaded) = tiles.tiles.get_mut(&coord) else {
                continue;
            };
            let (ox, oz) = coord.origin();
            let before = loaded.tile.water.clone();
            for (index, water) in loaded.tile.water.iter_mut().enumerate() {
                let (cx, cz) = crate::terrain::tile::TerrainTile::chunk_coords(index);
                let centre = Vec2::new(
                    ox + (cx as f32 + 0.5) * CHUNK_SIZE,
                    oz + (cz as f32 + 0.5) * CHUNK_SIZE,
                );
                if centre.distance(Vec2::new(hit.x, hit.z)) <= self.brush.radius {
                    *water = new;
                }
            }
            if loaded.tile.water != before {
                stroke
                    .tiles
                    .entry(coord)
                    .or_default()
                    .water_before
                    .get_or_insert(before);
                loaded.unsaved = true;
                changes.push((
                    coord,
                    Changed {
                        water: true,
                        ..Default::default()
                    },
                ));
            }
        }
        changes
    }

    /// One frame of the hole brush: cut (or fill) every 2 m hole cell whose centre is inside
    /// the brush.
    fn update_holes(&mut self, tiles: &mut TileMap, hit: Vec3) -> TileChanges {
        let stroke = self.stroke.get_or_insert_with(Stroke::default);
        let cell = CHUNK_SIZE / HOLE_CELLS as f32;
        let mut changes = Vec::new();
        for coord in tiles_under(hit, self.brush.radius) {
            let Some(loaded) = tiles.tiles.get_mut(&coord) else {
                continue;
            };
            let (ox, oz) = coord.origin();
            let before = loaded.tile.holes.clone();
            let mut touched = Vec::new();
            for (index, mask) in loaded.tile.holes.iter_mut().enumerate() {
                let (cx, cz) = TerrainTile::chunk_coords(index);
                let old = *mask;
                for hz in 0..HOLE_CELLS {
                    for hx in 0..HOLE_CELLS {
                        let centre = Vec2::new(
                            ox + cx as f32 * CHUNK_SIZE + (hx as f32 + 0.5) * cell,
                            oz + cz as f32 * CHUNK_SIZE + (hz as f32 + 0.5) * cell,
                        );
                        if centre.distance(Vec2::new(hit.x, hit.z)) <= self.brush.radius {
                            if self.hole_cut {
                                *mask |= hole_bit(hx, hz);
                            } else {
                                *mask &= !hole_bit(hx, hz);
                            }
                        }
                    }
                }
                if *mask != old {
                    touched.push((cx, cz));
                }
            }
            if !touched.is_empty() {
                stroke
                    .tiles
                    .entry(coord)
                    .or_default()
                    .holes_before
                    .get_or_insert(before);
                loaded.unsaved = true;
                // The changed chunks need new meshes: report them as a height change of their
                // vertices, which rebuilds exactly those chunks (and the physics tile).
                let rect = touched_rect(&touched);
                changes.push((
                    coord,
                    Changed {
                        holes: true,
                        heights: Some(rect),
                        ..Default::default()
                    },
                ));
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
            if let Some(before) = tile_stroke.objects_before
                && before != tile.objects
            {
                edits.push(Box::new(ObjectEdit {
                    coord,
                    before,
                    after: tile.objects.clone(),
                }));
            }
            if let Some(before) = tile_stroke.zones_before {
                edits.push(Box::new(ZoneEdit {
                    coord,
                    before,
                    after: tile.zones.clone(),
                }));
            }
            if let Some(before) = tile_stroke.water_before {
                edits.push(Box::new(WaterEdit {
                    coord,
                    before,
                    after: tile.water.clone(),
                }));
            }
            if let Some(before) = tile_stroke.holes_before {
                edits.push(Box::new(HoleEdit {
                    coord,
                    before,
                    after: tile.holes.clone(),
                }));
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
    /// `models`: the names in the model library, for the object tools.
    /// `zones`: (id, name) of each zone, for the zone brush.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        tiles: &mut TileMap,
        models: &[String],
        zones: &[(u8, String)],
    ) -> TileChanges {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, Mode::Sculpt, "Sculpt");
            ui.selectable_value(&mut self.mode, Mode::Paint, "Paint");
            ui.selectable_value(&mut self.mode, Mode::Objects, "Objects");
            ui.selectable_value(&mut self.mode, Mode::Zones, "Zones");
            ui.selectable_value(&mut self.mode, Mode::Water, "Water");
            ui.selectable_value(&mut self.mode, Mode::Holes, "Holes");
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
            Mode::Holes => {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.hole_cut, true, "Cut");
                    ui.selectable_value(&mut self.hole_cut, false, "Fill");
                });
                ui.label("Holes are 2 m cells. Place a cave model over them (Objects mode).");
            }
            Mode::Water => {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.water_fill, true, "Fill");
                    ui.selectable_value(&mut self.water_fill, false, "Remove");
                });
                ui.label("Fill: the water surface is at the height where you start the stroke.");
            }
            Mode::Zones => {
                ui.horizontal_wrapped(|ui| {
                    for (id, name) in zones {
                        ui.selectable_value(&mut self.zone_id, *id, name);
                    }
                });
            }
            Mode::Objects => {
                ui.horizontal(|ui| {
                    for tool in ObjectTool::ALL {
                        ui.selectable_value(&mut self.object_tool, tool, tool.name());
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    for name in models {
                        ui.selectable_value(&mut self.object_model, name.clone(), name);
                    }
                });
                if self.object_tool == ObjectTool::Scatter {
                    ui.add(
                        egui::Slider::new(&mut self.scatter_density, 0.2..=20.0)
                            .text("per 100 m² per s"),
                    );
                }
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

/// The vertex rectangle that covers these chunks (with their edge vertices).
fn touched_rect(chunks: &[(usize, usize)]) -> VertexRect {
    let cells = crate::world::consts::CHUNK_CELLS;
    let (mut x0, mut z0, mut x1, mut z1) = (usize::MAX, usize::MAX, 0, 0);
    for &(cx, cz) in chunks {
        x0 = x0.min(cx * cells);
        z0 = z0.min(cz * cells);
        x1 = x1.max(cx * cells + cells);
        z1 = z1.max(cz * cells + cells);
    }
    // Shrink by two vertices, so neighbour chunks are not rebuilt for nothing
    // (`touched_chunks` adds neighbours of edge vertices).
    VertexRect {
        x0: x0 + 2,
        z0: z0 + 2,
        x1: x1 - 2,
        z1: z1 - 2,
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
    fn place_one_object_per_click_and_undo_it() {
        let mut tiles = map_with(&[A]);
        let mut editor = Editor {
            mode: Mode::Objects,
            ..Default::default()
        };
        let hit = Some(Vec3::new(30.0, 0.0, 40.0));
        for _ in 0..5 {
            editor.update(&mut tiles, hit, true, 0.1); // holding the button
        }
        editor.update(&mut tiles, hit, false, 0.0);
        assert_eq!(
            tiles.get(A).unwrap().objects.len(),
            1,
            "one click, one object"
        );
        assert_eq!(editor.history.can_undo(), Some("objects"));
        let changed = editor.undo(&mut tiles);
        assert!(changed[0].1.objects);
        assert!(tiles.get(A).unwrap().objects.is_empty());
    }

    #[test]
    fn zone_brush_paints_chunks_and_undoes() {
        let mut tiles = map_with(&[A]);
        let mut editor = Editor {
            mode: Mode::Zones,
            zone_id: 2,
            ..Default::default()
        };
        editor.brush.radius = 12.0;
        // The corner where chunks (1, 1), (2, 1), (1, 2) and (2, 2) meet: their centres are 11.3 m away.
        let hit = Some(Vec3::new(32.0, 0.0, 32.0));
        editor.update(&mut tiles, hit, true, 0.1);
        editor.update(&mut tiles, hit, false, 0.0);
        let zones = &tiles.get(A).unwrap().zones;
        assert_eq!(
            zones.iter().filter(|&&z| z == 2).count(),
            4,
            "four chunk centres within 12 m"
        );
        assert_eq!(editor.history.can_undo(), Some("zones"));
        editor.undo(&mut tiles);
        assert!(tiles.get(A).unwrap().zones.iter().all(|&z| z == 0));
    }

    #[test]
    fn water_brush_fills_at_the_start_height_and_undoes() {
        let mut tiles = map_with(&[A]);
        let mut editor = Editor {
            mode: Mode::Water,
            ..Default::default()
        };
        editor.brush.radius = 12.0;
        editor.update(&mut tiles, Some(Vec3::new(32.0, 3.0, 32.0)), true, 0.1);
        // Later frames of the same stroke keep the first height.
        editor.update(&mut tiles, Some(Vec3::new(32.0, 9.0, 32.0)), true, 0.1);
        editor.update(&mut tiles, None, false, 0.0);
        let water = &tiles.get(A).unwrap().water;
        assert_eq!(water.iter().filter(|w| **w == Some(3.0)).count(), 4);
        editor.undo(&mut tiles);
        assert!(tiles.get(A).unwrap().water.iter().all(Option::is_none));
    }

    #[test]
    fn hole_brush_cuts_cells_and_undoes() {
        let mut tiles = map_with(&[A]);
        let mut editor = Editor {
            mode: Mode::Holes,
            ..Default::default()
        };
        editor.brush.radius = 1.5;
        // Hole cell centres are at odd metres: (101, 101) is one, and its neighbours are 2 m away.
        let changed = editor.update(&mut tiles, Some(Vec3::new(101.0, 0.0, 101.0)), true, 0.1);
        editor.update(&mut tiles, None, false, 0.0);
        assert!(changed[0].1.holes);
        let tile = tiles.get(A).unwrap();
        assert!(tile.is_hole(101.0, 101.0));
        assert!(!tile.is_hole(103.5, 101.0));
        assert_eq!(tile.holes.iter().map(|m| m.count_ones()).sum::<u32>(), 1);
        editor.undo(&mut tiles);
        assert!(tiles.get(A).unwrap().holes.iter().all(|&m| m == 0));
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
