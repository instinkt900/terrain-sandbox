//! The terrain editor: tools that change the world under the mouse.

pub mod paint;
pub mod pick;
pub mod sculpt;
pub mod undo;

use std::collections::HashMap;

use glam::Vec3;

use crate::terrain::heightmap::Heightmap;
use crate::terrain::layers::ChunkLayers;
use crate::terrain::textures::{GROUND_TYPES, ROCK};
use crate::terrain::tile::TerrainTile;
use sculpt::{Brush, SculptTool, VertexRect};
use undo::{Changed, HeightEdit, PaintEdit, UndoStack};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Sculpt,
    Paint,
}

/// What the current stroke has changed so far, so it can become one undo step.
#[derive(Default)]
struct Stroke {
    /// The whole heightmap when the stroke started (sculpt only).
    heights_before: Option<Heightmap>,
    /// All vertices the stroke has touched.
    rect: Option<VertexRect>,
    /// Each touched chunk's layers, as they were before the stroke (paint only).
    layers_before: HashMap<usize, ChunkLayers>,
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
    /// Run the tool for one frame. Returns what changed, for the GPU.
    pub fn update(
        &mut self,
        tile: &mut TerrainTile,
        hit: Option<Vec3>,
        mouse_down: bool,
        dt: f32,
    ) -> Changed {
        self.hit = hit;
        if !mouse_down {
            self.finish_stroke(tile);
            return Changed::default();
        }
        let Some(hit) = hit else {
            return Changed::default();
        };
        let stroke = self.stroke.get_or_insert_with(Stroke::default);

        match self.mode {
            Mode::Sculpt => {
                if stroke.heights_before.is_none() {
                    stroke.heights_before = Some(tile.heights.clone());
                }
                let target = *stroke.flatten_height.get_or_insert(hit.y);
                let rect =
                    sculpt::sculpt(&mut tile.heights, self.tool, &self.brush, hit, target, dt);
                if let Some(r) = rect {
                    stroke.rect = Some(stroke.rect.map_or(r, |old| old.union(r)));
                }
                Changed {
                    heights: rect,
                    layers: Vec::new(),
                }
            }
            Mode::Paint => {
                let center = glam::Vec2::new(hit.x, hit.z);
                let layers = paint::paint(
                    tile,
                    self.paint_id,
                    &self.brush,
                    center,
                    dt,
                    &mut stroke.layers_before,
                );
                Changed {
                    heights: None,
                    layers,
                }
            }
        }
    }

    /// The mouse button was released: turn the stroke into one undo step.
    fn finish_stroke(&mut self, tile: &TerrainTile) {
        let Some(stroke) = self.stroke.take() else {
            return;
        };
        if let (Some(before), Some(rect)) = (&stroke.heights_before, stroke.rect) {
            self.history
                .push(Box::new(HeightEdit::new(rect, before, &tile.heights)));
        }
        if !stroke.layers_before.is_empty() {
            self.history
                .push(Box::new(PaintEdit::new(stroke.layers_before, tile)));
        }
    }

    pub fn undo(&mut self, tile: &mut TerrainTile) -> Changed {
        self.history.undo(tile).unwrap_or_default()
    }

    pub fn redo(&mut self, tile: &mut TerrainTile) -> Changed {
        self.history.redo(tile).unwrap_or_default()
    }

    /// The editor panel. Returns what an undo or redo button changed.
    pub fn ui(&mut self, ui: &mut egui::Ui, tile: &mut TerrainTile) -> Changed {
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
        let mut changed = Changed::default();
        ui.horizontal(|ui| {
            let undo = self.history.can_undo();
            let redo = self.history.can_redo();
            let undo_label = format!("Undo {}", undo.unwrap_or(""));
            let redo_label = format!("Redo {}", redo.unwrap_or(""));
            if ui
                .add_enabled(undo.is_some(), egui::Button::new(undo_label))
                .clicked()
            {
                changed = self.undo(tile);
            }
            if ui
                .add_enabled(redo.is_some(), egui::Button::new(redo_label))
                .clicked()
            {
                changed = self.redo(tile);
            }
        });
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_stroke_is_one_undo_step() {
        let mut tile = TerrainTile::flat();
        let mut editor = Editor::default();
        let hit = Some(Vec3::new(50.0, 0.0, 50.0));
        for _ in 0..10 {
            editor.update(&mut tile, hit, true, 0.1);
        }
        editor.update(&mut tile, hit, false, 0.1); // release
        assert!(tile.heights.get(50, 50) > 0.0);

        let changed = editor.undo(&mut tile);
        assert!(changed.heights.is_some());
        assert_eq!(tile.heights.get(50, 50), 0.0, "the whole stroke is undone");
        assert!(editor.history.can_undo().is_none());
    }

    #[test]
    fn paint_stroke_can_be_undone() {
        let mut tile = TerrainTile::flat();
        let original = tile.layers.clone();
        let mut editor = Editor {
            mode: Mode::Paint,
            ..Default::default()
        };
        let hit = Some(Vec3::new(8.0, 0.0, 8.0));
        editor.update(&mut tile, hit, true, 0.5);
        editor.update(&mut tile, hit, false, 0.0);
        assert_ne!(tile.layers, original);
        editor.undo(&mut tile);
        assert_eq!(tile.layers, original);
    }
}
