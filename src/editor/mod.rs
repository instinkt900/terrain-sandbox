//! The terrain editor: tools that change the world under the mouse.

pub mod pick;
pub mod sculpt;

use glam::Vec3;

use crate::terrain::tile::TerrainTile;
use sculpt::{Brush, SculptTool, VertexRect};

/// Editor state: the chosen tool and brush, and the current stroke.
pub struct Editor {
    pub tool: SculptTool,
    pub brush: Brush,
    /// Where the mouse ray hits the terrain this frame.
    pub hit: Option<Vec3>,
    /// Flatten pulls towards the height where the stroke started.
    flatten_height: Option<f32>,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            tool: SculptTool::Raise,
            brush: Brush::default(),
            hit: None,
            flatten_height: None,
        }
    }
}

impl Editor {
    /// Run the tool for one frame. Returns the height vertices that changed.
    pub fn update(
        &mut self,
        tile: &mut TerrainTile,
        hit: Option<Vec3>,
        mouse_down: bool,
        dt: f32,
    ) -> Option<VertexRect> {
        self.hit = hit;
        if !mouse_down {
            self.flatten_height = None; // the stroke ended
            return None;
        }
        let hit = hit?;
        let target = *self.flatten_height.get_or_insert(hit.y);
        sculpt::sculpt(&mut tile.heights, self.tool, &self.brush, hit, target, dt)
    }

    /// The editor panel.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            for tool in SculptTool::ALL {
                ui.selectable_value(&mut self.tool, tool, tool.name());
            }
        });
        ui.add(egui::Slider::new(&mut self.brush.radius, 1.0..=60.0).text("radius m"));
        ui.add(egui::Slider::new(&mut self.brush.strength, 0.5..=30.0).text("strength"));
        match self.hit {
            Some(p) => ui.label(format!("cursor: {:.1}, {:.1}, {:.1}", p.x, p.y, p.z)),
            None => ui.label("cursor: -"),
        };
    }
}
