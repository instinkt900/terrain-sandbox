//! Placed objects ("doodads" in WoW): trees, rocks, props.

pub mod glb;
pub mod library;
pub mod mesh;
pub mod pass;
pub mod scatter;
pub mod shapes;

use serde::{Deserialize, Serialize};

/// One placed object. Positions are in tile space, like the tile's heights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObjectInstance {
    /// Model name: the file name in `assets/models` without `.glb`.
    pub model: String,
    pub position: [f32; 3],
    /// Turn around the vertical axis, radians.
    pub yaw: f32,
    pub scale: f32,
}
