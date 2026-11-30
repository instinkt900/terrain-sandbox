//! Collision for walking: terrain heightfields, and a capsule character moved by Rapier's
//! kinematic character controller. No rigid-body simulation: the world does not move.

use std::collections::HashMap;

use glam::Vec3;
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::parry::utils::Array2;
use rapier3d::prelude::*;

use crate::terrain::heightmap::Heightmap;
use crate::world::TileCoord;
use crate::world::consts::TILE_SIZE;

/// Rapier uses its own copy of glam (an older version, through the `glamx` crate), so its `Vec3`
/// is a different type from ours. These two functions convert between them.
pub fn to_rapier(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

pub fn from_rapier(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// The walking character: a capsule standing upright.
#[derive(Clone, Copy, Debug)]
pub struct Character {
    /// Center of the capsule.
    pub position: Vec3,
    /// Vertical speed, m/s (gravity and jumps).
    pub vertical_speed: f32,
    pub grounded: bool,
}

impl Character {
    /// Half the length of the capsule's straight part. Total height: 2 × (0.6 + 0.3) = 1.8 m.
    pub const HALF_HEIGHT: f32 = 0.6;
    pub const RADIUS: f32 = 0.3;
    pub const EYE_HEIGHT: f32 = 0.7; // above the center

    /// A character standing with its feet at `feet`.
    pub fn standing_at(feet: Vec3) -> Self {
        let center = feet + Vec3::Y * (Self::HALF_HEIGHT + Self::RADIUS + 0.05);
        Self {
            position: center,
            vertical_speed: 0.0,
            grounded: false,
        }
    }

    pub fn feet(&self) -> Vec3 {
        self.position - Vec3::Y * (Self::HALF_HEIGHT + Self::RADIUS)
    }
}

pub struct Physics {
    // Rapier wants all its sets, even the ones we leave empty (no moving bodies here).
    bodies: RigidBodySet,
    soft_bodies: SoftBodySet,
    islands: IslandManager,
    colliders: ColliderSet,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    params: IntegrationParameters,
    tiles: HashMap<TileCoord, ColliderHandle>,
    /// Changes since the last `flush`, for the broad phase.
    modified: Vec<ColliderHandle>,
    removed: Vec<ColliderHandle>,
    controller: KinematicCharacterController,
}

impl Default for Physics {
    fn default() -> Self {
        let controller = KinematicCharacterController {
            up: Vector::Y,
            // Keep a small gap to the ground; it makes the sliding stable.
            offset: CharacterLength::Absolute(0.02),
            slide: true,
            // Step up small ledges (up to 0.4 m) instead of stopping at them.
            autostep: Some(CharacterAutostep {
                max_height: CharacterLength::Absolute(0.4),
                min_width: CharacterLength::Absolute(0.2),
                include_dynamic_bodies: false,
            }),
            max_slope_climb_angle: 45f32.to_radians(),
            min_slope_slide_angle: 50f32.to_radians(),
            // Stay on the ground when walking down a slope, instead of flying off small bumps.
            snap_to_ground: Some(CharacterLength::Absolute(0.5)),
            ..Default::default()
        };
        Self {
            bodies: RigidBodySet::new(),
            soft_bodies: SoftBodySet::default(),
            islands: IslandManager::new(),
            colliders: ColliderSet::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            params: IntegrationParameters::default(),
            tiles: HashMap::new(),
            modified: Vec::new(),
            removed: Vec::new(),
            controller,
        }
    }
}

impl Physics {
    /// Add or replace a tile's ground collider.
    pub fn set_tile(&mut self, coord: TileCoord, heights: &Heightmap) {
        self.remove_tile(coord);
        let n = heights.size;
        // Rapier's heightfield: rows go along z, columns along x, and it is centered on its origin.
        let grid = Array2::from_fn(n, n, |row, col| heights.get(col as isize, row as isize));
        let (ox, oz) = coord.origin();
        let center = Vec3::new(ox + TILE_SIZE * 0.5, 0.0, oz + TILE_SIZE * 0.5);
        let collider = ColliderBuilder::heightfield(grid, Vector::new(TILE_SIZE, 1.0, TILE_SIZE))
            .translation(to_rapier(center))
            .build();
        let handle = self.colliders.insert(collider);
        self.modified.push(handle);
        self.tiles.insert(coord, handle);
    }

    pub fn remove_tile(&mut self, coord: TileCoord) {
        if let Some(handle) = self.tiles.remove(&coord) {
            self.colliders.remove(
                handle,
                &mut self.islands,
                &mut self.bodies,
                &mut self.soft_bodies,
                false,
            );
            self.removed.push(handle);
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Tell the broad phase (the acceleration structure for queries) about added and removed
    /// colliders. Queries only see colliders that went through here.
    fn flush(&mut self) {
        if self.modified.is_empty() && self.removed.is_empty() {
            return;
        }
        let mut events = Vec::new();
        self.broad_phase.update(
            &self.params,
            &self.colliders,
            &self.bodies,
            &self.modified,
            &self.removed,
            &mut events,
        );
        self.modified.clear();
        self.removed.clear();
    }

    /// Move the character by `walk` (horizontal, m/s) for `dt` seconds, with gravity.
    /// The controller slides along walls, climbs steps and stops on steep slopes.
    pub fn move_character(&mut self, character: &mut Character, walk: Vec3, jump: bool, dt: f32) {
        self.flush();
        const GRAVITY: f32 = 9.81;
        const JUMP_SPEED: f32 = 5.0;
        if character.grounded {
            character.vertical_speed = if jump { JUMP_SPEED } else { 0.0 };
        }
        character.vertical_speed -= GRAVITY * dt;

        let desired = Vec3::new(walk.x, 0.0, walk.z) * dt + Vec3::Y * character.vertical_speed * dt;
        let shape = Capsule::new_y(Character::HALF_HEIGHT, Character::RADIUS);
        let pose = Pose::from_translation(to_rapier(character.position));
        let queries = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            QueryFilter::default(),
        );
        let movement =
            self.controller
                .move_shape(dt, &queries, &shape, &pose, to_rapier(desired), |_| {});
        character.position += from_rapier(movement.translation);
        character.grounded = movement.grounded;
    }

    /// Distance along a ray to the first collider, if any within `max`.
    pub fn cast_ray(&mut self, origin: Vec3, dir: Vec3, max: f32) -> Option<f32> {
        self.flush();
        let queries = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            QueryFilter::default(),
        );
        let ray = Ray::new(to_rapier(origin), to_rapier(dir));
        queries
            .cast_ray(&ray, max, true)
            .map(|(_, distance)| distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::consts::{TILE_VERTS, VERTEX_SPACING};

    const HOME: TileCoord = TileCoord { x: 0, z: 0 };

    fn physics_with(heights: Heightmap) -> Physics {
        let mut physics = Physics::default();
        physics.set_tile(HOME, &heights);
        physics
    }

    /// Run the character for `seconds`, walking with `walk`.
    fn simulate(physics: &mut Physics, character: &mut Character, walk: Vec3, seconds: f32) {
        let dt = 1.0 / 60.0;
        for _ in 0..(seconds / dt) as usize {
            physics.move_character(character, walk, false, dt);
        }
    }

    #[test]
    fn character_falls_and_lands_on_the_ground() {
        let mut physics = physics_with(Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |_, _| 10.0));
        let mut character = Character::standing_at(Vec3::new(100.0, 30.0, 100.0));
        simulate(&mut physics, &mut character, Vec3::ZERO, 3.0);
        assert!(character.grounded);
        assert!(
            (character.feet().y - 10.0).abs() < 0.1,
            "feet at {}",
            character.feet().y
        );
    }

    #[test]
    fn character_walks_up_a_gentle_slope() {
        // 20 % slope rising along +x.
        let mut physics = physics_with(Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |x, _| {
            x * 0.2
        }));
        let mut character = Character::standing_at(Vec3::new(50.0, 10.5, 100.0));
        simulate(&mut physics, &mut character, Vec3::ZERO, 1.0);
        simulate(&mut physics, &mut character, Vec3::new(4.0, 0.0, 0.0), 5.0);
        assert!(
            character.position.x > 65.0,
            "walked to x = {}",
            character.position.x
        );
        let ground = 0.2 * character.position.x;
        assert!(
            (character.feet().y - ground).abs() < 0.3,
            "feet {} vs ground {ground}",
            character.feet().y
        );
    }

    #[test]
    fn character_is_stopped_by_a_cliff() {
        // A 20 m cliff at x = 120.
        let cliff = |x: f32, _z: f32| if x < 120.0 { 0.0 } else { 20.0 };
        let mut physics = physics_with(Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, cliff));
        let mut character = Character::standing_at(Vec3::new(100.0, 0.0, 100.0));
        simulate(&mut physics, &mut character, Vec3::ZERO, 0.5);
        simulate(&mut physics, &mut character, Vec3::new(5.0, 0.0, 0.0), 8.0);
        assert!(
            character.position.x < 120.0,
            "walked through the cliff to x = {}",
            character.position.x
        );
        assert!(
            character.feet().y < 1.0,
            "climbed the cliff: feet at {}",
            character.feet().y
        );
    }

    #[test]
    fn ray_hits_the_tile_and_misses_after_removal() {
        let mut physics = physics_with(Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |_, _| 5.0));
        let hit = physics.cast_ray(Vec3::new(40.0, 50.0, 40.0), Vec3::NEG_Y, 100.0);
        assert!((hit.unwrap() - 45.0).abs() < 0.01);
        physics.remove_tile(HOME);
        assert_eq!(physics.tile_count(), 0);
        assert!(
            physics
                .cast_ray(Vec3::new(40.0, 50.0, 40.0), Vec3::NEG_Y, 100.0)
                .is_none()
        );
    }
}
