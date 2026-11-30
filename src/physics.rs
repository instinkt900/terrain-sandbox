//! Collision for walking: terrain heightfields, and a capsule character moved by Rapier's
//! kinematic character controller. No rigid-body simulation: the world does not move.

use std::collections::HashMap;

use glam::Vec3;
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::parry::shape::{HeightField, HeightFieldCellStatus};
use rapier3d::parry::utils::Array2;
use rapier3d::prelude::*;

use crate::objects::ObjectInstance;
use crate::objects::library::ModelLibrary;
use crate::terrain::heightmap::Heightmap;
use crate::terrain::tile::{TerrainTile, hole_bit};
use crate::world::TileCoord;
use crate::world::consts::{CHUNK_CELLS, HOLE_CELLS, TILE_SIZE};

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
    /// Centre of the capsule.
    pub position: Vec3,
    /// Vertical speed, m/s (gravity and jumps).
    pub vertical_speed: f32,
    pub grounded: bool,
    /// In water deep enough to swim.
    pub swimming: bool,
}

impl Character {
    /// Half the length of the capsule's straight part. Total height: 2 × (0.6 + 0.3) = 1.8 m.
    pub const HALF_HEIGHT: f32 = 0.6;
    pub const RADIUS: f32 = 0.3;
    pub const EYE_HEIGHT: f32 = 0.7; // above the centre

    /// A character standing with its feet at `feet`.
    pub fn standing_at(feet: Vec3) -> Self {
        let centre = feet + Vec3::Y * (Self::HALF_HEIGHT + Self::RADIUS + 0.05);
        Self {
            position: centre,
            vertical_speed: 0.0,
            grounded: false,
            swimming: false,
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
    /// Object colliders of each tile.
    objects: HashMap<TileCoord, Vec<ColliderHandle>>,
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
            objects: HashMap::new(),
            modified: Vec::new(),
            removed: Vec::new(),
            controller,
        }
    }
}

impl Physics {
    /// Add or replace a tile's ground collider. `holes` is the tile's hole mask per chunk
    /// (see `TerrainTile::holes`): the heightfield has no triangles there, so you fall through.
    pub fn set_tile(&mut self, coord: TileCoord, heights: &Heightmap, holes: &[u64]) {
        self.remove_tile_ground(coord);
        let n = heights.size;
        // Rapier's heightfield: rows go along z, columns along x, and it is centred on its origin.
        let grid = Array2::from_fn(n, n, |row, col| heights.get(col as isize, row as isize));
        let mut field = HeightField::new(grid, Vector::new(TILE_SIZE, 1.0, TILE_SIZE));
        // Each hole cell is 2 × 2 heightfield cells (1 m each). Remove both triangles of each.
        let per = CHUNK_CELLS / HOLE_CELLS;
        for (index, &mask) in holes.iter().enumerate() {
            if mask == 0 {
                continue;
            }
            let (cx, cz) = TerrainTile::chunk_coords(index);
            for hz in 0..HOLE_CELLS {
                for hx in 0..HOLE_CELLS {
                    if mask & hole_bit(hx, hz) == 0 {
                        continue;
                    }
                    for dz in 0..per {
                        for dx in 0..per {
                            let row = cz * CHUNK_CELLS + hz * per + dz;
                            let col = cx * CHUNK_CELLS + hx * per + dx;
                            field.set_cell_status(row, col, HeightFieldCellStatus::CELL_REMOVED);
                        }
                    }
                }
            }
        }
        let (ox, oz) = coord.origin();
        let centre = Vec3::new(ox + TILE_SIZE * 0.5, 0.0, oz + TILE_SIZE * 0.5);
        let collider = ColliderBuilder::new(SharedShape::new(field))
            .translation(to_rapier(centre))
            .build();
        let handle = self.colliders.insert(collider);
        self.modified.push(handle);
        self.tiles.insert(coord, handle);
    }

    fn remove_tile_ground(&mut self, coord: TileCoord) {
        if let Some(handle) = self.tiles.remove(&coord) {
            self.remove_collider(handle);
        }
    }

    /// Remove a tile's ground and object colliders.
    pub fn remove_tile(&mut self, coord: TileCoord) {
        self.remove_tile_ground(coord);
        for handle in self.objects.remove(&coord).unwrap_or_default() {
            self.remove_collider(handle);
        }
    }

    fn remove_collider(&mut self, handle: ColliderHandle) {
        self.colliders.remove(
            handle,
            &mut self.islands,
            &mut self.bodies,
            &mut self.soft_bodies,
            false,
        );
        self.removed.push(handle);
    }

    /// Replace a tile's object colliders. Positions in `objects` are in tile space.
    pub fn set_tile_objects(
        &mut self,
        coord: TileCoord,
        objects: &[ObjectInstance],
        library: &ModelLibrary,
    ) {
        for handle in self.objects.remove(&coord).unwrap_or_default() {
            self.remove_collider(handle);
        }
        let (ox, oz) = coord.origin();
        let mut handles = Vec::new();
        for object in objects {
            let [x, y, z] = object.position;
            let position = Vec3::new(ox + x, y, oz + z);
            if let Some(collider) = object_collider(object, position, library) {
                let handle = self.colliders.insert(collider);
                self.modified.push(handle);
                handles.push(handle);
            }
        }
        self.objects.insert(coord, handles);
    }

    pub fn object_collider_count(&self) -> usize {
        self.objects.values().map(Vec::len).sum()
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
    /// `water` is the water surface height here, if any: deep enough, the character swims.
    pub fn move_character(
        &mut self,
        character: &mut Character,
        walk: Vec3,
        jump: bool,
        dt: f32,
        water: Option<f32>,
    ) {
        self.flush();
        const GRAVITY: f32 = 9.81;
        const JUMP_SPEED: f32 = 5.0;
        // Swimming when the chest (the capsule's centre) is under the surface.
        character.swimming = water.is_some_and(|level| character.position.y < level);
        let mut walk = walk;
        if character.swimming {
            // No gravity: sink slowly, or swim up with Space, but not out of the water.
            let level = water.unwrap();
            let below = level - character.position.y;
            character.vertical_speed = if jump && below > 0.2 { 2.0 } else { -0.5 };
            walk *= 0.5;
        } else {
            if character.grounded {
                character.vertical_speed = if jump { JUMP_SPEED } else { 0.0 };
            }
            character.vertical_speed -= GRAVITY * dt;
        }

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

/// A simple collision shape for an object, from its model name:
/// - trees: a cylinder for the trunk only, so you can walk under the branches,
/// - bushes: nothing, you walk through them,
/// - caves: their exact triangles,
/// - everything else: the convex hull of the model (a shrink-wrap around its vertices).
fn object_collider(
    object: &ObjectInstance,
    position: Vec3,
    library: &ModelLibrary,
) -> Option<Collider> {
    let s = object.scale;
    if object.model.contains("bush") {
        return None;
    }
    let rotation = glam::Quat::from_rotation_y(object.yaw);
    if object.model.contains("cave") {
        // A cave must collide with exactly its triangles: you walk on the floor inside it.
        // (A convex hull would fill the tunnel.)
        let mesh = &library.meshes[library.index_of(&object.model)?];
        let points = mesh
            .vertices
            .iter()
            .map(|v| to_rapier(rotation * (Vec3::from(v.position) * s)))
            .collect();
        let triangles = mesh.indices.chunks(3).map(|t| [t[0], t[1], t[2]]).collect();
        return Some(
            ColliderBuilder::trimesh(points, triangles)
                .ok()?
                .translation(to_rapier(position))
                .build(),
        );
    }
    if object.model.contains("tree") {
        let (half_height, radius) = (1.5 * s, 0.3 * s);
        let center = position + Vec3::Y * half_height;
        return Some(
            ColliderBuilder::cylinder(half_height, radius)
                .translation(to_rapier(center))
                .build(),
        );
    }
    let mesh = &library.meshes[library.index_of(&object.model)?];
    let points: Vec<Vector> = mesh
        .vertices
        .iter()
        .map(|v| to_rapier(rotation * (Vec3::from(v.position) * s)))
        .collect();
    Some(
        ColliderBuilder::convex_hull(&points)?
            .translation(to_rapier(position))
            .build(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::consts::{TILE_VERTS, VERTEX_SPACING};

    const HOME: TileCoord = TileCoord { x: 0, z: 0 };

    fn physics_with(heights: Heightmap) -> Physics {
        let mut physics = Physics::default();
        physics.set_tile(HOME, &heights, &[0; 256]);
        physics
    }

    /// Run the character for `seconds`, walking with `walk`.
    fn simulate(physics: &mut Physics, character: &mut Character, walk: Vec3, seconds: f32) {
        let dt = 1.0 / 60.0;
        for _ in 0..(seconds / dt) as usize {
            physics.move_character(character, walk, false, dt, None);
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
    fn character_swims_up_and_sinks_slowly() {
        // A lake bed 10 m down, water at 0.
        let mut physics =
            physics_with(Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |_, _| -10.0));
        let mut character = Character::standing_at(Vec3::new(100.0, -2.0, 100.0));
        let dt = 1.0 / 60.0;
        for _ in 0..60 {
            physics.move_character(&mut character, Vec3::ZERO, false, dt, Some(0.0));
        }
        assert!(character.swimming);
        assert!(
            character.position.y > -3.5,
            "sank to {} in a second: too fast",
            character.position.y
        );
        for _ in 0..240 {
            physics.move_character(&mut character, Vec3::ZERO, true, dt, Some(0.0));
        }
        assert!(
            (-0.6..0.1).contains(&character.position.y),
            "swam to {}",
            character.position.y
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
    fn trees_and_rocks_block_bushes_do_not() {
        let mut library = ModelLibrary::default();
        library.add("rock".into(), crate::objects::shapes::rock());
        let mut physics = physics_with(Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |_, _| 0.0));
        let object = |model: &str, x: f32| ObjectInstance {
            model: model.into(),
            position: [x, 0.0, 100.0],
            yaw: 0.0,
            scale: 1.0,
        };
        let objects = [
            object("tree_pine", 50.0),
            object("rock", 80.0),
            object("bush", 110.0),
        ];
        physics.set_tile_objects(HOME, &objects, &library);
        assert_eq!(physics.object_collider_count(), 2);

        let down = |physics: &mut Physics, x: f32| {
            physics.cast_ray(Vec3::new(x, 10.0, 100.0), Vec3::NEG_Y, 20.0)
        };
        assert!(
            down(&mut physics, 50.0).unwrap() < 8.0,
            "hits the trunk top, not the ground"
        );
        assert!(down(&mut physics, 80.0).unwrap() < 9.9, "hits the rock");
        assert!(
            (down(&mut physics, 110.0).unwrap() - 10.0).abs() < 0.01,
            "goes through the bush"
        );

        physics.remove_tile(HOME);
        assert_eq!(physics.object_collider_count(), 0);
    }

    #[test]
    fn character_falls_through_a_hole() {
        let mut physics = Physics::default();
        let mut holes = vec![0u64; 256];
        // Hole cells (2..6, 2..6) of chunk (6, 6): an 8 m square from x, z = 100 to 108.
        for hz in 2..6 {
            for hx in 2..6 {
                holes[TerrainTile::chunk_index(6, 6)] |= hole_bit(hx, hz);
            }
        }
        physics.set_tile(HOME, &Heightmap::flat(TILE_VERTS, VERTEX_SPACING), &holes);
        let mut over_hole = Character::standing_at(Vec3::new(104.0, 0.0, 104.0));
        let mut beside = Character::standing_at(Vec3::new(120.0, 0.0, 104.0));
        simulate(&mut physics, &mut over_hole, Vec3::ZERO, 1.0);
        simulate(&mut physics, &mut beside, Vec3::ZERO, 1.0);
        assert!(
            over_hole.position.y < -3.0,
            "fell to {}",
            over_hole.position.y
        );
        assert!(beside.grounded && beside.feet().y.abs() < 0.1);
    }

    /// The whole idea of the chapter: a hole in the ground, a cave model over it, and the
    /// character walks from the grass down into the cave.
    #[test]
    fn character_walks_into_a_cave() {
        let mut library = ModelLibrary::default();
        library.add(
            "cave_entrance".into(),
            crate::objects::shapes::cave_entrance(),
        );
        // Flat ground at 0. The cave mouth at (99, 0, 100), the tunnel going towards -z.
        let mut holes = vec![0u64; 256];
        // Holes over the tunnel only: x 96..102 (the tunnel's 6 m), from the mouth back 14 m.
        // A hole outside the tunnel would be a pit with no floor.
        for z in 86..100 {
            for x in 96..102 {
                let (cx, cz) = (x / 16, z / 16);
                let (hx, hz) = ((x % 16) / 2, (z % 16) / 2);
                holes[TerrainTile::chunk_index(cx, cz)] |= hole_bit(hx, hz);
            }
        }
        let mut physics = Physics::default();
        physics.set_tile(HOME, &Heightmap::flat(TILE_VERTS, VERTEX_SPACING), &holes);
        let cave = ObjectInstance {
            model: "cave_entrance".into(),
            position: [99.0, 0.0, 100.0],
            yaw: 0.0,
            scale: 1.0,
        };
        physics.set_tile_objects(HOME, &[cave], &library);

        let mut character = Character::standing_at(Vec3::new(99.0, 0.0, 108.0));
        simulate(&mut physics, &mut character, Vec3::ZERO, 0.5);
        simulate(&mut physics, &mut character, Vec3::new(0.0, 0.0, -3.0), 8.0);
        eprintln!(
            "cave walk ended at {} grounded {}",
            character.position, character.grounded
        );
        // 8 s at 3 m/s: well inside. The floor there is below the ground.
        assert!(
            character.position.z < 90.0,
            "stopped at z = {}",
            character.position.z
        );
        assert!(character.feet().y < -2.0, "feet at {}", character.feet().y);
        assert!(
            character.grounded,
            "standing on the cave floor, not falling"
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
