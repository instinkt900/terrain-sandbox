// The far horizon: low detail, simple colours, sunk out of sight where real tiles are loaded.

struct Globals {
    // Camera-relative: transforms (world position - camera position) to clip space.
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    brush: vec4<f32>,
};
@group(0) @binding(0) var<uniform> globals: Globals;

// One texel per tile; 1 where the tile is loaded.
@group(1) @binding(0) var loaded_mask: texture_2d<f32>;

const TILE_SIZE: f32 = 256.0;
const HALF_WORLD_TILES: f32 = 32.0;
// How far to move a hidden vertex down: far below any terrain.
const SINK: f32 = 1000.0;

fn tile_loaded(world_xz: vec2<f32>) -> bool {
    let tile = vec2<i32>(floor(world_xz / TILE_SIZE + HALF_WORLD_TILES));
    let size = vec2<i32>(textureDimensions(loaded_mask));
    if any(tile < vec2<i32>(0)) || any(tile >= size) {
        return false;
    }
    return textureLoad(loaded_mask, tile, 0).r > 0.5;
}

// A vertex on a tile edge or corner belongs to up to four tiles. Hide it only if all of
// them are loaded: then the real terrain covers everything around it.
fn hidden(world_xz: vec2<f32>) -> bool {
    let d = 1.0; // one metre to each side: inside each tile that touches the vertex
    return tile_loaded(world_xz + vec2<f32>(-d, -d)) && tile_loaded(world_xz + vec2<f32>(d, -d))
        && tile_loaded(world_xz + vec2<f32>(-d, d)) && tile_loaded(world_xz + vec2<f32>(d, d));
}

struct VertexIn {
    @location(0) position: vec3<f32>, // world space
    @location(1) normal: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    var position = in.position;
    // Where real tiles are loaded, sink the horizon under them. The depth test then hides it.
    // (Cutting a hole with `discard` instead lets the sky show through at the edges.)
    if hidden(position.xz) {
        position.y -= SINK;
    }
    // Far away, f32 jitter of a few millimetres is invisible, so a plain subtraction is fine.
    let relative = position - globals.camera_pos.xyz;
    out.clip_position = globals.view_proj * vec4<f32>(relative, 1.0);
    out.world_pos = in.position;
    out.normal = in.normal;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let slope = 1.0 - n.y;
    // Roughly the average colours of the ground textures, so the change to real tiles is soft.
    let grass = vec3<f32>(0.16, 0.28, 0.08);
    let rock = vec3<f32>(0.33, 0.31, 0.28);
    let albedo = mix(grass, rock, smoothstep(0.15, 0.35, slope));
    let sun = max(dot(n, globals.sun_dir.xyz), 0.0) * vec3<f32>(1.0, 0.95, 0.85);
    let ambient = mix(vec3<f32>(0.10, 0.09, 0.08), vec3<f32>(0.25, 0.30, 0.40), n.y * 0.5 + 0.5);
    return vec4<f32>(albedo * (sun + ambient), 1.0);
}
