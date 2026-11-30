// Ground cover: small instanced plants that sway in the wind.

struct Globals {
    // Camera-relative: transforms (world position - camera position) to clip space.
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    brush: vec4<f32>,
    // x = time in seconds, y = wind strength (0..1), zw = wind direction (x, z).
    time_wind: vec4<f32>,
};
@group(0) @binding(0) var<uniform> globals: Globals;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) offset_yaw: vec4<f32>, // xyz = position relative to the camera, w = yaw
    @location(4) scale_phase: vec4<f32>, // x = scale, y = wind phase
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
};

fn rotate_y(v: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let scale = in.scale_phase.x;
    var local = rotate_y(in.position * scale, in.offset_yaw.w);

    // Wind: the higher the vertex, the further it bends. A slow wave runs across the ground
    // (from the world position), plus each plant's own phase, so the plants do not move together.
    let time = globals.time_wind.x;
    let strength = globals.time_wind.y;
    let wind_dir = vec3<f32>(globals.time_wind.z, 0.0, globals.time_wind.w);
    let world_xz = in.offset_yaw.xz + globals.camera_pos.xz;
    let wave = sin(time * 1.7 + dot(world_xz, vec2<f32>(0.21, 0.13)) + in.scale_phase.y);
    let gust = 0.6 + 0.4 * sin(time * 0.31 + world_xz.x * 0.02);
    let bend = in.position.y * in.position.y * 1.5; // 0 at the root
    local += wind_dir * (wave * 0.5 + 0.5) * gust * strength * bend * scale;

    var out: VertexOut;
    out.clip_position = globals.view_proj * vec4<f32>(local + in.offset_yaw.xyz, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let sun = max(dot(n, globals.sun_dir.xyz), 0.0) * vec3<f32>(1.0, 0.95, 0.85);
    let ambient = vec3<f32>(0.25, 0.30, 0.40);
    return vec4<f32>(in.color * (sun + ambient), 1.0);
}
