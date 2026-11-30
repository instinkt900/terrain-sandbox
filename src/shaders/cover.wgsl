// Ground cover: small instanced plants that sway in the wind.

#include "common.wgsl"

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
    @location(2) relative: vec3<f32>,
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
    let relative = local + in.offset_yaw.xyz;
    out.clip_position = globals.view_proj * vec4<f32>(relative, 1.0);
    out.relative = relative;
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return vec4<f32>(apply_fog(shade(weathered(in.color, normalize(in.normal)), normalize(in.normal), in.relative), in.relative), 1.0);
}
