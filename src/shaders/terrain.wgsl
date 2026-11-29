struct Globals {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // xyz = direction *towards* the sun, normalised.
    sun_dir: vec4<f32>,
};
@group(0) @binding(0) var<uniform> globals: Globals;

struct VertexIn {
    @location(0) position: vec3<f32>,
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
    out.clip_position = globals.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.normal = in.normal;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal); // interpolation shortens normals
    let slope = 1.0 - n.y; // 0 = flat, 1 = vertical

    // Colour from slope: grass on flat ground, rock on steep ground.
    let grass = vec3<f32>(0.20, 0.35, 0.10);
    let rock = vec3<f32>(0.35, 0.32, 0.28);
    let albedo = mix(grass, rock, smoothstep(0.15, 0.35, slope));

    // Sun (Lambert) plus a sky/ground ambient term.
    let sun = max(dot(n, globals.sun_dir.xyz), 0.0) * vec3<f32>(1.0, 0.95, 0.85);
    let ambient = mix(vec3<f32>(0.10, 0.09, 0.08), vec3<f32>(0.25, 0.30, 0.40), n.y * 0.5 + 0.5);
    return vec4<f32>(albedo * (sun + ambient), 1.0);
}
