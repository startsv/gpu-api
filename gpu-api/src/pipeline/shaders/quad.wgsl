struct Globals {
    transform: mat4x4<f32>,
    scale: f32,
    _padding: f32,
    viewport_offset: vec2<f32>,
    // 64 * vec4<f32> = 128 packed vec2<f32> scroll offsets (16-byte aligned)
    scroll_offsets: array<vec4<f32>, 64>,
}

@group(0) @binding(0) var<uniform> globals: Globals;

fn rounded_box_sdf(p: vec2<f32>, size: vec2<f32>, corners: vec4<f32>) -> f32 {
    var box_half = select(corners.yz, corners.xw, p.x > 0.0);
    var corner = select(box_half.y, box_half.x, p.y > 0.0);
    var q = abs(p) - size + corner;
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2(0.0))) - corner;
}

fn get_scroll_offset(scroll_id: u32) -> vec2<f32> {
    let packed = globals.scroll_offsets[scroll_id >> 1u];
    return select(packed.xy, packed.zw, (scroll_id & 1u) == 1u);
}
