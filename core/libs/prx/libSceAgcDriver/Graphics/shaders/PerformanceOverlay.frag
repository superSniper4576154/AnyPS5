#version 450

layout(push_constant) uniform Parameters {
    vec4 palette[7];
    vec2 extent;
} parameters;
layout(location = 0) flat in uint paletteIndex;
layout(location = 1) flat in uint shapeKind;
layout(location = 2) flat in vec4 geometry;
layout(location = 3) flat in float roundness;
layout(location = 0) out vec4 color;

void main() {
    uint index = paletteIndex & 0xFFu;
    vec4 base = index == 1u ? parameters.palette[1] : index == 2u ? parameters.palette[2] : index == 3u ? parameters.palette[3] : index == 4u ? parameters.palette[4] : index == 5u ? parameters.palette[5] : index == 6u ? parameters.palette[6] : parameters.palette[0];
    if (shapeKind == 0u && (paletteIndex & 0xFF00u) == 0u) {
        color = base;
        return;
    }
    vec2 p = gl_FragCoord.xy;
    float coverage = 1.0;
    if (shapeKind == 1u) {
        vec2 a = geometry.xy;
        vec2 ab = geometry.zw - a;
        float length2 = dot(ab, ab);
        float t = length2 > 0.0 ? clamp(dot(p - a, ab) / length2, 0.0, 1.0) : 0.0;
        coverage = clamp(roundness + 0.5 - length(p - a - t * ab), 0.0, 1.0);
    } else if (shapeKind == 2u) {
        vec2 center = (geometry.xy + geometry.zw) * 0.5;
        vec2 halfSize = (geometry.zw - geometry.xy) * 0.5;
        float r = min(roundness, min(halfSize.x, halfSize.y));
        vec2 q = abs(p - center) - halfSize + r;
        float edge = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
        coverage = clamp(0.5 - edge, 0.0, 1.0);
    } else if (shapeKind == 3u) {
        coverage = clamp((p.y - geometry.y) / max(geometry.w - geometry.y, 1.0), 0.0, 1.0);
    }
    float alpha = base.a * coverage * (1.0 - float((paletteIndex >> 8u) & 0xFFu) / 255.0);
    if (alpha <= 0.0) discard;
    color = vec4(base.rgb, alpha);
}
