#version 450

layout(location = 0) in ivec4 area;
layout(location = 1) in uint color;
layout(location = 2) in uint shape;
layout(location = 3) in ivec4 points;
layout(location = 4) in int radius;
layout(push_constant) uniform Parameters {
    vec4 palette[7];
    vec2 extent;
} parameters;
layout(location = 0) flat out uint paletteIndex;
layout(location = 1) flat out uint shapeKind;
layout(location = 2) flat out vec4 geometry;
layout(location = 3) flat out float roundness;

void main() {
    vec2 corner = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
    vec2 pixel = vec2(area.xy) + corner * vec2(area.zw);
    gl_Position = vec4(pixel / parameters.extent * 2.0 - 1.0, 0.0, 1.0);
    paletteIndex = color;
    shapeKind = shape;
    geometry = vec4(points) / 16.0;
    roundness = float(radius) / 16.0;
}
