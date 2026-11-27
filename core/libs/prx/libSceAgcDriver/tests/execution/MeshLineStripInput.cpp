#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "../MeshGeometryFixture.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 64;
using Image = std::array<std::byte, Width * Height * 4>;
alignas(256) Image Pixels{};
alignas(256) constexpr std::array<std::uint16_t, 4> Indices{0, 1, 2, 3};
alignas(256) constexpr std::array<std::uint16_t, 5> RestartIndices{0, 1, 0xffff, 2, 3};
alignas(256) constexpr std::array<std::array<float, 8>, 8> Vertices{{
    {-0.9f, -0.8f, 0, 1, 1, 0, 0, 1}, {-0.3f, -0.8f, 0, 1, 0, 1, 0, 1}, {0.3f, -0.8f, 0, 1, 0, 0, 1, 1}, {0.9f, -0.8f, 0, 1, 1, 1, 0, 1},
    {-0.6f, 0.8f, 0, 1, 0, 1, 1, 1}, {0.0f, 0.8f, 0, 1, 1, 1, 1, 1}, {0.6f, 0.8f, 0, 1, 1, 0, 1, 1}, {1.2f, 0.8f, 0, 1, 1, 1, 1, 1}
}};
alignas(256) constexpr std::array<std::uint32_t, 7> FlatPixelCode{0xc8120002u, 0xc8160102u, 0xc81a0202u, 0xc81e0302u, 0xf800180fu, 0x07060504u, 0xbf810000u};

constexpr std::array<std::uint32_t, 3> LoadBufferDescriptor{0xf4080204u, 0xfa000000u, 0xbf8cc07fu};
constexpr std::size_t GeometryBranch = 30;
constexpr std::size_t ThirdOffset = 34;
constexpr std::size_t ApexFetch = 43;
static_assert(AgcDriver::Test::MeshGeometryCode[GeometryBranch] == 0xbf88002eu && AgcDriver::Test::MeshGeometryCode[ThirdOffset] == 0x361a02ffu && AgcDriver::Test::MeshGeometryCode[ApexFetch - 1u] == 0xbf8cc07fu && AgcDriver::Test::MeshGeometryCode[ApexFetch] == 0xe0382000u);
alignas(256) constexpr auto GeometryCode = [] {
    const auto& fixture = AgcDriver::Test::MeshGeometryCode;
    std::array<std::uint32_t, LoadBufferDescriptor.size() + AgcDriver::Test::MeshGeometryCode.size() + 1u> code{};
    auto out = std::copy(LoadBufferDescriptor.begin(), LoadBufferDescriptor.end(), code.begin());
    out = std::copy(fixture.begin(), fixture.begin() + ApexFetch, out);
    *out++ = 0x4a1a1a84u;
    std::copy(fixture.begin() + ApexFetch, fixture.end(), out);
    code[LoadBufferDescriptor.size() + GeometryBranch] = 0xbf88002fu;
    code[LoadBufferDescriptor.size() + ThirdOffset] = 0x361a00ffu;
    return code;
}();

alignas(16) std::array<std::uint32_t, 4> Descriptor{};

struct Header {
    Shader shader{};
    ShaderUserData users{};
};

Header GeometryHeader{};
Header PixelHeader{};

void Register(Header& header, const std::uint32_t* code, std::size_t size, std::uint8_t type) {
    header.shader.file_header = 0x34333231u;
    header.shader.version = 0x18u;
    header.shader.header_size = sizeof(header);
    header.shader.shader_size = static_cast<std::uint32_t>(size);
    header.shader.code = code;
    header.shader.type = type;
    header.shader.user_data = &header.users;
    AgcDriverRegisterShader_nid_postfix(&header.shader);
}

void Write(std::vector<std::uint32_t>& commands, std::uint32_t opcode, std::uint32_t offset, std::uint32_t value) {
    commands.insert(commands.end(), {0xc0010000u | (opcode << 8u), offset, value});
}

Image Draw(std::uint32_t primitive, std::span<const std::uint16_t> indices, bool restart, bool last) {
    Pixels.fill(std::byte{0});
    const auto color = reinterpret_cast<std::uintptr_t>(Pixels.data());
    const auto geometry = reinterpret_cast<std::uintptr_t>(GeometryCode.data());
    const auto pixel = reinterpret_cast<std::uintptr_t>(FlatPixelCode.data());
    const auto table = reinterpret_cast<std::uintptr_t>(Descriptor.data());
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> context{
        {0x2d5, 0x2030}, {0x1ff, 12}, {0x2ce, 3}, {0x29b, 2}, {0x2ab, 4}, {0x260, 0},
        {0x1b6, 1}, {0x1b3, 2}, {0x1b4, 2}, {0x191, 0x400u},
        {0x207, 0}, {0x200, 0}, {0x203, 0x800},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x292, 2}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff}, {0x8c, 0xa},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240u | (last ? 1u << 19u : 0u)},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28028},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Height - 1u) << 14u) | (Width - 1u)},
        {0x3b8, 0x9000000}, {0x1e0, 0}, {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
        {0x90, 0x80000000}, {0x91, (Height << 16u) | Width},
        {0x94, 0x80000000}, {0x95, (Height << 16u) | Width},
        {0x318, static_cast<std::uint32_t>(color >> 8u)}, {0x390, static_cast<std::uint32_t>(color >> 40u)},
        {0x10f, std::bit_cast<std::uint32_t>(32.0f)}, {0x110, std::bit_cast<std::uint32_t>(32.0f)},
        {0x111, std::bit_cast<std::uint32_t>(32.0f)}, {0x112, std::bit_cast<std::uint32_t>(32.0f)},
        {0x113, std::bit_cast<std::uint32_t>(1.0f)}, {0x114, 0},
        {0xb4, 0}, {0xb5, std::bit_cast<std::uint32_t>(1.0f)}
    };
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> shaders{
        {0xc8, static_cast<std::uint32_t>(geometry >> 8u)}, {0xc9, static_cast<std::uint32_t>(geometry >> 40u)},
        {0x8a, 0x600c0000u}, {0x8b, (8u << 19u) | (3u << 16u) | (2u << 1u)},
        {0x8c, static_cast<std::uint32_t>(table)}, {0x8d, static_cast<std::uint32_t>(table >> 32u)},
        {0x8, static_cast<std::uint32_t>(pixel >> 8u)}, {0x9, static_cast<std::uint32_t>(pixel >> 40u)}, {0xb, 0}
    };
    std::vector<std::uint32_t> commands;
    Write(commands, 0x79, 0x242, primitive);
    Write(commands, 0x79, 0x24b, restart ? 1u : 0u);
    if (restart) Write(commands, 0x69, 0x103, 0xffffu);
    Write(commands, 0x79, 0x25b, (12u << 9u) | 2u);
    for (const auto& [offset, value] : context) Write(commands, 0x69, offset, value);
    for (const auto& [offset, value] : shaders) Write(commands, 0x76, offset, value);
    commands.insert(commands.end(), {0xc0002a00u, 0u});
    const auto address = reinterpret_cast<std::uintptr_t>(indices.data());
    const auto count = static_cast<std::uint32_t>(indices.size());
    commands.insert(commands.end(), {0xc0042700u, count, static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), count, 0u});
    Packet packet{commands.data(), static_cast<std::uint32_t>(commands.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&packet) == 0, "mesh submission failed");
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(color, Pixels.size());
    return Pixels;
}

unsigned Channel(const Image& image, std::uint32_t x, std::uint32_t y, std::uint32_t channel) {
    return std::to_integer<unsigned>(image[(y * Width + x) * 4u + channel]);
}

using Color = std::array<unsigned, 4>;
constexpr Color Empty{0u, 0u, 0u, 0u};

void CheckTriangle(const Image& image, std::uint32_t line, const Color& expected, const std::string& what) {
    const std::uint32_t middle = 12u + line * 19u + line / 2u;
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 4> pixels{{{middle - 3u, 16u}, {middle, 16u}, {middle + 3u, 16u}, {middle, 30u}}};
    for (const auto& [x, y] : pixels) {
        for (std::uint32_t channel = 0; channel < 4; ++channel) {
            Require(Channel(image, x, y, channel) == expected[channel], what + ", line " + std::to_string(line) + ": pixel (" + std::to_string(x) + ", " + std::to_string(y) + ") channel " + std::to_string(channel) + " is " + std::to_string(Channel(image, x, y, channel)) + ", expected " + std::to_string(expected[channel]));
        }
    }
}

void CheckOutside(const Image& image, const std::string& what) {
    for (const auto& [x, y] : std::array<std::pair<std::uint32_t, std::uint32_t>, 3>{{{22u, 50u}, {41u, 50u}, {32u, 2u}}}) {
        Require(Channel(image, x, y, 3) == 0, what + ": the draw wrote pixel (" + std::to_string(x) + ", " + std::to_string(y) + ") outside its triangles");
    }
}

constexpr Color Red{255u, 0u, 0u, 255u};
constexpr Color Green{0u, 255u, 0u, 255u};
constexpr Color Blue{0u, 0u, 255u, 255u};
constexpr Color Cyan{0u, 255u, 255u, 255u};
constexpr Color White{255u, 255u, 255u, 255u};
constexpr Color Magenta{255u, 0u, 255u, 255u};

void LineStrip() {
    const auto image = Draw(3u, Indices, false, false);
    const std::string what = "a four-vertex line strip into a geometry program";
    CheckTriangle(image, 0u, Red, what);
    CheckTriangle(image, 1u, Green, what);
    CheckTriangle(image, 2u, Blue, what);
    CheckOutside(image, what);
}

void LineList() {
    const auto image = Draw(2u, Indices, false, false);
    const std::string what = "a four-vertex line list into a geometry program";
    CheckTriangle(image, 0u, Red, what);
    CheckTriangle(image, 1u, Empty, what);
    CheckTriangle(image, 2u, Blue, what);
    CheckOutside(image, what);
}

void RestartedLineStrip() {
    const auto image = Draw(3u, RestartIndices, true, false);
    const std::string what = "a line strip split by a restart into a geometry program";
    CheckTriangle(image, 0u, Red, what);
    CheckTriangle(image, 1u, Empty, what);
    CheckTriangle(image, 2u, Blue, what);
    CheckOutside(image, what);
}

void LastProvokingLineStrip() {
    const auto image = Draw(3u, Indices, false, true);
    const std::string what = "a line strip into a geometry program with the last provoking vertex";
    CheckTriangle(image, 0u, Cyan, what);
    CheckTriangle(image, 1u, White, what);
    CheckTriangle(image, 2u, Magenta, what);
    CheckOutside(image, what);
}

}

int main() {
    try {
        bool last = false;
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
            if (!TargetHasCapability(device->Target(), spv::CapabilityMeshShadingEXT)) {
                std::puts("skipped, the device has no VK_EXT_mesh_shader");
                return VulkanTestSkipped;
            }
            if (device->DeviceName().starts_with("llvmpipe")) {
                std::puts("skipped, the device has no mesh shader compiler that handles these programs (llvmpipe)");
                return VulkanTestSkipped;
            }
            last = device->ProvokingVertexLast();
        }
        const auto vertices = reinterpret_cast<std::uintptr_t>(Vertices.data());
        Descriptor = {static_cast<std::uint32_t>(vertices), static_cast<std::uint32_t>(vertices >> 32u) | (32u << 16u), static_cast<std::uint32_t>(Vertices.size()), 0x01016facu};
        Register(GeometryHeader, GeometryCode.data(), sizeof(GeometryCode), 2);
        Register(PixelHeader, FlatPixelCode.data(), sizeof(FlatPixelCode), 1);
        LineStrip();
        LineList();
        RestartedLineStrip();
        if (last) LastProvokingLineStrip();
        AgcDriverShutdown_nid_postfix();
        std::cout << "a line strip into a geometry program gives one invocation per pair of consecutive vertices across subgroups of two lines, a line list one per separate pair, and a restart leaves no line across it" << (last ? ", and the last provoking vertex takes each output triangle's third vertex\n" : "; the last provoking vertex is skipped without VK_EXT_provoking_vertex\n");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        AgcDriverShutdown_nid_postfix();
        return 1;
    }
}
