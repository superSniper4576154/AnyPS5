#include "TranslateAheadInput.hpp"
#include "prx/libSceAgc/Shader/include/ShaderUtils.hpp"
#include "SceShaders.hpp"
#include <array>
#include <charconv>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace AgcDriver::Tools::TranslateAhead {

namespace {

constexpr std::string_view ShaderType = "ps5-shader";
constexpr std::uint32_t HeaderMagic = 0x34333231u;
constexpr std::uint32_t HeaderVersion = 0x18u;
constexpr std::uint64_t AddressBase = 0x100ull;
constexpr unsigned AddressShift = 28;
constexpr std::uint64_t HeaderAddressOffset = 1ull << 27u;
constexpr std::array<std::size_t, 6> PointerFields{offsetof(Shader, user_data), offsetof(Shader, cx_registers), offsetof(Shader, sh_registers), offsetof(Shader, specials), offsetof(Shader, input_semantics), offsetof(Shader, output_semantics)};
constexpr std::array<std::size_t, 5> UserDataPointerFields{offsetof(ShaderUserData, direct_resource_offset), offsetof(ShaderUserData, sharp_resource_offset), offsetof(ShaderUserData, sharp_resource_offset) + 8, offsetof(ShaderUserData, sharp_resource_offset) + 16, offsetof(ShaderUserData, sharp_resource_offset) + 24};

std::uint64_t Number(std::string_view what, std::string_view text) {
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || error != std::errc{} || end != text.data() + text.size()) throw std::runtime_error("manifest: invalid " + std::string(what) + ": " + std::string(text));
    return value;
}

std::string Unescape(std::string_view text) {
    std::string out;
    for (std::size_t index = 0; index < text.size(); ++index) {
        if (text[index] != '\\') {
            out.push_back(text[index]);
            continue;
        }
        if (++index == text.size()) throw std::runtime_error("manifest: a value ends in a lone backslash");
        switch (text[index]) {
        case 't': out.push_back('\t'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case '\\': out.push_back('\\'); break;
        default: throw std::runtime_error("manifest: unknown escape \\" + std::string(1, text[index]));
        }
    }
    return out;
}

std::vector<std::string_view> Columns(std::string_view line) {
    std::vector<std::string_view> columns;
    for (;;) {
        const auto tab = line.find('\t');
        columns.push_back(line.substr(0, tab));
        if (tab == std::string_view::npos) return columns;
        line.remove_prefix(tab + 1);
    }
}

std::map<std::string, std::string> FieldsOf(std::string_view text) {
    std::map<std::string, std::string> fields;
    while (!text.empty()) {
        const auto end = text.find(';');
        const auto pair = text.substr(0, end);
        const auto equals = pair.find('=');
        if (equals == std::string_view::npos) throw std::runtime_error("manifest: a field has no '=': " + std::string(pair));
        fields[Unescape(pair.substr(0, equals))] = Unescape(pair.substr(equals + 1));
        if (end == std::string_view::npos) break;
        text.remove_prefix(end + 1);
    }
    return fields;
}

template<typename TValue>
TValue Load(std::span<const std::uint8_t> bytes, std::size_t at) {
    TValue value;
    std::memcpy(&value, bytes.data() + at, sizeof(TValue));
    return value;
}

template<typename TValue>
void Store(std::vector<std::uint8_t>& bytes, std::size_t at, TValue value) {
    std::memcpy(bytes.data() + at, &value, sizeof(TValue));
}

}

Manifest ReadManifest(std::istream& in) {
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("manifest: empty");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::unordered_map<std::string, std::size_t> column;
    const auto names = Columns(line);
    for (std::size_t index = 0; index < names.size(); ++index) column.emplace(std::string(names[index]), index);
    for (const char* name : {"sha256", "type", "size", "fields"}) {
        if (!column.contains(name)) throw std::runtime_error(std::string("manifest: no ") + name + " column");
    }
    Manifest manifest;
    std::unordered_map<std::string, std::size_t> indices;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto fields = Columns(line);
        if (fields.size() != names.size()) throw std::runtime_error("manifest: a row has " + std::to_string(fields.size()) + " columns, the header " + std::to_string(names.size()));
        ++manifest.rows;
        if (Unescape(fields[column["type"]]) != ShaderType) {
            ++manifest.otherTypes;
            continue;
        }
        const auto hash = std::string(fields[column["sha256"]]);
        if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos) throw std::runtime_error("manifest: invalid sha256 " + hash);
        const auto size = Number("size", fields[column["size"]]);
        const auto [found, added] = indices.emplace(hash, manifest.shaders.size());
        if (added) {
            const auto described = FieldsOf(fields[column["fields"]]);
            const auto type = described.find("type");
            if (type == described.end()) throw std::runtime_error("manifest: shader " + hash + " has no type field");
            const auto value = Number("type", type->second);
            if (value > 0xffu) throw std::runtime_error("manifest: shader " + hash + " has type " + type->second);
            manifest.shaders.push_back({hash, size, 0, static_cast<std::uint8_t>(value)});
        } else if (manifest.shaders[found->second].size != size) {
            throw std::runtime_error("manifest: shader " + hash + " is listed with two sizes");
        }
        ++manifest.shaders[found->second].occurrences;
    }
    return manifest;
}

RelocatedShader Relocate(std::span<const std::uint8_t> blob, std::uint64_t index) {
    if (blob.size() < sizeof(Shader)) throw std::runtime_error("blob shorter than a shader header");
    if (Load<std::uint32_t>(blob, offsetof(Shader, file_header)) != HeaderMagic || Load<std::uint32_t>(blob, offsetof(Shader, version)) != HeaderVersion) throw std::runtime_error("blob is not a version 0x18 shader header");
    const std::uint64_t headerBytes = Load<std::uint32_t>(blob, offsetof(Shader, header_size));
    const std::uint64_t codeBytes = Load<std::uint32_t>(blob, offsetof(Shader, shader_size));
    if (headerBytes < sizeof(Shader) || codeBytes == 0 || codeBytes % 4u != 0 || headerBytes + codeBytes != blob.size()) throw std::runtime_error("blob size disagrees with its header");
    if (Load<std::uint64_t>(blob, offsetof(Shader, code)) != 0) throw std::runtime_error("blob has its code pointer set");
    if (codeBytes > HeaderAddressOffset || headerBytes > HeaderAddressOffset) throw std::runtime_error("shader larger than its address slot");
    if (index >= (1ull << (48u - AddressShift)) - AddressBase) throw std::runtime_error("too many shaders for the address space");
    RelocatedShader shader;
    shader.codeAddress = (AddressBase + index) << AddressShift;
    shader.headerAddress = shader.codeAddress + HeaderAddressOffset;
    std::vector<std::uint8_t> header(blob.begin(), blob.begin() + static_cast<std::ptrdiff_t>(headerBytes));
    const auto resolve = [&](std::size_t field) -> std::uint64_t {
        const auto value = Load<std::uint64_t>(header, field);
        if (value == 0) return 0;
        const auto target = field + value;
        if (target < sizeof(Shader) || target > headerBytes) throw std::runtime_error("header pointer outside the header");
        Store<std::uint64_t>(header, field, shader.headerAddress + target);
        return target;
    };
    std::uint64_t registers = 0;
    for (const auto field : PointerFields) {
        const auto target = resolve(field);
        if (field == offsetof(Shader, sh_registers)) registers = target;
        if (field != offsetof(Shader, user_data) || target == 0) continue;
        if (target + sizeof(ShaderUserData) > headerBytes) throw std::runtime_error("user data past the header");
        for (const auto nested : UserDataPointerFields) resolve(target + nested);
    }
    Store<std::uint64_t>(header, offsetof(Shader, code), shader.codeAddress);
    const std::uint32_t count = Load<std::uint8_t>(header, offsetof(Shader, num_sh_registers));
    shader.type = Load<std::uint8_t>(header, offsetof(Shader, type));
    if (registers + std::uint64_t{count} * sizeof(ShaderRegister) > headerBytes) throw std::runtime_error("shader registers past the header");
    std::vector<ShaderRegister> shaderRegisters(count);
    if (count != 0) std::memcpy(shaderRegisters.data(), header.data() + registers, count * sizeof(ShaderRegister));
    if (PatchProgramAddressRegister(registers != 0 ? shaderRegisters.data() : nullptr, count, shader.type, shader.codeAddress, 0) != 0) throw std::runtime_error("program address register not patched");
    if (count != 0) std::memcpy(header.data() + registers, shaderRegisters.data(), count * sizeof(ShaderRegister));
    shader.code.resize(static_cast<std::size_t>(codeBytes / 4u));
    std::memcpy(shader.code.data(), blob.data() + headerBytes, static_cast<std::size_t>(codeBytes));
    shader.header.resize(header.size());
    std::memcpy(shader.header.data(), header.data(), header.size());
    return shader;
}

}
