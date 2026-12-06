#include "TranslateAheadInput.hpp"
#include "SceShaders.hpp"
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace Ahead = AgcDriver::Tools::TranslateAhead;

int failures = 0;

void Check(bool condition, const std::string& what) {
    if (condition) return;
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

template<typename TValue>
void Put(std::vector<std::uint8_t>& bytes, std::size_t at, TValue value) {
    if (bytes.size() < at + sizeof(TValue)) bytes.resize(at + sizeof(TValue));
    std::memcpy(bytes.data() + at, &value, sizeof(TValue));
}

template<typename TValue, typename TBytes>
TValue Get(const TBytes& bytes, std::size_t at) {
    TValue value;
    std::memcpy(&value, bytes.data() + at, sizeof(TValue));
    return value;
}

constexpr std::size_t Registers = sizeof(Shader);
constexpr std::size_t Specials = Registers + 3 * sizeof(ShaderRegister);
constexpr std::size_t UserData = Specials + sizeof(ShaderSpecialRegs);
constexpr std::size_t Direct = UserData + 56;
constexpr std::size_t HeaderBytes = Direct + 24;
constexpr std::uint32_t CodeWords = 128;

std::vector<std::uint8_t> StoredShader(std::uint8_t type, std::uint32_t programRegister, std::uint32_t entry) {
    std::vector<std::uint8_t> bytes(HeaderBytes, 0);
    const auto relative = [&](std::size_t field, std::size_t target) { Put<std::uint64_t>(bytes, field, static_cast<std::uint64_t>(target - field)); };
    Put<std::uint32_t>(bytes, offsetof(Shader, file_header), 0x34333231u);
    Put<std::uint32_t>(bytes, offsetof(Shader, version), 0x18u);
    Put<std::uint32_t>(bytes, offsetof(Shader, header_size), static_cast<std::uint32_t>(HeaderBytes));
    Put<std::uint32_t>(bytes, offsetof(Shader, shader_size), CodeWords * 4u);
    Put<std::uint8_t>(bytes, offsetof(Shader, type), type);
    Put<std::uint8_t>(bytes, offsetof(Shader, num_sh_registers), 3);
    relative(offsetof(Shader, sh_registers), Registers);
    Put<std::uint32_t>(bytes, Registers, 0x212u);
    Put<std::uint32_t>(bytes, Registers + 4, 0x00c0000u);
    Put<std::uint32_t>(bytes, Registers + 8, programRegister);
    Put<std::uint32_t>(bytes, Registers + 12, entry >> 8u);
    Put<std::uint32_t>(bytes, Registers + 16, programRegister + 1);
    Put<std::uint32_t>(bytes, Registers + 20, 0);
    relative(offsetof(Shader, specials), Specials);
    relative(offsetof(Shader, user_data), UserData);
    relative(UserData + offsetof(ShaderUserData, direct_resource_offset), Direct);
    relative(UserData + offsetof(ShaderUserData, sharp_resource_offset), HeaderBytes);
    for (std::uint32_t word = 0; word < CodeWords; ++word) Put<std::uint32_t>(bytes, HeaderBytes + word * 4u, 0xbf800000u + word);
    return bytes;
}

std::string Hash(char digit) {
    return std::string(64, digit);
}

void TestManifest() {
    std::stringstream text;
    text << "sha256\ttype\tsize\tsource\toffset\tfirst\tfields\n";
    text << Hash('a') << "\tps5-shader\t648\tpack/a\\tb.rpf\t10\t1\tstage=cs;type=0;header_size=328\n";
    text << Hash('b') << "\tother\t12\tx\t0\t1\tsize_source=fixed\n";
    text << Hash('a') << "\tps5-shader\t648\teboot.bin\t99\t0\tstage=cs;type=0;header_size=328\r\n";
    text << Hash('c') << "\tps5-shader\t96\teboot.bin\t200\t1\tstage=ps;type=1\n";
    const auto manifest = Ahead::ReadManifest(text);
    Check(manifest.rows == 4 && manifest.otherTypes == 1, "rows and other types are counted");
    Check(manifest.shaders.size() == 2, "a hash listed twice is one shader");
    Check(manifest.shaders.size() == 2 && manifest.shaders[0].occurrences == 2 && manifest.shaders[0].size == 648 && manifest.shaders[0].type == 0, "the first shader's fields");
    Check(manifest.shaders.size() == 2 && manifest.shaders[1].type == 1 && manifest.shaders[1].hash == Hash('c'), "the second shader's fields");
    const auto refuses = [](const std::string& body, const std::string& what) {
        std::stringstream text(body);
        bool threw = false;
        try {
            static_cast<void>(Ahead::ReadManifest(text));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        Check(threw, what);
    };
    refuses("", "an empty manifest is refused");
    refuses("sha256\ttype\tsize\n", "a manifest without a fields column is refused");
    refuses("sha256\ttype\tsize\tfields\n" + Hash('a') + "\tps5-shader\t10\tstage=cs\n", "a shader without a type field is refused");
    refuses("sha256\ttype\tsize\tfields\nxyz\tps5-shader\t10\ttype=0\n", "an invalid hash is refused");
    refuses("sha256\ttype\tsize\tfields\n" + Hash('a') + "\tps5-shader\t10\n", "a short row is refused");
    refuses("sha256\ttype\tsize\tfields\n" + Hash('a') + "\tps5-shader\t10\ttype=0\n" + Hash('a') + "\tps5-shader\t11\ttype=0\n", "one hash with two sizes is refused");
    refuses("sha256\ttype\tsize\tfields\n" + Hash('a') + "\tps5-shader\t10\ttype=0\\q\n", "an unknown escape is refused");
}

void TestRelocate() {
    const auto stored = StoredShader(0, 0x20cu, 0x100u);
    const auto shader = Ahead::Relocate(stored, 5);
    Check(shader.codeAddress % 256u == 0 && shader.codeAddress < (1ull << 48u), "the code address is aligned and in range");
    Check(shader.headerAddress != shader.codeAddress, "the header has its own address");
    Check(shader.type == 0 && shader.code.size() == CodeWords && shader.code[3] == 0xbf800003u, "the code follows the header");
    Check(shader.header.size() == HeaderBytes, "the header keeps its size");
    Check(Get<std::uint64_t>(shader.header, offsetof(Shader, code)) == shader.codeAddress, "the code pointer is set");
    Check(Get<std::uint64_t>(shader.header, offsetof(Shader, sh_registers)) == shader.headerAddress + Registers, "the register pointer is absolute");
    Check(Get<std::uint64_t>(shader.header, offsetof(Shader, specials)) == shader.headerAddress + Specials, "the specials pointer is absolute");
    Check(Get<std::uint64_t>(shader.header, offsetof(Shader, cx_registers)) == 0, "a null pointer stays null");
    Check(Get<std::uint64_t>(shader.header, UserData + offsetof(ShaderUserData, direct_resource_offset)) == shader.headerAddress + Direct, "a user data pointer is absolute");
    Check(Get<std::uint64_t>(shader.header, UserData + offsetof(ShaderUserData, sharp_resource_offset)) == shader.headerAddress + HeaderBytes, "an empty array at the header's end is kept");
    const auto program = (static_cast<std::uint64_t>(Get<std::uint32_t>(shader.header, Registers + 12)) << 8u) | (static_cast<std::uint64_t>(Get<std::uint32_t>(shader.header, Registers + 20) & 0xffu) << 40u);
    Check(program == shader.codeAddress + 0x100u, "the program address register holds the code address plus the entry offset");
    const auto other = Ahead::Relocate(stored, 6);
    Check(other.codeAddress != shader.codeAddress && other.header != shader.header && other.code == shader.code, "each index gets its own addresses");
    const auto pixel = Ahead::Relocate(StoredShader(1, 0x008u, 0), 7);
    Check(pixel.type == 1 && Get<std::uint32_t>(pixel.header, Registers + 12) == static_cast<std::uint32_t>(pixel.codeAddress >> 8u), "a pixel shader's program register is patched");
}

void TestRefuse() {
    const auto refuses = [](std::vector<std::uint8_t> bytes, const std::string& what) {
        bool threw = false;
        try {
            static_cast<void>(Ahead::Relocate(bytes, 0));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        Check(threw, what);
    };
    const auto base = StoredShader(0, 0x20cu, 0);
    auto bytes = base;
    Put<std::uint32_t>(bytes, offsetof(Shader, version), 0x17u);
    refuses(bytes, "another header version is refused");
    bytes = base;
    bytes.pop_back();
    refuses(bytes, "a blob shorter than its header says is refused");
    bytes = base;
    Put<std::uint64_t>(bytes, offsetof(Shader, code), 0x1000u);
    refuses(bytes, "a set code pointer is refused");
    bytes = base;
    Put<std::uint64_t>(bytes, offsetof(Shader, specials), 0x100000u);
    refuses(bytes, "a pointer past the header is refused");
    bytes = base;
    Put<std::uint64_t>(bytes, UserData + offsetof(ShaderUserData, direct_resource_offset), 0x100000u);
    refuses(bytes, "a user data pointer past the header is refused");
    refuses(StoredShader(0, 0x111u, 0), "a compute shader without its program register is refused");
    refuses(std::vector<std::uint8_t>(base.begin(), base.begin() + 40), "a blob shorter than the fixed header is refused");
}

}

int main(int argc, char** argv) {
    const std::map<std::string, std::function<void()>> tests{{"manifest", TestManifest}, {"relocate", TestRelocate}, {"refuse", TestRefuse}};
    for (const auto& [name, test] : tests) {
        if (argc > 1 && name != argv[1]) continue;
        test();
    }
    if (failures != 0) return 1;
    std::printf("ok\n");
    return 0;
}
