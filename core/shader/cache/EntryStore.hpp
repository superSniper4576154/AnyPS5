#pragma once
#include "ShaderCacheStore.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ShaderCachePack {

struct ModuleView {
    std::shared_ptr<const void> owner;
    std::span<const std::byte> bytes;
};

class ModuleSource {
public:
    virtual ~ModuleSource() = default;
    [[nodiscard]] virtual std::size_t Bytes() const = 0;
    [[nodiscard]] virtual bool Mapped() const = 0;
    [[nodiscard]] virtual ModuleView Load() const = 0;
};

struct StoredEntry {
    std::shared_ptr<const void> metaOwner;
    std::span<const std::byte> meta;
    std::uint64_t moduleOffset = 0;
    std::shared_ptr<const ModuleSource> module;
};

struct EntryParts {
    Hash128 name{};
    std::span<const std::byte> meta;
    std::span<const std::byte> module;
    std::uint64_t moduleOffset = 0;
};

struct EntryStoreOptions {
    std::uint64_t segmentBytes = 256ull << 20u;
};

struct EntryStoreStats {
    std::uint64_t journalEntries = 0;
    std::uint64_t journalModules = 0;
    std::uint64_t journalSegments = 0;
    std::uint64_t journalBytes = 0;
    std::uint64_t packs = 0;
    std::uint64_t packEntries = 0;
    std::uint64_t packModules = 0;
    std::uint64_t packBytes = 0;
    std::uint64_t rejectedFiles = 0;
    std::uint64_t modulesDecoded = 0;
    std::uint64_t modulesDecodedBytes = 0;
};

class EntryStore {
public:
    [[nodiscard]] static std::unique_ptr<EntryStore> Open(const std::filesystem::path& directory, const EntryStoreOptions& options, std::string& error);
    ~EntryStore();
    EntryStore(const EntryStore&) = delete;
    EntryStore& operator=(const EntryStore&) = delete;
    [[nodiscard]] bool Find(const Hash128& name, StoredEntry& entry) const;
    [[nodiscard]] bool Append(const EntryParts& parts, StoredEntry& entry);
    void FlushFilledSegments();
    void Seal();
    [[nodiscard]] EntryStoreStats Stats() const;

private:
    EntryStore();
    struct State;
    std::unique_ptr<State> state;
};

class JournalSnapshot {
public:
    [[nodiscard]] static std::unique_ptr<JournalSnapshot> OpenExclusive(const std::filesystem::path& directory, std::string& error);
    ~JournalSnapshot();
    JournalSnapshot(const JournalSnapshot&) = delete;
    JournalSnapshot& operator=(const JournalSnapshot&) = delete;
    [[nodiscard]] std::span<const EntryParts> Entries() const;
    [[nodiscard]] std::uint64_t Bytes() const;
    [[nodiscard]] std::uint64_t Dropped() const;
    [[nodiscard]] std::filesystem::path NextPackPath() const;
    [[nodiscard]] bool RemoveJournal(std::string& error);

private:
    JournalSnapshot();
    struct State;
    std::unique_ptr<State> state;
};

}
