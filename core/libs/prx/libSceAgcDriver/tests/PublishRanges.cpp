#include "prx/libSceAgcDriver/Graphics/include/PublishRanges.hpp"
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using namespace AgcDriver::Graphics;

constexpr std::uint64_t Unit = 65536;
constexpr std::uint64_t Base = 0x10000000;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void ParseTests() {
    for (const char* text : {static_cast<const char*>(nullptr), "", "0"}) Require(!ParseHostWritePublishOverlap(text), "APS5_HOST_WRITE_PUBLISH_OVERLAP unset, empty or 0 must keep every host write waiting for any publish");
    Require(ParseHostWritePublishOverlap("1"), "APS5_HOST_WRITE_PUBLISH_OVERLAP=1 must narrow the wait to overlapping publishes");
    for (const char* text : {"2", "on", "true", " 1"}) {
        bool threw = false;
        try {
            static_cast<void>(ParseHostWritePublishOverlap(text));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        Require(threw, std::string("APS5_HOST_WRITE_PUBLISH_OVERLAP=") + text + " must be refused");
    }
}

void IdleTests() {
    Require(!AnyPublishRangeInProgress(), "no publish is in progress before any scope");
    Require(!HostWriteWaitsForPublish(Base, 16, false), "a host write with no publish in progress must not wait");
    Require(!HostWriteWaitsForPublish(Base, 16, true), "a host write with no publish in progress must not wait (overlap only)");
}

void OverlapTests() {
    std::optional<PublishRangeScope> publish(std::in_place, Base + Unit, Base + 3 * Unit);
    Require(AnyPublishRangeInProgress(), "a live scope is a publish in progress");
    Require(HostWriteWaitsForPublish(Base + 9 * Unit, 16, false), "without the switch a host write waits for any publish, even far from it");
    Require(HostWriteWaitsForPublish(Base + Unit + 100, 16, true), "a host write inside the published units waits");
    Require(HostWriteWaitsForPublish(Base + Unit - 8, 16, true), "a host write straddling the first published unit waits");
    Require(HostWriteWaitsForPublish(Base + 3 * Unit - 1, 1, true), "a host write on the last published byte waits");
    Require(!HostWriteWaitsForPublish(Base + 3 * Unit, 16, true), "a host write just past the published units does not wait");
    Require(!HostWriteWaitsForPublish(Base, Unit, true), "a host write ending where the published units begin does not wait");
    Require(!HostWriteWaitsForPublish(Base + Unit, 0, true), "an empty host write does not wait");
    Require(HostWriteWaitsForPublish(Base + 2 * Unit, std::numeric_limits<std::size_t>::max(), true), "a host write running to the end of the address space waits on what it covers");
    {
        const PublishRangeScope second(Base + 8 * Unit, Base + 9 * Unit);
        const PublishRangeScope same(Base + Unit, Base + 3 * Unit);
        Require(HostWriteWaitsForPublish(Base + 8 * Unit, 16, true), "a second concurrent publish is waited on over its own units");
    }
    Require(!HostWriteWaitsForPublish(Base + 8 * Unit, 16, true), "a finished publish is no longer waited on");
    Require(HostWriteWaitsForPublish(Base + 2 * Unit, 16, true), "the publish still in progress over the same units as a finished one is still waited on");
    publish.reset();
    Require(!AnyPublishRangeInProgress(), "every scope ended");
    Require(!HostWriteWaitsForPublish(Base + 2 * Unit, 16, true), "no host write waits once every publish ended");
}

}

int main() {
    try {
        ParseTests();
        IdleTests();
        OverlapTests();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "publish range tests passed\n";
    return 0;
}
