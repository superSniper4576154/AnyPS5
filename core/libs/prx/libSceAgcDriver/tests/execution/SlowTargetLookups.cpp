#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace AgcDriver::Graphics;

void Expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("slow target lookups: " + what);
}

SlowTargetLookupSample Sample(double totalUs, double waitUs, SlowTargetLookupStep step, double stepUs) {
    SlowTargetLookupSample sample;
    sample.totalUs = totalUs;
    sample.waitUs = waitUs;
    sample.stepUs[static_cast<std::size_t>(step)] = stepUs;
    return sample;
}

void Classifies() {
    const auto keys = ClassifySlowTargetLookup(Sample(8000.0, 7000.0, SlowTargetLookupStep::Keys, 7500.0));
    Expect(keys.step == SlowTargetLookupStep::Keys && keys.waited, "a lookup that spent most of its time waiting inside the DCC key scan was not named a waited key scan");
    const auto upload = ClassifySlowTargetLookup(Sample(3000.0, 100.0, SlowTargetLookupStep::Upload, 2500.0));
    Expect(upload.step == SlowTargetLookupStep::Upload && !upload.waited, "a lookup that spent most of its time uploading without a wait was not named an upload");
    auto split = Sample(4000.0, 1000.0, SlowTargetLookupStep::Compare, 1600.0);
    split.stepUs[static_cast<std::size_t>(SlowTargetLookupStep::Clear)] = 1000.0;
    const auto unattributed = ClassifySlowTargetLookup(split);
    Expect(unattributed.step == SlowTargetLookupStep::Compare && !unattributed.waited && unattributed.otherUs == 1400.0, "a lookup whose compare step outlasted its clears and its unattributed time was not named a compare, or its unattributed time is wrong");
    const auto other = ClassifySlowTargetLookup(Sample(5000.0, 2500.0, SlowTargetLookupStep::Flush, 1000.0));
    Expect(other.step == SlowTargetLookupStep::Other && other.waited && other.otherUs == 4000.0, "a lookup whose time no step accounts for was not named other, or a wait of half its time did not count as waited");
    const auto empty = ClassifySlowTargetLookup(SlowTargetLookupSample{});
    Expect(empty.step == SlowTargetLookupStep::Other && !empty.waited, "an empty sample was not named other and unwaited");
}

void Buckets() {
    Expect(SlowTargetLookupBucket(1000.0) == 0 && SlowTargetLookupBucket(1999.0) == 0, "a lookup under 2 ms is not in the first bucket");
    Expect(SlowTargetLookupBucket(2000.0) == 1 && SlowTargetLookupBucket(3999.0) == 1, "a lookup of 2 to 4 ms is not in the second bucket");
    Expect(SlowTargetLookupBucket(4000.0) == 2 && SlowTargetLookupBucket(8000.0) == 3, "lookups of 4 and 8 ms are not in the third and fourth buckets");
    Expect(SlowTargetLookupBucket(16000.0) == 4 && SlowTargetLookupBucket(1.0e9) == 4, "lookups of 16 ms and more are not in the last bucket");
}

void Names() {
    for (std::size_t step = 0; step < static_cast<std::size_t>(SlowTargetLookupStep::Count); ++step) {
        const std::string name = SlowTargetLookupStepName(static_cast<SlowTargetLookupStep>(step));
        Expect(!name.empty(), "step " + std::to_string(step) + " has no name");
    }
    bool threw = false;
    try {
        static_cast<void>(SlowTargetLookupStepName(SlowTargetLookupStep::Count));
    } catch (const std::exception&) {
        threw = true;
    }
    Expect(threw, "a step past the last one was given a name");
}

}

int main() {
    try {
        Classifies();
        Buckets();
        Names();
        std::cout << "slow target lookups: lookups of a millisecond or more are named by their longest step, marked waited when GPU waits took half their time or more, and bucketed by duration\n";
        std::cout << "slow target lookups tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
