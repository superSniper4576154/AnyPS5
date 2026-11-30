#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/PlanPins.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace {

void Require(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::abort();
}

std::shared_ptr<const void> Plan() {
    return std::make_shared<int>(0);
}

}

int main() {
    using AgcDriver::DriverDetail::PlanPins;
    {
        PlanPins off(0);
        const auto plan = Plan();
        Require(!off.Enabled() && !off.Note(plan) && off.Size() == 0 && plan.use_count() == 1, "a pin set with no room held a plan");
    }
    PlanPins pins(2);
    const auto first = Plan();
    const auto second = Plan();
    const auto third = Plan();
    Require(pins.Enabled() && !pins.Note(nullptr), "a null plan was pinned");
    Require(pins.Note(first) && pins.Note(second) && pins.Size() == 2, "two plans did not fit in a pin set of two");
    Require(first.use_count() == 2 && second.use_count() == 2, "a pinned plan has no extra owner to stop the plan budget from evicting it");
    Require(!pins.Note(first) && first.use_count() == 2 && pins.Size() == 2, "noting a pinned plan again pinned it twice");
    Require(pins.Note(third) && pins.Size() == 2, "a third plan did not replace one");
    Require(pins.Holds(first.get()) && pins.Holds(third.get()) && !pins.Holds(second.get()), "the least recently noted plan was not the one released");
    Require(second.use_count() == 1 && first.use_count() == 2 && third.use_count() == 2, "a released plan kept an owner or a held one lost it");
    std::puts("indirect plan pins keep the most recently captured plans referenced");
    return 0;
}
