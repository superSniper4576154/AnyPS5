#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_PLANPINS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_PLANPINS_HPP

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace AgcDriver::DriverDetail {

class PlanPins {
public:
    explicit PlanPins(std::size_t limit) : limit(limit) {}

    [[nodiscard]] bool Enabled() const { return limit != 0; }

    bool Note(const std::shared_ptr<const void>& plan) {
        if (limit == 0 || plan == nullptr) return false;
        std::shared_ptr<const void> released;
        std::lock_guard lock(mutex);
        const void* const key = plan.get();
        if (const auto found = index.find(key); found != index.end()) {
            order.splice(order.begin(), order, found->second);
            return false;
        }
        order.push_front(plan);
        index.emplace(key, order.begin());
        if (order.size() > limit) {
            released = std::move(order.back());
            index.erase(released.get());
            order.pop_back();
        }
        return true;
    }

    [[nodiscard]] std::size_t Size() const {
        std::lock_guard lock(mutex);
        return order.size();
    }

    [[nodiscard]] bool Holds(const void* plan) const {
        std::lock_guard lock(mutex);
        return index.contains(plan);
    }

private:
    std::size_t limit;
    mutable std::mutex mutex;
    std::list<std::shared_ptr<const void>> order;
    std::unordered_map<const void*, std::list<std::shared_ptr<const void>>::iterator> index;
};

}

#endif
