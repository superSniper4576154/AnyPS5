#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DRAW_DRAWPREPARER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DRAW_DRAWPREPARER_HPP

#include "prx/libSceAgcDriver/Graphics/include/DrawAhead.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace AgcDriver::DriverDetail {

class DrawPreparer {
public:
    using Work = std::function<std::unique_ptr<Graphics::DrawAhead>()>;

    class Job {
    public:
        Job() = default;
        Job(const Job&) = delete;
        Job& operator=(const Job&) = delete;

    private:
        friend class DrawPreparer;
        enum State : int { Queued, Running, Done, Taken };
        std::atomic<int> state{Queued};
        std::unique_ptr<Graphics::DrawAhead> made;
    };

    static constexpr std::size_t MaxQueued = 256;

    static DrawPreparer& Get();
    static std::unique_ptr<Graphics::DrawAhead> Claim(Job& job);
    explicit DrawPreparer(unsigned threadCount);
    DrawPreparer(const DrawPreparer&) = delete;
    DrawPreparer& operator=(const DrawPreparer&) = delete;
    ~DrawPreparer();
    std::shared_ptr<Job> Post(Work work);
    void Stop();

private:
    struct Entry {
        std::shared_ptr<Job> job;
        Work work;
    };
    void run();

    const unsigned threadCount;
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<Entry> entries;
    std::vector<std::thread> threads;
    std::size_t sleeping = 0;
    bool stopping = false;
};

}

#endif
