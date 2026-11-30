# libSceAgcDriver

## change [Periodic pipeline cache saves skip busy intervals]

- [Periodic pipeline cache saves skip busy intervals](../../../core/libs/prx/libSceAgcDriver/Graphics/src/PipelineCache.cpp) (libSceAgcDriver) - the saver thread snapshots the Vulkan pipeline cache only when no pipeline creation holds it (`TryLockForSnapshot`), because a blocking snapshot behind a minutes-long creation would hold every later creation on every queue. After `APS5_PIPELINE_CACHE_CONCURRENT_SAVE_S` (60 s) of skipped saves, a periodic save reads the cache beside the running creations without the lock: Vulkan synchronizes `vkCreate*Pipelines` on a cache internally and asks external synchronization only of a merge destination and of destruction. A driver that breaks this would write a corrupt or short file, which the load check refuses; that has not been seen but is not tested across drivers. `SaveNow` and the teardown save still wait for the lock.
