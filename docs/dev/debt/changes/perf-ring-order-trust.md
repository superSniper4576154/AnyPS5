# libSceAgcDriver

## add Opt-in draw paths

- [Dispatch runs trusting ring order](../../../core/libs/prx/libSceAgcDriver/Graphics/src/Recorder.cpp) (`APS5_TRUST_RING_ORDER`) - opt-in. Two dispatches with only SET_SH_REG and plain NOPs between them are taken to be unordered on the console, as the compute-ring overlap already assumes, and the graphics ring is assumed to follow the same rule; neither is measured on hardware. A title that relies on the GPU running such dispatches in order would read stale or mixed data. Storage images and internal buffers keep their range checks, since their aliasing is the driver's, not the title's. The effect on GPU time is unmeasured.
