# libSceAgcDriver

## add Opt-in draw paths

- [Draw preparation off the GPU mutex](../../../core/libs/prx/libSceAgcDriver/Execution/src/Driver/Draw/DrawPreparer.cpp) (`APS5_DRAW_PREPARE`) - opt-in. Only uncacheable draws without a recipe, border colors, tessellation or mesh layer windows are prepared; the first address-based draw after an allocation registry change finds no cached address space and is built under the mutex; draws whose render targets are not resident are not recorded and fall back; no focused test makes the address space commit refuse a prepared draw, so that check is covered only by the split dispatch tests of `APS5_SHORT_GPU_LOCK`.
