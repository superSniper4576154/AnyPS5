# libSceAgcDriver

## add Functional

- [Quad sample masks counted apart](../../../core/libs/prx/libSceAgcDriver/Graphics/src/Draw.cpp) (libSceAgcDriver) - while occlusion queries count samples, a draw with a mask that differs between the pixels of a quad, early depth or stencil tests and a pixel program that writes memory is drawn twice: first, counted, with late tests, no color writes and the program's stores to buffers and images dropped and its atomics turned into relaxed atomic loads, then, uncounted, as the draw itself. The count therefore holds only the unmasked samples that pass the tests, as the hardware's mask before the tests does. A program that loops on an atomic's result sees memory the counting draw does not change, a program using atomic flags is refused, and a device without bufferDeviceAddress, which counts samples per draw, still refuses the draw. Closes when: measured against the console's counts.
