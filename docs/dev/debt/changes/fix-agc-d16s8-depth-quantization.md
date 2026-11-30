# libSceAgcDriver

## change [16-bit depth with stencil]

- [16-bit depth with stencil](../../../core/libs/prx/libSceAgcDriver/Graphics/src/DepthSurface.cpp) (libSceAgcDriver) is stored as `D24_UNORM_S8_UINT`, or `D32_SFLOAT_S8_UINT`, on a device without `D16_UNORM_S8_UINT` as an attachment. Clears, depth bounds and fragment depth writes round to the nearest 16-bit unorm step; a fragment shader with early fragment tests that writes memory throws when depth testing or writing is enabled. The constant depth bias is scaled by 256 for D24, and a non-zero constant on the D32 float fallback throws. A storage image of the depth plane is converted by `Depth16Convert.comp` through two buffers: a 16-bit value `u` becomes the D24 value `256u + round(u/257)` or the float `u/65535`, and back to the nearest 16-bit value, so 16-bit values round-trip exactly. The conversion needs `VK_KHR_push_descriptor` and throws without it. Not measured on console hardware.
