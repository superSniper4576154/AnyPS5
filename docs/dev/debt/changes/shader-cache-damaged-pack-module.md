# shader

## add Functional

- [`StoredSpirv::Load`](../../../core/shader/recompiler/ShaderDiskCache.cpp) (shader cache) - a module in a compressed cache pack is checked when its words are first read, after its metadata was accepted as a cache hit; if the pack is damaged there, the read throws and the shader fails for that run instead of being recompiled, until the pack is removed.
