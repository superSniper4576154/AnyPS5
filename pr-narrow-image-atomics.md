# fix(shader): emulate image atomics on 8- and 16-bit integer texels

### What

An integer image atomic whose T# has data format 8_UINT, 8_SINT, 16_UINT or 16_SINT was refused at recompile time with `atomic image descriptor uses an unsupported format N`. PPSA38500 ends there: a pixel shader (`0x106e0bc000`) issues an image atomic on an 8_UINT surface (`atomic image descriptor uses an unsupported format 5`).

Hardware: unmeasured. The RDNA2 ISA, LLVM and RADV only allow image atomics on 32- and 64-bit texels, and no GPU I can reach exposes sub-dword image atomics, so nothing here is checked against a console or a hardware oracle. The rule I chose follows what the 32-bit formats already do (measured on gfx1100/gfx1031 in #7939): the atomic acts on the texel's raw bits whatever the numeric format. It wraps at the texel width (`smin`/`smax` compare at that width) and returns the old bits zero-extended for both UINT and SINT. The debt fragment records this as assumed.

Design:
- An atomic storage image gets four more runtime modes, after the existing ones so the 32- and 64-bit mode indices and code stay the same: 8_UINT, 8_SINT, 16_UINT, 16_SINT. A resource that also takes a float or 64-bit atomic, an image table, a packed or element-addressed image, and a multisampled image get no narrow modes, so they still throw.
- A narrow mode binds the surface through its R8_UINT or R16_UINT storage view (adds the R8_SINT → R8_UINT view mapping) and runs the atomic as a read-modify-write under the existing device-wide texel lock table of the lock-emulated 64-bit image atomics (`LockedDeviceUpdate`, keyed by a hash of the texel coordinates). All 13 integer ops (`swap` to `dec`) are covered.
- The lock table is now allocated whenever the device has `shaderStorageImageReadWithoutFormat` and `shaderStorageImageWriteWithoutFormat`, which the narrow modes need anyway. The modes are only offered when both are supported.
- The narrow image type keeps format `Unknown`, because a narrow mode shares the uint storage binding with other formats. The lock-emulated 64-bit path keeps the `Rg32ui` declaration from #21749. A device without formatless storage reads and writes (the Intel UHD Windows driver in #21749) keeps refusing narrow atomics, as `main` does.
- `APS5_NO_NARROW_IMAGE_ATOMICS=1` turns the narrow modes off and brings back the refusal (ENVIRONMENT.md row added).
- `ImageStoreSint` refused `image_atomic_add` on 16_SINT as its unsupported-format case. It now uses 8_8_SINT (format 19), which is still refused.

Limitations (also in the debt fragment): the semantics are assumed, not measured. Atomicity holds only between narrow atomics. A plain store from another shader running at the same time does not take the lock.

### Tested
<!-- OS, title or homebrew, what was checked. "Not tested" is a valid answer. A performance change: the summary lines of main and of this PR from the same machine and scene, with the traces attached, captured as the Performance report issue form describes. -->
Windows 11 Pro (build 26300), NVIDIA GeForce RTX 3090 (driver 621.40, subgroup size 32), MinGW-w64 GCC 16.2.0, Ninja, Release, `-DBUILD_TESTING=ON`, on `main` `61426d5bf1`. Every test log shows `Selected GPU name=NVIDIA GeForce RTX 3090`.

New test `agc_driver_image_atomics_narrow` (`tests/execution/ImageAtomicsNarrow.cpp`) checks:
- all 13 ops on each of the four formats over 24 edge pairs (sign boundaries, wrap at 8 and 16 bits, data with bits above the texel width): the returned value, the value read back and the bits written to guest memory, plus that neighbouring texels are untouched;
- a contended `add` and `umax` from 32 groups × 64 threads on 8 texels, at wave32 and wave64.

The test skips on a device without both formatless storage capabilities.

```
ANYPS5_REQUIRE_VULKAN=1 ANYPS5_NO_SHADER_CACHE=1 VK_LOADER_DEBUG=layer ctest --test-dir build -R "<88 tests: image/buffer/global/LDS/BDA atomics, image_store_sint, image_sint8, shader disk cache, read/write/permlane lane tests, pixel helper lanes, every agc_shader_memory_tests case>" -j 8 -V
```
- this PR: 88/88 passed (`agc_driver_image_atomics_narrow` included).
- `main` + only the unrelated change of another branch of mine (it touches only wave64 pixel half-wave scans): 87/87 passed (the new test is not in that tree).
- this PR with `APS5_NO_NARROW_IMAGE_ATOMICS=1`: `agc_driver_image_atomics_narrow` fails with `atomic image descriptor uses an unsupported format 5`, which is `main`'s behaviour.

`python tools/check_conventions.py` and `python tools/debt_fold.py --check`: clean. `python tools/pr_overlap.py --branch`: three open PRs change the same lines. #14871 and #19852 change the `ImageResource` field-count `static_assert` in `ShaderDiskCache.cpp` (#14871 also changes `ResourceMaterializer.hpp` L78-81). #25978 changes the lock-requirement line in `SpirvEmitter.cpp` and the `EmitBaseHeader` call in `SpirvModuleSetup.cpp`. Those are textual conflicts with unrelated features (1D image arrays, buffer read extents, 64-bit GDS atomics); whichever merges second rebases. It cannot compare 173 PRs that conflict with `main`. I looked at the ones that share the recompiler files (#27670, #27648, #26593, #5371): none adds narrow image atomics or changes the atomic format check.

Not run yet with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`: no Khronos validation layer is installed on this machine. That run (main and this PR, comparing `VUID-` lines) is still owed.

PPSA38500: written against the refusal in shader `0x106e0bc000`. I have not run the title on this branch alone, only on a local integration branch that also carries other open PRs.

### Checklist
<!-- Rules behind each item: https://github.com/boykopovar/AnyPS5/blob/main/CONTRIBUTING.md -->
- [x] Based on current `main`; no other open PR implements the same functions
- [x] One topic per PR; follow-ups go in a new PR
- [x] No comments in code except [technical debt](https://github.com/boykopovar/AnyPS5/blob/main/docs/dev/CONVENTIONS.md) and the licence notice of code adapted from upstream (see AGENTS.md)
- [x] Unimplemented paths throw (`NotImplemented_nid_no_patch`); silent stubs are listed under Silent stubs in their library's [technical debt](https://github.com/boykopovar/AnyPS5/tree/main/docs/dev/debt) file
- [x] No notes, investigation `.md` files or images added to the repository (attach them to this PR)
- [x] New third-party code is a submodule built from source
- [x] Generic behaviour, not specific to one title
- [x] Depends on: none
- [x] Fixes: none
- [x] Unblocks: PPSA38500 #27523
- [x] GPUs tested: NVIDIA GeForce RTX 3090, driver 621.40, Windows 11
- [x] AI-assisted: yes
