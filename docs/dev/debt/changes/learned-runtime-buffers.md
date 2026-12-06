# shader

## add Functional

- [Learned run-time buffer and image fields](../../../core/shader/recompiler/Recompiler.cpp) (shader recompiler) - with `APS5_RUNTIME_BUFFER_DESCRIPTORS=learned` a program reads at run time only the V# fields, and the T# presence and swizzle of a converted or depth-bits image, it has seen differ. Present T#s whose image modes differ, compare, packed, table and storage-read images, and every other specialization constant still split modules. A dispatch before any learning pass builds folded modules, and a driver cache keyed by an earlier result keeps it. The disk key holds learned fields the module never reads. Fragment programs on registration modules do not learn. Closes when: image modes join the learned fields, the disk key holds only fields the module reads, and a title run shows no folded module of a program after its run-time one.
