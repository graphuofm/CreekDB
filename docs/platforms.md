# Supported platforms

CreekDB is a database engine for the GPU. Rows are processed on an NVIDIA GPU through CUDA: there is **no CPU mode**.

| | |
|---|---|
| GPU | NVIDIA, architecture sm_70 (Volta) or newer: V100, T4 (free Colab), A10, A100, L4, H100 and newer |
| Driver | an NVIDIA driver that supports CUDA 12 (525 or newer) |
| C library | glibc 2.34 or newer and `libgcc_s.so.1` for the self-contained build (Ubuntu 22.04, Debian 12, RHEL 9); the conda and pip builds bring their own requirements |
| Operating system | Linux, x86-64 |
| Build | C++20, CUDA 12, libcudf, RMM; see [getting-started.md](getting-started.md) |

## A machine without a usable GPU

The library loads there, and opening a database fails with a message saying what is missing:

```
$ CUDA_VISIBLE_DEVICES= creekdb -c "RETURN 1"
creekdb: cannot open in-memory database: Runtime error: No usable NVIDIA GPU. CreekDB runs on the GPU and has no CPU mode:
it needs an NVIDIA GPU of architecture sm_70 or newer with the NVIDIA driver. No CUDA device is visible with CUDA_VISIBLE_DEVICES="".
```

The same message is the `Exception` of `creekdb::Database` and the error of `creekdb_database_open`. The cases it covers: no
driver library, a driver too old, no device visible, a device number that does not exist, and a device older than the
oldest architecture the build has code for. A device older than sm_70 is refused by every build: RAPIDS, which CreekDB is
built on, does not support Pascal or older GPUs.

| Build | Code for | Runs on |
|---|---|---|
| Default (`CMAKE_CUDA_ARCHITECTURES` unset, as in the wheel, conda and deb/rpm package scripts; `scripts/build.sh` with `CUDA_ARCH=release`) | machine code for sm_70, sm_75, sm_80, sm_86, sm_89, sm_90; PTX of compute_90 | sm_70 and newer; GPUs newer than sm_90 (Blackwell) compile the PTX when the library is loaded |
| Self-contained (`CREEKDB_STATIC_DEPS=ON`, `scripts/make_release.sh --static`; CUDA 12.9) | machine code for sm_70, sm_75, sm_80, sm_86, sm_90, sm_100, sm_120; PTX of compute_120 | sm_70 and newer, Blackwell (B200, RTX 50xx) without compiling at load |
| Development (`scripts/build.sh`; `CUDA_ARCH=<nn>` names another architecture) | sm_86 only | sm_86 and newer; on an older GPU the error names the architecture the build needs |

A GPU runs machine code built for its own major version and an equal or lower minor one: sm_80 code runs
on sm_86 and sm_89, sm_86 code on sm_89 (Ada, so the self-contained build has no sm_89 of its own, as
RAPIDS' builds have none), sm_70 code on sm_75, sm_100 code on sm_103, sm_120 code on sm_121. PTX runs on
its own and every newer architecture, compiled by the driver when a kernel is first loaded, and only by a
driver at least as new as the CUDA that made the PTX (12.9 for the self-contained build).

The self-contained library is large because it holds libcudf's device code for every architecture. The two
release variants (`scripts/make_release.sh --static`, and with `--prune 70,80,90,100,120,ptx120`), as built:

| Machine code for | PTX | libcreekdb.so | tarball | GPUs that lose their own machine code |
|---|---|---|---|---|
| 70, 75, 80, 86, 90, 100, 120 (the default) | 120 | 1,023 MB | 638 MB | none (Ada runs sm_86) |
| 70, 80, 90, 100, 120 (one per major version, `--prune`; the published tarball) | 120 | 856 MB | 520 MB | sm_75 (T4) runs the sm_70 code, sm_86 / sm_89 the sm_80 code |

Other sets, measured the same way (`nvprune` of the objects and archives, then linking again) before the
library's exports were cut down, so a few MB larger than they would be now; MiB of the stripped library, of
it compressed with gzip, and of its device code:

| Machine code for | PTX | libcreekdb.so | gzip | device code | GPUs that lose their own machine code |
|---|---|---|---|---|---|
| 70, 75, 80, 90, 100, 120 | 120 | 893 | 548 | 631 | sm_86 and sm_89 run the sm_80 code |
| 70, 80, 86, 90, 100, 120 | 120 | 894 | 549 | 633 | sm_75 (T4) runs the sm_70 code |
| 70, 75, 80, 86, 90, 100, 120 | none | 832 | 503 | 571 | none, but no GPU newer than sm_12x can run it |
| 70, 75, 80, 86, 90 | none | 654 | 373 | 392 | Blackwell cannot run it |
| 86 only | none | 339 | 150 | 77 | every GPU but sm_86 / sm_89 |

Each architecture's machine code adds about 77 MiB, the PTX 138 MiB; the 260 MiB that never change are host
code, of which NVRTC, its PTX compiler and nvJitLink (libcudf's JIT) are 131 MiB and libcudf 49 MiB. The
library has the code of most of libcudf (592 of its 708 MiB of device code come from libcudf): the parts
CreekDB calls (reductions, groupby, sort, joins, strings, Parquet / CSV / JSON) are most of it.

The device code in the library is compressed (`CREEKDB_COMPRESS_FATBIN`, on by default). Fused expression kernels are
compiled at run time by NVRTC as machine code for the device, so they do not need a driver as new as the NVRTC they
were built with.

What differs on older GPUs is speed and size, not results: a T4 has 16 GB of memory, 64 KiB of shared memory per SM
and slow FP64; a V100 has 16 or 32 GB. CreekDB's own kernels use no feature newer than sm_70.

## WebAssembly

WebAssembly is not supported, and will not be: there is no CUDA in a browser. A build with Emscripten stops at the
first line of `CMakeLists.txt` with this explanation. To use a database from a browser, run CreekDB on a server with a GPU.

## Other systems

macOS has no CUDA, and RAPIDS is not built for Windows, so neither can run CreekDB.
