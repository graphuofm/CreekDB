# Supported platforms

CreekDB is a database engine for the GPU. Rows are processed on an NVIDIA GPU through CUDA: there is **no CPU mode**.

| | |
|---|---|
| GPU | NVIDIA, architecture sm_70 (Volta) or newer: V100, T4 (free Colab), A10, A100, L4, H100 and newer |
| Driver | an NVIDIA driver that supports CUDA 12 |
| Operating system | Linux, x86-64 |
| Build | C++20, CUDA 12, libcudf, libcugraph, RMM; see [getting-started.md](getting-started.md) |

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
| Development (`scripts/build.sh`; `CUDA_ARCH=<nn>` names another architecture) | sm_86 only | sm_86 and newer; on an older GPU the error names the architecture the build needs |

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
