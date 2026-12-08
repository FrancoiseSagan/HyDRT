# HyDRT

**HyDRT** is a CPU–GPU collaborative detailed router built on top of OpenROAD's TritonRoute. It combines a warp-parallel tropical $(\min, +)$ line-sweep GPU engine (*Sweep3D*) with online CPU A\* probing, incremental delta synchronization, and host-side concurrency optimizations while preserving TritonRoute's DRC rules and search-and-repair flow.

## Directory Structure

```text
HyDRT/
├── README.md
├── cuda/
│   ├── Makefile             # Builds libdrt_gpu.so via nvcc
│   ├── drt_gpu_api.h        # C ABI between TritonRoute and the CUDA engine
│   └── drt_gpu_engine.cu    # Sweep3D kernels, CompactNode sync, VRAM slab pools
└── patches/
    └── openroad_hydrt.patch # Unified diff against OpenROAD commit 611c348
```

## Key Components

- **GPU Maze-Search Engine (`cuda/drt_gpu_engine.cu`)**:
  - 3-phase warp-parallel *Sweep3D* (`PrefSweep`, `ViaSweep`, `NonPrefSweep`) using 5-step Kogge–Stone register-shuffle scans and 3-tier activity masks.
  - 4-byte `CompactNode` representation, register-only ROI-compact launch, admissible bounding-box A\* pruning, warm-start two-stage repair ROI, and warp-accelerated corner traceback.
  - Pre-warmed single-slab 32-slot VRAM/pinned host pool and 16-slot D2D clone pool.
- **OpenROAD Integration & Host Optimizations (`patches/openroad_hydrt.patch`)**:
  - Online CPU A\* probe with sub-millisecond early-bailout controller and seamless CPU fallback.
  - $0 \leftrightarrow 1$ bitset-filtered delta tracking, sparse $O(|\text{touched}|)$ grid resets, contiguous-interval cost stamping, `FlexGC` fast paths, persistent multi-source Dijkstra connectivity, auto-gated precedence-DAG / LPT worker scheduling, adaptive inner thread pool (`DrtInnerPool`), and disjoint-bbox speculative multi-net GPU batching.

## Build Instructions

### Prerequisites

- Linux x86_64 with an NVIDIA GPU and CUDA Toolkit (`nvcc`)
- Upstream OpenROAD checked out at commit `611c348` (Bazel or CMake build toolchain)

### 1. Build the CUDA Library

Set `ARCH` to match your target GPU architecture (default `sm_120`):

```bash
cd cuda
make ARCH=sm_120
```

This produces `cuda/libdrt_gpu.so`.

### 2. Apply the Patch and Build OpenROAD

```bash
cd /path/to/OpenROAD
git checkout 611c348
git apply /path/to/HyDRT/patches/openroad_hydrt.patch
bazel build -c opt //:openroad
```

## Usage

Enable HyDRT at runtime via environment variables when invoking `openroad`:

```bash
DRT_GPU=1 \
DRT_GPU_LIB=/path/to/HyDRT/cuda/libdrt_gpu.so \
/path/to/openroad -threads 24 -exit your_route.tcl
```

### Main Runtime Controls

| Variable | Default | Description |
|---|---:|---|
| `DRT_GPU` | `0` | Set to `1` to enable GPU offload. |
| `DRT_GPU_LIB` | — | Path to `libdrt_gpu.so`. |
| `DRT_GPU_PROBE_GUIDED` | `500` | CPU A\* pop budget for guided iterations (I0–I2). |
| `DRT_GPU_PROBE_REPAIR` | `400` | CPU A\* pop budget for repair iterations (I3+). |
| `DRT_GPU_SYNERGY` | `1` | Enable online early-bailout controller (`fast=120`, `mid=220`). |
| `DRT_GPU_REPAIR_ROI` | `32` | Stage-1 repair ROI padding in tracks (`0` disables repair ROI). |
| `DRT_DAG` | auto | Precedence-DAG scheduler (`<= 1,024` tiles by default; `0`/`1` forces). |
| `DRT_LPT` | `1` | Batch-local LPT ordering for 4-color batches. |
| `DRT_SPEC_BATCH` | `1` | Disjoint-bbox speculative multi-net GPU batching on large repair tiles. |

## License

BSD-3-Clause (matching OpenROAD / TritonRoute).
