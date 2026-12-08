// SPDX-License-Identifier: BSD-3-Clause
// C ABI between OpenROAD TritonRoute and the HyDRT CUDA maze-search engine.

#pragma once

#include <cstdint>

extern "C" {

// 3-D bounding rectangle for an incremental guide update on layer z.
struct DrtGpuGuideRect {
  int32_t x1;
  int32_t y1;
  int32_t x2;
  int32_t y2;
  int32_t z;
  uint8_t val;
};

// Full routing-grid descriptor passed on initial worker upload.
struct DrtGpuGridParams {
  int32_t xDim;
  int32_t yDim;
  int32_t zDim;
  const void* nodes;              // Host GridNode[N] (16 bytes per node)
  const int32_t* xCoords;         // Track X coordinates, int32_t[xDim]
  const int32_t* yCoords;         // Track Y coordinates, int32_t[yDim]
  const int32_t* zHeights;        // Layer Z coordinates, int32_t[zDim]
  const uint8_t* layerIsHorz;     // Preferred direction per layer (1 = horz)
  const uint32_t* layerBlkPen;    // Blockage penalty per layer
  uint8_t allGuidesOne;           // 1 when followGuide is disabled
  const uint8_t* guides;          // uint8_t[N] when allGuidesOne == 0
};

// Per-search parameters: costs, incremental dirty updates, endpoints, and ROI.
struct DrtGpuSearchParams {
  uint32_t gridCostCfg;
  uint32_t guideCostCfg;
  uint32_t drcCost;
  uint32_t markerCost;
  uint32_t fixedCost;
  uint32_t jumperMult;
  uint8_t allGuidesOne;
  const int32_t* dirtyIdx;        // Modified node indices, int32_t[numDirty]
  const void* dirtyNodes;         // Modified GridNode[numDirty]
  int32_t numDirty;
  const DrtGpuGuideRect* guideOps;
  int32_t numGuideOps;
  const int32_t* srcIdx;          // Source node indices, int32_t[numSrc]
  int32_t numSrc;
  const int32_t* dstIdx;          // Destination node indices, int32_t[numDst]
  int32_t numDst;
  int32_t maxSweepRounds;
  int32_t roiX1;
  int32_t roiY1;
  int32_t roiX2;
  int32_t roiY2;
  uint32_t roiMinExitCost;        // Geometric lower bound for exiting the ROI
};

// Upload a worker's full routing grid to the calling thread's persistent slot.
void* drt_gpu_upload_grid(const DrtGpuGridParams* p, uint64_t workerTag);

// Execute incremental delta sync, Sweep3D relaxation, and on-GPU corner
// traceback. Writes collinear-collapsed corner coordinates into outXYZ and
// returns the number of points (>= 1) on success, or <= 0 if unreachable.
int32_t drt_gpu_search(void* slot,
                       uint64_t workerTag,
                       const DrtGpuSearchParams* sp,
                       int32_t* outXYZ,
                       int32_t maxOutPts,
                       uint32_t* outBestCost,
                       int32_t* outRounds);

// Pre-initialize the CUDA context and pre-allocate the single-slab VRAM pool.
void drt_gpu_warmup(int maxThreads);

// Print aggregate GPU runtime statistics to stderr.
void drt_gpu_print_stats();

// Flush pending dirty nodes onto mainSlot and record a sync event for cloning.
int32_t drt_gpu_sync_dirty(void* mainSlot,
                           uint64_t workerTag,
                           const int32_t* dirtyIdx,
                           const void* dirtyNodes,
                           int32_t numDirty);

// Acquire a pooled clone slot and asynchronously D2D-clone mainSlot's grid.
void* drt_gpu_clone_slot(void* mainSlot, uint64_t workerTag, uint64_t cloneTag);

// Release a clone slot back to the pool.
void drt_gpu_release_clone(void* cloneSlot);

}  // extern "C"
