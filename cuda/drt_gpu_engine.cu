// SPDX-License-Identifier: BSD-3-Clause
// HyDRT CUDA Maze-Search Engine (Sweep3D).
//
// Implements warp-parallel tropical (min, +) line-sweep relaxation over
// 4-byte CompactNode routing grids, with register-only ROI-compact launch,
// bounding-box A* pruning, warm-start two-stage repair ROI, speculative
// corner traceback, and pre-warmed VRAM/pinned slab pools.

#include "drt_gpu_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

static constexpr int PREFETCH_PTS = 64;
static constexpr int MAX_OUT_PTS = 2048;
static constexpr int MAX_LAYERS = 16;

// Pre-warmed single-slab VRAM pool parameters (small grids touch only the active prefix).
static constexpr int POOL_SLOTS = 32;
static constexpr size_t POOL_NODES = 4194304;
static constexpr size_t POOL_PLANES = 1048576;
static constexpr size_t POOL_COORDS = 2048;
static constexpr size_t POOL_Z = 32;
static constexpr size_t POOL_LINES = 32768;
static constexpr size_t POOL_PREV_SD = 16384;
static constexpr size_t POOL_PACK_BYTES = 4 * 1024 * 1024;
static constexpr size_t HOST_PINNED_PACK_BYTES = 512 * 1024;
static constexpr size_t HOST_PINNED_CNODES = 524288;

struct alignas(16) GridNode {
  uint8_t flags0;
  uint8_t flags1;
  uint8_t routeShapeCostPlanar;
  uint8_t routeShapeCostVia;
  uint8_t markerCostPlanar;
  uint8_t markerCostVia;
  uint8_t fixedShapeCostVia;
  uint8_t fixedShapeCostPlanarHorz;
  uint8_t fixedShapeCostPlanarVert;
  uint8_t routeShapeCostPlanarNDR;
  uint8_t routeShapeCostViaNDR;
  uint8_t fixedShapeCostViaNDR;
  uint8_t fixedShapeCostPlanarHorzNDR;
  uint8_t fixedShapeCostPlanarVertNDR;
  uint8_t pad0;
  uint8_t pad1;
};
static_assert(sizeof(GridNode) == 16, "GridNode must be 16 bytes");

static constexpr uint32_t CN_NODE_MASK = 0x0000FFFFu;
static constexpr uint32_t CN_BIT_GUIDE = 1u << 16;
static constexpr uint32_t CN_BIT_DST   = 1u << 17;
static constexpr uint32_t CN_BIT_SRC   = 1u << 18;

static inline uint32_t packNodeBits16(const GridNode& n) {
  uint32_t b = static_cast<uint32_t>(n.flags0 & 0x3Fu);
  uint32_t f1 = n.flags1;
  uint32_t gap = ((f1 >> 2u) | (f1 >> 5u)) & 0x7u;
  b |= (gap << 6u);
  if (n.routeShapeCostPlanar)     b |= (1u << 9u);
  if (n.markerCostPlanar)         b |= (1u << 10u);
  if (n.fixedShapeCostPlanarHorz) b |= (1u << 11u);
  if (n.fixedShapeCostPlanarVert) b |= (1u << 12u);
  if (n.routeShapeCostVia)        b |= (1u << 13u);
  if (n.markerCostVia)            b |= (1u << 14u);
  if (((f1 & 2u) == 0u) && n.fixedShapeCostVia) b |= (1u << 15u);
  return b;
}

enum Dir : uint8_t {
  DIR_UNKNOWN = 0,
  DIR_D = 1,
  DIR_S = 2,
  DIR_W = 3,
  DIR_E = 4,
  DIR_N = 5,
  DIR_U = 6,
  DIR_SRC = 7
};

static constexpr uint32_t INF32 = 0x7FFFFFFFu;
static constexpr uint64_t INF_PACK = (static_cast<uint64_t>(INF32) << 32) | 0xFFFFFFFFULL;

// Per-search grid, cost, and ROI configuration cached in scalar registers.
struct GridCfg {
  int32_t xDim;
  int32_t yDim;
  int32_t zDim;
  int32_t planeSize;
  int32_t numNodes;
  int32_t numPrefLines;
  int32_t numNonPrefLines;
  int32_t roiX1;
  int32_t roiY1;
  int32_t roiX2;
  int32_t roiY2;
  int32_t roiPrefTotal;
  int32_t roiNonPrefTotal;
  uint32_t gridCostCfg;
  uint32_t drcCost;
  uint32_t markerCost;
  uint32_t fixedCost;
  uint32_t guideMultEff;
  uint8_t allGuidesOne;
  uint8_t useRoi;
  uint16_t layerPrefMask;
  uint16_t layerNonPrefMask;
  uint16_t padMask;
  int32_t dstMinX;
  int32_t dstMaxX;
  int32_t dstMinY;
  int32_t dstMaxY;
  uint32_t roiMinExitCost;
};

struct SearchOutHdr {
  int32_t pathLen;
  int32_t pathHasPenalty;
  unsigned long long bestDstPack;
};

struct SearchResultPack {
  int32_t anyChanged;
  int32_t pad;
  SearchOutHdr hdr;
  int32_t prefXYZ[PREFETCH_PTS * 3];
};

__device__ __forceinline__ uint32_t satAdd32(uint32_t a, uint32_t b) {
  if (a >= INF32 || b >= INF32) return INF32;
  uint32_t s = a + b;
  return (s < a || s > INF32) ? INF32 : s;
}

__device__ __forceinline__ uint32_t axisDistToInterval(int32_t c, int32_t lo, int32_t hi) {
  return (c < lo) ? static_cast<uint32_t>(lo - c)
                  : ((c > hi) ? static_cast<uint32_t>(c - hi) : 0u);
}

__device__ __forceinline__ int dGridIdx(int x, int y, int z,
                                        int xDim, int yDim, int planeSize,
                                        uint8_t isHorz) {
  return z * planeSize + (isHorz ? (x + y * xDim) : (y + x * yDim));
}

__device__ __forceinline__ uint32_t planarEdgeCostC(
    uint32_t cnode,
    uint32_t nnode,
    uint32_t isEast,
    uint32_t edgeLen,
    uint32_t blockPenaltyZ,
    const GridCfg& w) {
  const uint32_t edgeBit = isEast ? 0u : 1u;
  if (((cnode >> edgeBit) & 1u) == 0u) return INF32;

  uint64_t mult = 1ull;
  if ((cnode >> (6u + edgeBit)) & 1u) mult += w.gridCostCfg;
  if (nnode & (1u << 9u))             mult += w.drcCost;
  if (nnode & (1u << 10u))            mult += w.markerCost;
  if (nnode & (isEast ? (1u << 11u) : (1u << 12u))) mult += w.fixedCost;
  if (!w.allGuidesOne && !(nnode & CN_BIT_GUIDE))   mult += w.guideMultEff;
  uint64_t cost = mult * static_cast<uint64_t>(edgeLen);
  if ((cnode >> (3u + edgeBit)) & 1u) cost += static_cast<uint64_t>(blockPenaltyZ);
  return (cost >= INF32) ? (INF32 - 1u) : static_cast<uint32_t>(cost);
}

__device__ __forceinline__ uint32_t viaEdgeCostC(
    uint32_t cnode,
    uint32_t nGuideBit,
    uint32_t edgeLen,
    uint32_t blockPenaltySrcZ,
    const GridCfg& w) {
  if ((cnode & (1u << 2u)) == 0u) return INF32;

  uint64_t mult = 1ull;
  if (cnode & (1u << 8u))  mult += w.gridCostCfg;
  if (cnode & (1u << 13u)) mult += w.drcCost;
  if (cnode & (1u << 14u)) mult += w.markerCost;
  if (cnode & (1u << 15u)) mult += w.fixedCost;
  if (!w.allGuidesOne && !nGuideBit) mult += w.guideMultEff;
  uint64_t cost = mult * static_cast<uint64_t>(edgeLen);
  if (cnode & (1u << 5u))  cost += static_cast<uint64_t>(blockPenaltySrcZ);
  return (cost >= INF32) ? (INF32 - 1u) : static_cast<uint32_t>(cost);
}

// Register-only ROI task decoders mapping warp indices to (layer z, local track).
__device__ __forceinline__ void decodeRoiPrefTask(
    int roiTaskIdx, int zDim, int roiW, int roiH,
    const uint8_t* __restrict__ isHorz, int& outZ, int& outLocalL) {
  int rem = roiTaskIdx;
  for (int z = 0; z < zDim; ++z) {
    int cnt = isHorz[z] ? roiH : roiW;
    if (rem < cnt) {
      outZ = z;
      outLocalL = rem;
      return;
    }
    rem -= cnt;
  }
  outZ = zDim - 1;
  outLocalL = 0;
}

__device__ __forceinline__ void decodeRoiNonPrefTask(
    int roiTaskIdx, int zDim, int roiW, int roiH,
    const uint8_t* __restrict__ isHorz, int& outZ, int& outLocalL) {
  int rem = roiTaskIdx;
  for (int z = 0; z < zDim; ++z) {
    int cnt = isHorz[z] ? roiW : roiH;
    if (rem < cnt) {
      outZ = z;
      outLocalL = rem;
      return;
    }
    rem -= cnt;
  }
  outZ = zDim - 1;
  outLocalL = 0;
}


// ============================================================================
// Search Preparation, State Clearing, and Warm-Start ROI Boundary Activation
// ============================================================================
__global__ void prepSearchKernel(
    const GridCfg* __restrict__ cfgPtr,
    uint32_t* __restrict__ cNodes,
    const uint8_t* __restrict__ isHorz,
    const int32_t* __restrict__ layerPrefOffs,
    const int32_t* __restrict__ layerNonPrefOffs,
    uint32_t* __restrict__ dist,
    uint8_t* __restrict__ prefActive,
    uint8_t* __restrict__ nonPrefActive,
    uint8_t* __restrict__ pillarActive,
    unsigned long long* __restrict__ bestDstPack,
    int fullClearSrcDst,
    int32_t clrX1,
    int32_t clrY1,
    int32_t clrX2,
    int32_t clrY2) {
  const GridCfg w = *cfgPtr;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  if (tid == 0) *bestDstPack = INF_PACK;

  if (fullClearSrcDst) {
    for (int i = tid; i < w.numNodes; i += stride) {
      dist[i] = INF32;
      cNodes[i] &= ~(CN_BIT_DST | CN_BIT_SRC);
    }
    for (int i = tid; i < w.numPrefLines; i += stride) prefActive[i] = 0;
    for (int i = tid; i < w.numNonPrefLines; i += stride) nonPrefActive[i] = 0;
    for (int i = tid; i < w.planeSize; i += stride) pillarActive[i] = 0;
  } else if (clrX1 > 0 || clrY1 > 0 || clrX2 < w.xDim - 1 || clrY2 < w.yDim - 1) {
    const int clrW = clrX2 - clrX1 + 1;
    const int clrH = clrY2 - clrY1 + 1;
    const int clrPlane = clrW * clrH;
    const int clrTotal = clrPlane * w.zDim;
    for (int k = tid; k < clrTotal; k += stride) {
      const int z = k / clrPlane;
      const int rem = k - z * clrPlane;
      const uint8_t isH = isHorz[z];
      int idx;
      if (isH) {
        const int ly = rem / clrW;
        const int lx = rem - ly * clrW;
        idx = z * w.planeSize + (clrY1 + ly) * w.xDim + (clrX1 + lx);
      } else {
        const int lx = rem / clrH;
        const int ly = rem - lx * clrH;
        idx = z * w.planeSize + (clrX1 + lx) * w.yDim + (clrY1 + ly);
      }
      dist[idx] = INF32;
    }
    for (int k = tid; k < clrPlane; k += stride) {
      const int ly = k / clrW;
      const int lx = k - ly * clrW;
      pillarActive[(clrY1 + ly) * w.xDim + (clrX1 + lx)] = 0;
    }
    for (int i = tid; i < w.numPrefLines; i += stride) prefActive[i] = 0;
    for (int i = tid; i < w.numNonPrefLines; i += stride) nonPrefActive[i] = 0;
  } else {
    for (int i = tid; i < w.numNodes; i += stride) dist[i] = INF32;
    for (int i = tid; i < w.numPrefLines; i += stride) prefActive[i] = 0;
    for (int i = tid; i < w.numNonPrefLines; i += stride) nonPrefActive[i] = 0;
    for (int i = tid; i < w.planeSize; i += stride) pillarActive[i] = 0;
  }
}

// Warm-start Stage-2 ROI expansion: activate ROI perimeter lines that can
// strictly improve upon the Stage-1 best destination cost.
__global__ void activateRoiBoundaryKernel(
    const GridCfg* __restrict__ cfgPtr,
    const uint32_t* __restrict__ dist,
    const int32_t* __restrict__ xCoords,
    const int32_t* __restrict__ yCoords,
    const uint8_t* __restrict__ isHorz,
    const int32_t* __restrict__ layerPrefOffs,
    const int32_t* __restrict__ layerNonPrefOffs,
    const unsigned long long* __restrict__ bestDstPack,
    uint8_t* __restrict__ prefActive,
    uint8_t* __restrict__ nonPrefActive,
    int32_t oldX1,
    int32_t oldY1,
    int32_t oldX2,
    int32_t oldY2) {
  const GridCfg w = *cfgPtr;
  const uint32_t bound = static_cast<uint32_t>(*bestDstPack >> 32);
  if (bound == 0u) return;

  const int oldW = oldX2 - oldX1 + 1;
  const int oldH = oldY2 - oldY1 + 1;
  const int perLayer = oldW + oldH;
  const int total = w.zDim * perLayer;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int k = tid; k < total; k += stride) {
    const int z = k / perLayer;
    const int rem = k - z * perLayer;
    const uint8_t isH = isHorz[z];
    const int baseZ = z * w.planeSize;
    if (rem < oldH) {
      const int y = oldY1 + rem;
      const uint32_t hY = axisDistToInterval(yCoords[y], w.dstMinY, w.dstMaxY);
      if (bound < INF32 && hY >= bound) continue;
      bool act = false;
      if (oldX1 > 0) {
        const int idx = baseZ + (isH ? (oldX1 + y * w.xDim) : (y + oldX1 * w.yDim));
        const uint32_t d = dist[idx];
        if (d < bound) {
          const uint32_t stepLen = static_cast<uint32_t>(xCoords[oldX1] - xCoords[oldX1 - 1]);
          const uint32_t hX = axisDistToInterval(xCoords[oldX1 - 1], w.dstMinX, w.dstMaxX);
          if (satAdd32(satAdd32(d, stepLen), satAdd32(hX, hY)) < bound) act = true;
        }
      }
      if (!act && oldX2 < w.xDim - 1) {
        const int idx = baseZ + (isH ? (oldX2 + y * w.xDim) : (y + oldX2 * w.yDim));
        const uint32_t d = dist[idx];
        if (d < bound) {
          const uint32_t stepLen = static_cast<uint32_t>(xCoords[oldX2 + 1] - xCoords[oldX2]);
          const uint32_t hX = axisDistToInterval(xCoords[oldX2 + 1], w.dstMinX, w.dstMaxX);
          if (satAdd32(satAdd32(d, stepLen), satAdd32(hX, hY)) < bound) act = true;
        }
      }
      if (act) {
        if (isH) {
          if (z >= 16 || ((w.layerPrefMask >> z) & 1u)) prefActive[layerPrefOffs[z] + y] = 1;
        } else {
          if (z >= 16 || ((w.layerNonPrefMask >> z) & 1u)) nonPrefActive[layerNonPrefOffs[z] + y] = 1;
        }
      }
    } else {
      const int x = oldX1 + (rem - oldH);
      const uint32_t hX = axisDistToInterval(xCoords[x], w.dstMinX, w.dstMaxX);
      if (bound < INF32 && hX >= bound) continue;
      bool act = false;
      if (oldY1 > 0) {
        const int idx = baseZ + (isH ? (x + oldY1 * w.xDim) : (oldY1 + x * w.yDim));
        const uint32_t d = dist[idx];
        if (d < bound) {
          const uint32_t stepLen = static_cast<uint32_t>(yCoords[oldY1] - yCoords[oldY1 - 1]);
          const uint32_t hY = axisDistToInterval(yCoords[oldY1 - 1], w.dstMinY, w.dstMaxY);
          if (satAdd32(satAdd32(d, stepLen), satAdd32(hX, hY)) < bound) act = true;
        }
      }
      if (!act && oldY2 < w.yDim - 1) {
        const int idx = baseZ + (isH ? (x + oldY2 * w.xDim) : (oldY2 + x * w.yDim));
        const uint32_t d = dist[idx];
        if (d < bound) {
          const uint32_t stepLen = static_cast<uint32_t>(yCoords[oldY2 + 1] - yCoords[oldY2]);
          const uint32_t hY = axisDistToInterval(yCoords[oldY2 + 1], w.dstMinY, w.dstMaxY);
          if (satAdd32(satAdd32(d, stepLen), satAdd32(hX, hY)) < bound) act = true;
        }
      }
      if (act) {
        if (!isH) {
          if (z >= 16 || ((w.layerPrefMask >> z) & 1u)) prefActive[layerPrefOffs[z] + x] = 1;
        } else {
          if (z >= 16 || ((w.layerNonPrefMask >> z) & 1u)) nonPrefActive[layerNonPrefOffs[z] + x] = 1;
        }
      }
    }
  }
}

__global__ void applyDirtyKernel(
    uint32_t* __restrict__ cNodes,
    const int32_t* __restrict__ dirtyIdx,
    const uint32_t* __restrict__ dirtyBits16,
    int numDirty) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < numDirty; i += stride) {
    int idx = dirtyIdx[i];
    cNodes[idx] = (cNodes[idx] & ~CN_NODE_MASK) | dirtyBits16[i];
  }
}

__global__ void applyGuideOpsKernel(
    const GridCfg* __restrict__ cfgPtr,
    uint32_t* __restrict__ cNodes,
    const uint8_t* __restrict__ isHorz,
    const DrtGpuGuideRect* __restrict__ guideOps,
    int startOp,
    int numOps) {
  const GridCfg w = *cfgPtr;
  if (w.allGuidesOne || numOps <= 0) return;
  if (numOps == 1) {
    const DrtGpuGuideRect r = guideOps[startOp];
    int dx = r.x2 - r.x1 + 1;
    int dy = r.y2 - r.y1 + 1;
    if (dx > 0 && dy > 0) {
      int total = dx * dy;
      uint8_t isH = isHorz[r.z];
      int baseZ = r.z * w.planeSize;
      uint32_t gBit = r.val ? CN_BIT_GUIDE : 0u;
      const int tid = blockIdx.x * blockDim.x + threadIdx.x;
      const int stride = gridDim.x * blockDim.x;
      for (int k = tid; k < total; k += stride) {
        int idx;
        if (isH) {
          int ly = k / dx;
          int lx = k - ly * dx;
          idx = baseZ + (r.x1 + lx) + (r.y1 + ly) * w.xDim;
        } else {
          int lx = k / dy;
          int ly = k - lx * dy;
          idx = baseZ + (r.y1 + ly) + (r.x1 + lx) * w.yDim;
        }
        cNodes[idx] = (cNodes[idx] & ~CN_BIT_GUIDE) | gBit;
      }
    }
    return;
  }
  for (int op = startOp + blockIdx.x; op < startOp + numOps; op += gridDim.x) {
    const DrtGpuGuideRect r = guideOps[op];
    int dx = r.x2 - r.x1 + 1;
    int dy = r.y2 - r.y1 + 1;
    if (dx > 0 && dy > 0) {
      int total = dx * dy;
      uint8_t isH = isHorz[r.z];
      int baseZ = r.z * w.planeSize;
      uint32_t gBit = r.val ? CN_BIT_GUIDE : 0u;
      for (int k = threadIdx.x; k < total; k += blockDim.x) {
        int idx;
        if (isH) {
          int ly = k / dx;
          int lx = k - ly * dx;
          idx = baseZ + (r.x1 + lx) + (r.y1 + ly) * w.xDim;
        } else {
          int lx = k / dy;
          int ly = k - lx * dy;
          idx = baseZ + (r.y1 + ly) + (r.x1 + lx) * w.yDim;
        }
        cNodes[idx] = (cNodes[idx] & ~CN_BIT_GUIDE) | gBit;
      }
    }
  }
}

__global__ void clearPrevSrcDstKernel(
    uint32_t* __restrict__ cNodes,
    const int32_t* __restrict__ prevSrcIdx,
    int prevNumSrc,
    const int32_t* __restrict__ prevDstIdx,
    int prevNumDst) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < prevNumSrc; i += stride) {
    atomicAnd(&cNodes[prevSrcIdx[i]], ~CN_BIT_SRC);
  }
  for (int i = tid; i < prevNumDst; i += stride) {
    atomicAnd(&cNodes[prevDstIdx[i]], ~CN_BIT_DST);
  }
}

__global__ void seedDstMultiKernel(
    uint32_t* __restrict__ cNodes,
    const int32_t* __restrict__ dstIdx,
    int32_t* __restrict__ outPrevDstIdx,
    int numDst) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < numDst; i += stride) {
    int idx = dstIdx[i];
    atomicOr(&cNodes[idx], CN_BIT_DST);
    outPrevDstIdx[i] = idx;
  }
}

__global__ void seedSrcMultiKernel(
    const GridCfg* __restrict__ cfgPtr,
    uint32_t* __restrict__ cNodes,
    const int32_t* __restrict__ srcIdx,
    int32_t* __restrict__ outPrevSrcIdx,
    int numSrc,
    const uint8_t* __restrict__ isHorz,
    const int32_t* __restrict__ layerPrefOffs,
    const int32_t* __restrict__ layerNonPrefOffs,
    uint32_t* __restrict__ dist,
    uint8_t* __restrict__ prevDir,
    uint8_t* __restrict__ prefActive,
    uint8_t* __restrict__ nonPrefActive,
    uint8_t* __restrict__ pillarActive,
    unsigned long long* __restrict__ bestDstPack) {
  const GridCfg w = *cfgPtr;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < numSrc; i += stride) {
    int idx = srcIdx[i];
    outPrevSrcIdx[i] = idx;
    uint32_t prevC = atomicOr(&cNodes[idx], CN_BIT_SRC);
    dist[idx] = 0u;
    prevDir[idx] = DIR_SRC;
    if (prevC & CN_BIT_DST) {
      atomicMin(bestDstPack, static_cast<unsigned long long>(idx));
    }
    int z = idx / w.planeSize;
    int rem = idx - z * w.planeSize;
    uint8_t isH = isHorz[z];
    int x = isH ? (rem % w.xDim) : (rem / w.yDim);
    int y = isH ? (rem / w.xDim) : (rem % w.yDim);
    if (z >= 16 || ((w.layerPrefMask >> z) & 1u)) {
      prefActive[layerPrefOffs[z] + (isH ? y : x)] = 1;
    }
    if (z >= 16 || ((w.layerNonPrefMask >> z) & 1u)) {
      nonPrefActive[layerNonPrefOffs[z] + (isH ? x : y)] = 1;
    }
    pillarActive[y * w.xDim + x] = 1;
  }
}

// Single-block fused clear + seed kernel for nets with <= 1,024 src/dst pins.
__global__ void seedSrcDstKernel(
    const GridCfg* __restrict__ cfgPtr,
    uint32_t* __restrict__ cNodes,
    const int32_t* prevSrcIdx,
    int prevNumSrc,
    const int32_t* prevDstIdx,
    int prevNumDst,
    const int32_t* __restrict__ dstIdx,
    int32_t* outPrevDstIdx,
    int numDst,
    const int32_t* __restrict__ srcIdx,
    int32_t* outPrevSrcIdx,
    int numSrc,
    const uint8_t* __restrict__ isHorz,
    const int32_t* __restrict__ layerPrefOffs,
    const int32_t* __restrict__ layerNonPrefOffs,
    uint32_t* __restrict__ dist,
    uint8_t* __restrict__ prevDir,
    uint8_t* __restrict__ prefActive,
    uint8_t* __restrict__ nonPrefActive,
    uint8_t* __restrict__ pillarActive,
    unsigned long long* __restrict__ bestDstPack,
    int skipPrevClear) {
  const GridCfg w = *cfgPtr;

  if (!skipPrevClear) {
    for (int i = threadIdx.x; i < prevNumSrc; i += blockDim.x) {
      atomicAnd(&cNodes[prevSrcIdx[i]], ~CN_BIT_SRC);
    }
    for (int i = threadIdx.x; i < prevNumDst; i += blockDim.x) {
      atomicAnd(&cNodes[prevDstIdx[i]], ~CN_BIT_DST);
    }
    __syncthreads();
  }

  for (int i = threadIdx.x; i < numDst; i += blockDim.x) {
    int idx = dstIdx[i];
    atomicOr(&cNodes[idx], CN_BIT_DST);
    outPrevDstIdx[i] = idx;
  }
  __syncthreads();

  for (int i = threadIdx.x; i < numSrc; i += blockDim.x) {
    int idx = srcIdx[i];
    outPrevSrcIdx[i] = idx;
    uint32_t prevC = atomicOr(&cNodes[idx], CN_BIT_SRC);
    dist[idx] = 0u;
    prevDir[idx] = DIR_SRC;
    if (prevC & CN_BIT_DST) {
      atomicMin(bestDstPack, static_cast<unsigned long long>(idx));
    }
    int z = idx / w.planeSize;
    int rem = idx - z * w.planeSize;
    uint8_t isH = isHorz[z];
    int x = isH ? (rem % w.xDim) : (rem / w.yDim);
    int y = isH ? (rem / w.xDim) : (rem % w.yDim);
    if (z >= 16 || ((w.layerPrefMask >> z) & 1u)) {
      prefActive[layerPrefOffs[z] + (isH ? y : x)] = 1;
    }
    if (z >= 16 || ((w.layerNonPrefMask >> z) & 1u)) {
      nonPrefActive[layerNonPrefOffs[z] + (isH ? x : y)] = 1;
    }
    pillarActive[y * w.xDim + x] = 1;
  }
}

// ============================================================================
// Sweep3D Phase 1: Preferred-Direction Track Sweep (32-Lane Warp Scan)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void prefSweepKernel(
    const GridCfg* __restrict__ cfgPtr,
    const uint32_t* __restrict__ cNodes,
    const int32_t* __restrict__ xCoords,
    const int32_t* __restrict__ yCoords,
    const uint8_t* __restrict__ isHorz,
    const uint32_t* __restrict__ blkPen,
    const int32_t* __restrict__ layerPrefOffs,
    const int32_t* __restrict__ layerNonPrefOffs,
    uint32_t* __restrict__ dist,
    uint8_t* __restrict__ prevDir,
    uint8_t* __restrict__ prefActive,
    uint8_t* __restrict__ nonPrefActive,
    uint8_t* __restrict__ pillarActive,
    unsigned long long* __restrict__ bestDstPack,
    int32_t* __restrict__ anyChanged) {
  const GridCfg w = *cfgPtr;
  const int roiTaskIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (roiTaskIdx >= w.roiPrefTotal) return;

  const int lane = threadIdx.x & 31;
  int z = 0, localLine = 0;
  if (lane == 0) {
    decodeRoiPrefTask(roiTaskIdx, w.zDim, w.roiX2 - w.roiX1 + 1, w.roiY2 - w.roiY1 + 1,
                      isHorz, z, localLine);
  }
  z = __shfl_sync(0xFFFFFFFFu, z, 0);
  localLine = __shfl_sync(0xFFFFFFFFu, localLine, 0);
  if (z < 16 && (((w.layerPrefMask >> z) & 1u) == 0u)) return;

  const uint8_t isH = isHorz[z];
  const int lineIdx = (isH ? w.roiY1 : w.roiX1) + localLine;
  const int globalTaskIdx = layerPrefOffs[z] + lineIdx;

  int isActive = (lane == 0) ? static_cast<int>(prefActive[globalTaskIdx]) : 0;
  isActive = __shfl_sync(0xFFFFFFFFu, isActive, 0);
  if (!isActive) return;
  if (lane == 0) prefActive[globalTaskIdx] = 0;

  uint32_t bound = (lane == 0) ? static_cast<uint32_t>(*bestDstPack >> 32) : 0u;
  bound = __shfl_sync(0xFFFFFFFFu, bound, 0);
  if (bound == 0u) return;

  const bool hasNonPrefLayer = (z >= 16) || (((w.layerNonPrefMask >> z) & 1u) != 0u);

  const uint32_t hFixed = axisDistToInterval(
      isH ? yCoords[lineIdx] : xCoords[lineIdx],
      isH ? w.dstMinY : w.dstMinX,
      isH ? w.dstMaxY : w.dstMaxX);
  if (bound < INF32 && hFixed >= bound) return;
  const uint32_t effBound = (bound < INF32) ? (bound - hFixed) : INF32;
  const int32_t axisMin = isH ? w.dstMinX : w.dstMinY;
  const int32_t axisMax = isH ? w.dstMaxX : w.dstMaxY;
  const int64_t minReach = static_cast<int64_t>(axisMin) - static_cast<int64_t>(effBound);
  const int64_t maxReach = static_cast<int64_t>(axisMax) + static_cast<int64_t>(effBound);

  const int loIdx = isH ? w.roiX1 : w.roiY1;
  const int hiIdx = isH ? w.roiX2 : w.roiY2;
  const int len = isH ? w.xDim : w.yDim;
  const uint32_t blockPen = blkPen[z];
  const uint32_t isEast = isH ? 1u : 0u;
  const uint8_t fwdDir = isH ? DIR_E : DIR_N;
  const uint8_t bwdDir = isH ? DIR_W : DIR_S;
  const int32_t* coords = isH ? xCoords : yCoords;

  const int lineNodeOff = z * w.planeSize + lineIdx * len;
  const uint32_t* lineCNodes = cNodes + lineNodeOff;
  uint32_t* lineDist = dist + lineNodeOff;
  uint8_t* linePrev = prevDir + lineNodeOff;
  const int npBase = layerNonPrefOffs[z];

  int changed = 0;
  const int spanLen = hiIdx - loIdx + 1;

  // Forward pass (+axis)
  uint32_t carryR = INF32;
  uint32_t carryNode = 0u;
  int32_t carryCoord = 0;

  for (int baseOff = 0; baseOff < spanLen; baseOff += 32) {
    if (effBound < INF32) {
      const int cLo = loIdx + baseOff;
      const int cHi = (cLo + 31 <= hiIdx) ? (cLo + 31) : hiIdx;
      if (static_cast<int64_t>(coords[cLo]) >= maxReach) break;
      if (static_cast<int64_t>(coords[cHi]) <= minReach) {
        carryR = INF32;
        continue;
      }
    }
    const int i = loIdx + baseOff + lane;
    const bool valid = (i <= hiIdx);
    uint32_t myDist = valid ? lineDist[i] : INF32;

    if (carryR >= effBound && __all_sync(0xFFFFFFFFu, myDist >= effBound)) {
      carryR = INF32;
      continue;
    }

    uint32_t myNode = 0u;
    uint8_t myPrev = DIR_UNKNOWN;
    int32_t myCoord = 0;
    if (valid) {
      myNode = lineCNodes[i];
      myPrev = linePrev[i];
      myCoord = coords[i];
    }
    const uint32_t hAxis = valid ? axisDistToInterval(myCoord, axisMin, axisMax) : 0u;
    const uint32_t laneBound = (effBound < INF32) ? ((effBound > hAxis) ? (effBound - hAxis) : 0u) : INF32;

    uint32_t prevNode = __shfl_up_sync(0xFFFFFFFFu, myNode, 1);
    int32_t prevCoord = __shfl_up_sync(0xFFFFFFFFu, myCoord, 1);

    uint32_t w_in = INF32;
    if (valid && i > loIdx) {
      if (lane == 0) {
        if (carryR < effBound) {
          uint32_t elen = static_cast<uint32_t>(myCoord - carryCoord);
          w_in = planarEdgeCostC(carryNode, myNode, isEast, elen, blockPen, w);
        }
      } else {
        uint32_t elen = static_cast<uint32_t>(myCoord - prevCoord);
        w_in = planarEdgeCostC(prevNode, myNode, isEast, elen, blockPen, w);
      }
    }

    uint32_t bendAdd = (myPrev == fwdDir || myPrev == DIR_SRC) ? 0u : 1u;
    uint32_t startCost = (myDist < laneBound) ? satAdd32(myDist, bendAdd) : INF32;

    uint32_t A = (lane == 0) ? INF32 : w_in;
    uint32_t B = startCost;
    if (lane == 0 && baseOff > 0 && carryR < effBound) {
      uint32_t fromCarry = satAdd32(carryR, w_in);
      if (fromCarry < B) B = fromCarry;
    }

    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      uint32_t prevA = __shfl_up_sync(0xFFFFFFFFu, A, offset);
      uint32_t prevB = __shfl_up_sync(0xFFFFFFFFu, B, offset);
      if (lane >= offset) {
        uint32_t candB = satAdd32(prevB, A);
        B = (candB < B) ? candB : B;
        A = satAdd32(prevA, A);
      }
    }

    uint32_t prevR = __shfl_up_sync(0xFFFFFFFFu, B, 1);
    uint32_t arrive = (lane == 0) ? satAdd32(carryR, w_in) : satAdd32(prevR, w_in);

    if (valid && i > loIdx && arrive < myDist && arrive < laneBound) {
      lineDist[i] = arrive;
      linePrev[i] = fwdDir;
      if (hasNonPrefLayer) nonPrefActive[npBase + i] = 1;
      int pIdx = isH ? (lineIdx * w.xDim + i) : (i * w.xDim + lineIdx);
      pillarActive[pIdx] = 1;
      if (myNode & CN_BIT_DST) {
        unsigned long long pack = (static_cast<unsigned long long>(arrive) << 32) |
                                  static_cast<unsigned long long>(lineNodeOff + i);
        atomicMin(bestDstPack, pack);
      }
      changed = 1;
    }

    uint32_t endB = __shfl_sync(0xFFFFFFFFu, B, 31);
    uint32_t endLB = __shfl_sync(0xFFFFFFFFu, laneBound, 31);
    carryR = (endB < endLB) ? endB : INF32;
    carryNode = __shfl_sync(0xFFFFFFFFu, myNode, 31);
    carryCoord = __shfl_sync(0xFFFFFFFFu, myCoord, 31);
  }

  // Backward pass (-axis)
  carryR = INF32;
  carryCoord = 0;
  const int numChunks = (spanLen + 31) >> 5;
  for (int chunk = numChunks - 1; chunk >= 0; --chunk) {
    const int baseOff = chunk << 5;
    if (effBound < INF32) {
      const int cLo = loIdx + baseOff;
      const int cHi = (cLo + 31 <= hiIdx) ? (cLo + 31) : hiIdx;
      if (static_cast<int64_t>(coords[cHi]) <= minReach) break;
      if (static_cast<int64_t>(coords[cLo]) >= maxReach) {
        carryR = INF32;
        continue;
      }
    }
    const int i = loIdx + baseOff + lane;
    const bool valid = (i <= hiIdx);
    uint32_t myDist = valid ? lineDist[i] : INF32;

    if (carryR >= effBound && __all_sync(0xFFFFFFFFu, myDist >= effBound)) {
      carryR = INF32;
      continue;
    }

    uint32_t myNode = 0u;
    uint8_t myPrev = DIR_UNKNOWN;
    int32_t myCoord = 0;
    if (valid) {
      myNode = lineCNodes[i];
      myPrev = linePrev[i];
      myCoord = coords[i];
    }
    const uint32_t hAxis = valid ? axisDistToInterval(myCoord, axisMin, axisMax) : 0u;
    const uint32_t laneBound = (effBound < INF32) ? ((effBound > hAxis) ? (effBound - hAxis) : 0u) : INF32;

    int32_t nextCoord = __shfl_down_sync(0xFFFFFFFFu, myCoord, 1);

    uint32_t w_in = INF32;
    if (valid && i < hiIdx) {
      if (lane == 31) {
        if (carryR < effBound) {
          uint32_t elen = static_cast<uint32_t>(carryCoord - myCoord);
          w_in = planarEdgeCostC(myNode, myNode, isEast, elen, blockPen, w);
        }
      } else {
        uint32_t elen = static_cast<uint32_t>(nextCoord - myCoord);
        w_in = planarEdgeCostC(myNode, myNode, isEast, elen, blockPen, w);
      }
    }

    uint32_t bendAdd = (myPrev == bwdDir || myPrev == DIR_SRC) ? 0u : 1u;
    uint32_t startCost = (myDist < laneBound) ? satAdd32(myDist, bendAdd) : INF32;

    uint32_t A = (lane == 31) ? INF32 : w_in;
    uint32_t B = startCost;
    if (lane == 31 && (baseOff + 32) < spanLen && carryR < effBound) {
      uint32_t fromCarry = satAdd32(carryR, w_in);
      if (fromCarry < B) B = fromCarry;
    }

    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      uint32_t nextA = __shfl_down_sync(0xFFFFFFFFu, A, offset);
      uint32_t nextB = __shfl_down_sync(0xFFFFFFFFu, B, offset);
      if (lane + offset < 32) {
        uint32_t candB = satAdd32(nextB, A);
        B = (candB < B) ? candB : B;
        A = satAdd32(nextA, A);
      }
    }

    uint32_t nextR = __shfl_down_sync(0xFFFFFFFFu, B, 1);
    uint32_t arrive = (lane == 31) ? satAdd32(carryR, w_in) : satAdd32(nextR, w_in);

    if (valid && i < hiIdx && arrive < myDist && arrive < laneBound) {
      lineDist[i] = arrive;
      linePrev[i] = bwdDir;
      if (hasNonPrefLayer) nonPrefActive[npBase + i] = 1;
      int pIdx = isH ? (lineIdx * w.xDim + i) : (i * w.xDim + lineIdx);
      pillarActive[pIdx] = 1;
      if (myNode & CN_BIT_DST) {
        unsigned long long pack = (static_cast<unsigned long long>(arrive) << 32) |
                                  static_cast<unsigned long long>(lineNodeOff + i);
        atomicMin(bestDstPack, pack);
      }
      changed = 1;
    }

    uint32_t endB = __shfl_sync(0xFFFFFFFFu, B, 0);
    uint32_t endLB = __shfl_sync(0xFFFFFFFFu, laneBound, 0);
    carryR = (endB < endLB) ? endB : INF32;
    carryCoord = __shfl_sync(0xFFFFFFFFu, myCoord, 0);
  }

  if (__any_sync(0xFFFFFFFFu, changed) && lane == 0) {
    *anyChanged = 1;
  }
}

__global__ __launch_bounds__(256, 6)
void viaSweepKernel(
    const GridCfg* __restrict__ cfgPtr,
    const uint32_t* __restrict__ cNodes,
    const int32_t* __restrict__ xCoords,
    const int32_t* __restrict__ yCoords,
    const int32_t* __restrict__ zHeights,
    const uint8_t* __restrict__ isHorz,
    const uint32_t* __restrict__ blkPen,
    const int32_t* __restrict__ layerPrefOffs,
    const int32_t* __restrict__ layerNonPrefOffs,
    uint32_t* __restrict__ dist,
    uint8_t* __restrict__ prevDir,
    uint8_t* __restrict__ prefActive,
    uint8_t* __restrict__ nonPrefActive,
    uint8_t* __restrict__ pillarActive,
    unsigned long long* __restrict__ bestDstPack,
    int32_t* __restrict__ anyChanged) {
  const GridCfg w = *cfgPtr;
  const int roiW = w.roiX2 - w.roiX1 + 1;
  const int roiH = w.roiY2 - w.roiY1 + 1;
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= roiW * roiH) return;

  const int ly = k / roiW;
  const int lx = k - ly * roiW;
  const int x = w.roiX1 + lx;
  const int y = w.roiY1 + ly;
  const int p = y * w.xDim + x;
  if (!pillarActive[p]) return;
  pillarActive[p] = 0;

  const uint32_t bound = static_cast<uint32_t>(*bestDstPack >> 32);
  if (bound == 0u) return;

  const uint32_t hPillar = axisDistToInterval(xCoords[x], w.dstMinX, w.dstMaxX)
                         + axisDistToInterval(yCoords[y], w.dstMinY, w.dstMaxY);
  if (bound < INF32 && hPillar >= bound) return;
  const uint32_t effBound = (bound < INF32) ? (bound - hPillar) : INF32;

  int changed = 0;
  const int zDim = w.zDim;
  if (zDim <= 1) return;

  // Upward pass across layers (carries lower-layer state in scalar registers).
  uint8_t lowH = isHorz[0];
  int idxLow = dGridIdx(x, y, 0, w.xDim, w.yDim, w.planeSize, lowH);
  uint32_t dLow = dist[idxLow];
  for (int z = 0; z + 1 < zDim; ++z) {
    const uint8_t hiH = isHorz[z + 1];
    const int idxHi = dGridIdx(x, y, z + 1, w.xDim, w.yDim, w.planeSize, hiH);
    uint32_t dHi = dist[idxHi];
    if (dLow < effBound) {
      const uint32_t cLow = cNodes[idxLow];
      if (cLow & (1u << 2u)) {
        const uint32_t cHi = cNodes[idxHi];
        const uint32_t elen = static_cast<uint32_t>(zHeights[z + 1] - zHeights[z]);
        const uint32_t vc = viaEdgeCostC(cLow, (cHi & CN_BIT_GUIDE), elen, blkPen[z], w);
        const uint8_t pLow = prevDir[idxLow];
        const uint32_t bend = (pLow == DIR_U || pLow == DIR_SRC) ? 0u : 1u;
        const uint32_t cand = satAdd32(satAdd32(dLow, bend), vc);
        if (cand < effBound && cand < dHi) {
          dHi = cand;
          dist[idxHi] = cand;
          prevDir[idxHi] = DIR_U;
          if (z + 1 >= 16 || ((w.layerPrefMask >> (z + 1)) & 1u)) {
            prefActive[layerPrefOffs[z + 1] + (hiH ? y : x)] = 1;
          }
          if (z + 1 >= 16 || ((w.layerNonPrefMask >> (z + 1)) & 1u)) {
            nonPrefActive[layerNonPrefOffs[z + 1] + (hiH ? x : y)] = 1;
          }
          if (cHi & CN_BIT_DST) {
            unsigned long long pack = (static_cast<unsigned long long>(cand) << 32) |
                                      static_cast<unsigned long long>(idxHi);
            atomicMin(bestDstPack, pack);
          }
          changed = 1;
        }
      }
    }
    lowH = hiH;
    idxLow = idxHi;
    dLow = dHi;
  }

  // Downward pass across layers (starts from top-layer state in registers).
  int idxHi = idxLow;
  uint32_t dHi = dLow;
  for (int z = zDim - 1; z >= 1; --z) {
    const uint8_t lH = isHorz[z - 1];
    const int iLow = dGridIdx(x, y, z - 1, w.xDim, w.yDim, w.planeSize, lH);
    uint32_t dL = dist[iLow];
    if (dHi < effBound) {
      const uint32_t cLow = cNodes[iLow];
      if (cLow & (1u << 2u)) {
        const uint32_t elen = static_cast<uint32_t>(zHeights[z] - zHeights[z - 1]);
        const uint32_t vc = viaEdgeCostC(cLow, (cLow & CN_BIT_GUIDE), elen, blkPen[z], w);
        const uint8_t pHi = prevDir[idxHi];
        const uint32_t bend = (pHi == DIR_D || pHi == DIR_SRC) ? 0u : 1u;
        const uint32_t cand = satAdd32(satAdd32(dHi, bend), vc);
        if (cand < effBound && cand < dL) {
          dL = cand;
          dist[iLow] = cand;
          prevDir[iLow] = DIR_D;
          if (z - 1 >= 16 || ((w.layerPrefMask >> (z - 1)) & 1u)) {
            prefActive[layerPrefOffs[z - 1] + (lH ? y : x)] = 1;
          }
          if (z - 1 >= 16 || ((w.layerNonPrefMask >> (z - 1)) & 1u)) {
            nonPrefActive[layerNonPrefOffs[z - 1] + (lH ? x : y)] = 1;
          }
          if (cLow & CN_BIT_DST) {
            unsigned long long pack = (static_cast<unsigned long long>(cand) << 32) |
                                      static_cast<unsigned long long>(iLow);
            atomicMin(bestDstPack, pack);
          }
          changed = 1;
        }
      }
    }
    idxHi = iLow;
    dHi = dL;
  }
  if (changed) *anyChanged = 1;
}

__global__ __launch_bounds__(256, 4)
void nonPrefSweepKernel(
    const GridCfg* __restrict__ cfgPtr,
    const uint32_t* __restrict__ cNodes,
    const int32_t* __restrict__ xCoords,
    const int32_t* __restrict__ yCoords,
    const uint8_t* __restrict__ isHorz,
    const uint32_t* __restrict__ blkPen,
    const int32_t* __restrict__ layerPrefOffs,
    const int32_t* __restrict__ layerNonPrefOffs,
    uint32_t* __restrict__ dist,
    uint8_t* __restrict__ prevDir,
    uint8_t* __restrict__ prefActive,
    uint8_t* __restrict__ nonPrefActive,
    uint8_t* __restrict__ pillarActive,
    unsigned long long* __restrict__ bestDstPack,
    int32_t* __restrict__ anyChanged) {
  const GridCfg w = *cfgPtr;
  const int roiTaskIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (roiTaskIdx >= w.roiNonPrefTotal) return;

  const int lane = threadIdx.x & 31;
  int z = 0, localLine = 0;
  if (lane == 0) {
    decodeRoiNonPrefTask(roiTaskIdx, w.zDim, w.roiX2 - w.roiX1 + 1, w.roiY2 - w.roiY1 + 1,
                         isHorz, z, localLine);
  }
  z = __shfl_sync(0xFFFFFFFFu, z, 0);
  localLine = __shfl_sync(0xFFFFFFFFu, localLine, 0);
  if (z < 16 && (((w.layerNonPrefMask >> z) & 1u) == 0u)) return;

  const uint8_t isH = isHorz[z];
  const int fixedIdx = (isH ? w.roiX1 : w.roiY1) + localLine;
  const int globalTaskIdx = layerNonPrefOffs[z] + fixedIdx;

  int isActive = (lane == 0) ? static_cast<int>(nonPrefActive[globalTaskIdx]) : 0;
  isActive = __shfl_sync(0xFFFFFFFFu, isActive, 0);
  if (!isActive) return;
  if (lane == 0) nonPrefActive[globalTaskIdx] = 0;

  uint32_t bound = (lane == 0) ? static_cast<uint32_t>(*bestDstPack >> 32) : 0u;
  bound = __shfl_sync(0xFFFFFFFFu, bound, 0);
  if (bound == 0u) return;

  const bool hasPrefLayer = (z >= 16) || (((w.layerPrefMask >> z) & 1u) != 0u);

  const uint32_t hFixed = axisDistToInterval(
      isH ? xCoords[fixedIdx] : yCoords[fixedIdx],
      isH ? w.dstMinX : w.dstMinY,
      isH ? w.dstMaxX : w.dstMaxY);
  if (bound < INF32 && hFixed >= bound) return;
  const uint32_t effBound = (bound < INF32) ? (bound - hFixed) : INF32;
  const int32_t axisMin = isH ? w.dstMinY : w.dstMinX;
  const int32_t axisMax = isH ? w.dstMaxY : w.dstMaxX;
  const int64_t minReach = static_cast<int64_t>(axisMin) - static_cast<int64_t>(effBound);
  const int64_t maxReach = static_cast<int64_t>(axisMax) + static_cast<int64_t>(effBound);

  const int kMin = isH ? w.roiY1 : w.roiX1;
  const int kMax = isH ? w.roiY2 : w.roiX2;
  const uint32_t blockPen = blkPen[z];
  const int stride = isH ? w.xDim : w.yDim;
  const uint32_t isEast = isH ? 0u : 1u;
  const uint8_t fwdDir = isH ? DIR_N : DIR_E;
  const uint8_t bwdDir = isH ? DIR_S : DIR_W;
  const int32_t* coords = isH ? yCoords : xCoords;

  const int planeOff = z * w.planeSize;
  const uint32_t* planeCNodes = cNodes + planeOff;
  uint32_t* planeDist = dist + planeOff;
  uint8_t* planePrev = prevDir + planeOff;
  const int prefBase = layerPrefOffs[z];

  int changed = 0;
  const int spanLen = kMax - kMin + 1;

  // Forward pass (+non-pref axis)
  uint32_t carryR = INF32;
  uint32_t carryNode = 0u;
  int32_t carryCoord = 0;

  for (int baseOff = 0; baseOff < spanLen; baseOff += 32) {
    if (effBound < INF32) {
      const int cLo = kMin + baseOff;
      const int cHi = (cLo + 31 <= kMax) ? (cLo + 31) : kMax;
      if (static_cast<int64_t>(coords[cLo]) >= maxReach) break;
      if (static_cast<int64_t>(coords[cHi]) <= minReach) {
        carryR = INF32;
        continue;
      }
    }
    const int k = kMin + baseOff + lane;
    const bool valid = (k <= kMax);
    const int idx = valid ? (fixedIdx + k * stride) : 0;
    uint32_t myDist = valid ? planeDist[idx] : INF32;

    if (carryR >= effBound && __all_sync(0xFFFFFFFFu, myDist >= effBound)) {
      carryR = INF32;
      continue;
    }

    uint32_t myNode = 0u;
    uint8_t myPrev = DIR_UNKNOWN;
    int32_t myCoord = 0;
    if (valid) {
      myNode = planeCNodes[idx];
      myPrev = planePrev[idx];
      myCoord = coords[k];
    }
    const uint32_t hAxis = valid ? axisDistToInterval(myCoord, axisMin, axisMax) : 0u;
    const uint32_t laneBound = (effBound < INF32) ? ((effBound > hAxis) ? (effBound - hAxis) : 0u) : INF32;

    uint32_t prevNode = __shfl_up_sync(0xFFFFFFFFu, myNode, 1);
    int32_t prevCoord = __shfl_up_sync(0xFFFFFFFFu, myCoord, 1);

    uint32_t w_in = INF32;
    if (valid && k > kMin) {
      if (lane == 0) {
        if (carryR < effBound) {
          uint32_t elen = static_cast<uint32_t>(myCoord - carryCoord);
          w_in = planarEdgeCostC(carryNode, myNode, isEast, elen, blockPen, w);
        }
      } else {
        uint32_t elen = static_cast<uint32_t>(myCoord - prevCoord);
        w_in = planarEdgeCostC(prevNode, myNode, isEast, elen, blockPen, w);
      }
    }

    uint32_t bendAdd = (myPrev == fwdDir || myPrev == DIR_SRC) ? 0u : 1u;
    uint32_t startCost = (myDist < laneBound) ? satAdd32(myDist, bendAdd) : INF32;

    uint32_t A = (lane == 0) ? INF32 : w_in;
    uint32_t B = startCost;
    if (lane == 0 && baseOff > 0 && carryR < effBound) {
      uint32_t fromCarry = satAdd32(carryR, w_in);
      if (fromCarry < B) B = fromCarry;
    }

    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      uint32_t prevA = __shfl_up_sync(0xFFFFFFFFu, A, offset);
      uint32_t prevB = __shfl_up_sync(0xFFFFFFFFu, B, offset);
      if (lane >= offset) {
        uint32_t candB = satAdd32(prevB, A);
        B = (candB < B) ? candB : B;
        A = satAdd32(prevA, A);
      }
    }

    uint32_t prevR = __shfl_up_sync(0xFFFFFFFFu, B, 1);
    uint32_t arrive = (lane == 0) ? satAdd32(carryR, w_in) : satAdd32(prevR, w_in);

    if (valid && k > kMin && arrive < myDist && arrive < laneBound) {
      planeDist[idx] = arrive;
      planePrev[idx] = fwdDir;
      if (hasPrefLayer) prefActive[prefBase + k] = 1;
      int pIdx = isH ? (k * w.xDim + fixedIdx) : (fixedIdx * w.xDim + k);
      pillarActive[pIdx] = 1;
      if (myNode & CN_BIT_DST) {
        unsigned long long pack = (static_cast<unsigned long long>(arrive) << 32) |
                                  static_cast<unsigned long long>(planeOff + idx);
        atomicMin(bestDstPack, pack);
      }
      changed = 1;
    }

    uint32_t endB = __shfl_sync(0xFFFFFFFFu, B, 31);
    uint32_t endLB = __shfl_sync(0xFFFFFFFFu, laneBound, 31);
    carryR = (endB < endLB) ? endB : INF32;
    carryNode = __shfl_sync(0xFFFFFFFFu, myNode, 31);
    carryCoord = __shfl_sync(0xFFFFFFFFu, myCoord, 31);
  }

  // Backward pass (-non-pref axis)
  carryR = INF32;
  carryCoord = 0;
  const int numChunks = (spanLen + 31) >> 5;
  for (int chunk = numChunks - 1; chunk >= 0; --chunk) {
    const int baseOff = chunk << 5;
    if (effBound < INF32) {
      const int cLo = kMin + baseOff;
      const int cHi = (cLo + 31 <= kMax) ? (cLo + 31) : kMax;
      if (static_cast<int64_t>(coords[cHi]) <= minReach) break;
      if (static_cast<int64_t>(coords[cLo]) >= maxReach) {
        carryR = INF32;
        continue;
      }
    }
    const int k = kMin + baseOff + lane;
    const bool valid = (k <= kMax);
    const int idx = valid ? (fixedIdx + k * stride) : 0;
    uint32_t myDist = valid ? planeDist[idx] : INF32;

    if (carryR >= effBound && __all_sync(0xFFFFFFFFu, myDist >= effBound)) {
      carryR = INF32;
      continue;
    }

    uint32_t myNode = 0u;
    uint8_t myPrev = DIR_UNKNOWN;
    int32_t myCoord = 0;
    if (valid) {
      myNode = planeCNodes[idx];
      myPrev = planePrev[idx];
      myCoord = coords[k];
    }
    const uint32_t hAxis = valid ? axisDistToInterval(myCoord, axisMin, axisMax) : 0u;
    const uint32_t laneBound = (effBound < INF32) ? ((effBound > hAxis) ? (effBound - hAxis) : 0u) : INF32;

    int32_t nextCoord = __shfl_down_sync(0xFFFFFFFFu, myCoord, 1);

    uint32_t w_in = INF32;
    if (valid && k < kMax) {
      if (lane == 31) {
        if (carryR < effBound) {
          uint32_t elen = static_cast<uint32_t>(carryCoord - myCoord);
          w_in = planarEdgeCostC(myNode, myNode, isEast, elen, blockPen, w);
        }
      } else {
        uint32_t elen = static_cast<uint32_t>(nextCoord - myCoord);
        w_in = planarEdgeCostC(myNode, myNode, isEast, elen, blockPen, w);
      }
    }

    uint32_t bendAdd = (myPrev == bwdDir || myPrev == DIR_SRC) ? 0u : 1u;
    uint32_t startCost = (myDist < laneBound) ? satAdd32(myDist, bendAdd) : INF32;

    uint32_t A = (lane == 31) ? INF32 : w_in;
    uint32_t B = startCost;
    if (lane == 31 && (baseOff + 32) < spanLen && carryR < effBound) {
      uint32_t fromCarry = satAdd32(carryR, w_in);
      if (fromCarry < B) B = fromCarry;
    }

    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      uint32_t nextA = __shfl_down_sync(0xFFFFFFFFu, A, offset);
      uint32_t nextB = __shfl_down_sync(0xFFFFFFFFu, B, offset);
      if (lane + offset < 32) {
        uint32_t candB = satAdd32(nextB, A);
        B = (candB < B) ? candB : B;
        A = satAdd32(nextA, A);
      }
    }

    uint32_t nextR = __shfl_down_sync(0xFFFFFFFFu, B, 1);
    uint32_t arrive = (lane == 31) ? satAdd32(carryR, w_in) : satAdd32(nextR, w_in);

    if (valid && k < kMax && arrive < myDist && arrive < laneBound) {
      planeDist[idx] = arrive;
      planePrev[idx] = bwdDir;
      if (hasPrefLayer) prefActive[prefBase + k] = 1;
      int pIdx = isH ? (k * w.xDim + fixedIdx) : (fixedIdx * w.xDim + k);
      pillarActive[pIdx] = 1;
      if (myNode & CN_BIT_DST) {
        unsigned long long pack = (static_cast<unsigned long long>(arrive) << 32) |
                                  static_cast<unsigned long long>(planeOff + idx);
        atomicMin(bestDstPack, pack);
      }
      changed = 1;
    }

    uint32_t endB = __shfl_sync(0xFFFFFFFFu, B, 0);
    uint32_t endLB = __shfl_sync(0xFFFFFFFFu, laneBound, 0);
    carryR = (endB < endLB) ? endB : INF32;
    carryCoord = __shfl_sync(0xFFFFFFFFu, myCoord, 0);
  }

  if (__any_sync(0xFFFFFFFFu, changed) && lane == 0) {
    *anyChanged = 1;
  }
}

// ============================================================================
// Speculative Conditional Warp-Accelerated Corner Traceback
// ============================================================================
__global__ void traceBackIfDoneKernel(
    const GridCfg* __restrict__ cfgPtr,
    const uint32_t* __restrict__ cNodes,
    const uint8_t* __restrict__ isHorz,
    const uint8_t* __restrict__ prevDir,
    const unsigned long long* __restrict__ bestDstPack,
    SearchResultPack* __restrict__ resPack,
    int32_t* __restrict__ fullOutXYZ,
    int32_t maxOutPts,
    int32_t forceRun) {
  if (!forceRun && resPack->anyChanged != 0) return;

  const int lane = threadIdx.x;
  const GridCfg w = *cfgPtr;
  const unsigned long long pack = *bestDstPack;
  if (lane == 0) {
    resPack->hdr.bestDstPack = pack;
    resPack->hdr.pathHasPenalty = 0;
  }
  const uint32_t bestDist = static_cast<uint32_t>(pack >> 32);
  if (bestDist >= INF32) {
    if (lane == 0) resPack->hdr.pathLen = -1;
    return;
  }
  const int dstIdx = static_cast<int>(pack & 0xFFFFFFFFULL);
  int z = dstIdx / w.planeSize;
  const int rem = dstIdx - z * w.planeSize;
  uint8_t curH = isHorz[z];
  int x = curH ? (rem % w.xDim) : (rem / w.yDim);
  int y = curH ? (rem / w.xDim) : (rem % w.yDim);

  int count = 0;
  uint8_t lastDir = DIR_UNKNOWN;
  int guard = 0;
  int hasPenalty = 0;
  const bool needPenCheck = (w.useRoi != 0 && w.allGuidesOne != 0 &&
                             !(w.roiMinExitCost > 0u && bestDist < w.roiMinExitCost));

  int idx = dstIdx;
  int stepX = curH ? 1 : w.yDim;
  int stepY = curH ? w.xDim : 1;

  auto emitPt = [&](int px, int py, int pz) -> bool {
    if (count >= maxOutPts) {
      if (lane == 0) resPack->hdr.pathLen = -3;
      return false;
    }
    if (lane == 0) {
      if (count < PREFETCH_PTS) {
        resPack->prefXYZ[count * 3 + 0] = px;
        resPack->prefXYZ[count * 3 + 1] = py;
        resPack->prefXYZ[count * 3 + 2] = pz;
      } else {
        if (count == PREFETCH_PTS) {
          for (int i = 0; i < PREFETCH_PTS * 3; ++i) {
            fullOutXYZ[i] = resPack->prefXYZ[i];
          }
        }
        fullOutXYZ[count * 3 + 0] = px;
        fullOutXYZ[count * 3 + 1] = py;
        fullOutXYZ[count * 3 + 2] = pz;
      }
    }
    count++;
    return true;
  };

  while (guard < w.numNodes) {
    const uint8_t d = prevDir[idx];
    if (d == DIR_SRC) {
      if (!emitPt(x, y, z)) return;
      break;
    }
    if (d < DIR_D || d > DIR_U) {
      if (lane == 0) resPack->hdr.pathLen = -2;
      return;
    }
    if (d != lastDir) {
      if (!emitPt(x, y, z)) return;
      lastDir = d;
    }

    if (d == DIR_U || d == DIR_D) {
      const int pz = (d == DIR_U) ? (z - 1) : (z + 1);
      curH = isHorz[pz];
      stepX = curH ? 1 : w.yDim;
      stepY = curH ? w.xDim : 1;
      const int nextIdx = dGridIdx(x, y, pz, w.xDim, w.yDim, w.planeSize, curH);
      if (needPenCheck && !hasPenalty) {
        const uint32_t viaNode = (d == DIR_U) ? cNodes[nextIdx] : cNodes[idx];
        if (viaNode & ((1u << 5u) | (1u << 13u) | (1u << 14u))) {
          hasPenalty = 1;
        }
      }
      z = pz;
      idx = nextIdx;
      guard++;
    } else {
      int dx = 0, dy = 0, stepIdx = 0, maxRun = 0;
      if (d == DIR_E)      { dx = -1; stepIdx = -stepX; maxRun = x; }
      else if (d == DIR_W) { dx = +1; stepIdx = +stepX; maxRun = (w.xDim - 1) - x; }
      else if (d == DIR_N) { dy = -1; stepIdx = -stepY; maxRun = y; }
      else                 { dy = +1; stepIdx = +stepY; maxRun = (w.yDim - 1) - y; }

      const bool sameDir = (lane < maxRun) && (prevDir[idx + lane * stepIdx] == d);
      const uint32_t stopMask = __ballot_sync(0xFFFFFFFFu, !sameDir);
      const int jump = (stopMask == 0u) ? 32 : (__ffs(stopMask) - 1);
      if (jump <= 0) {
        if (lane == 0) resPack->hdr.pathLen = -2;
        return;
      }
      if (needPenCheck && !hasPenalty) {
        bool lanePen = false;
        if (lane < jump) {
          const int curI = idx + lane * stepIdx;
          const uint32_t curNode = cNodes[curI];
          if (d == DIR_E || d == DIR_W) {
            const uint32_t edgeNode = (d == DIR_E) ? cNodes[curI + stepIdx] : curNode;
            if ((curNode & ((1u << 9u) | (1u << 10u))) || (edgeNode & (1u << 3u))) {
              lanePen = true;
            }
          } else {
            const uint32_t edgeNode = (d == DIR_N) ? cNodes[curI + stepIdx] : curNode;
            if ((curNode & ((1u << 9u) | (1u << 10u))) || (edgeNode & (1u << 4u))) {
              lanePen = true;
            }
          }
        }
        if (__any_sync(0xFFFFFFFFu, lanePen)) {
          hasPenalty = 1;
        }
      }
      x += jump * dx;
      y += jump * dy;
      idx += jump * stepIdx;
      guard += jump;
    }
  }
  if (lane == 0) {
    resPack->hdr.pathHasPenalty = hasPenalty;
    resPack->hdr.pathLen = count;
  }
}

// ============================================================================
// Runtime Configuration and Pre-Allocated VRAM / Pinned Slab Pools
// ============================================================================
struct GlobalConfig {
  bool useRoi = true;
  bool warmRoi = true;
  int burstInit = 4;
  int burstCont = 2;
  int warmBurstInit = 1;
  int maxConc = 0;        // 0 = unlimited; >0 caps concurrent large-grid searches for L2 residency
  int concMinNodes = 500000;
  bool kprof = false;
  GlobalConfig() {
    if (const char* s = std::getenv("DRT_GPU_ROI")) {
      useRoi = (std::atoi(s) != 0);
    }
    if (const char* s = std::getenv("DRT_GPU_WARM_ROI")) {
      warmRoi = (std::atoi(s) != 0);
    }
    if (const char* s = std::getenv("DRT_GPU_BURST_INIT")) {
      int v = std::atoi(s);
      if (v >= 1 && v <= 16) burstInit = v;
    }
    if (const char* s = std::getenv("DRT_GPU_BURST_CONT")) {
      int v = std::atoi(s);
      if (v >= 1 && v <= 16) burstCont = v;
    }
    if (const char* s = std::getenv("DRT_GPU_WARM_BURST")) {
      int v = std::atoi(s);
      if (v >= 1 && v <= 16) warmBurstInit = v;
    }
    if (const char* s = std::getenv("DRT_GPU_MAX_CONC")) {
      int v = std::atoi(s);
      if (v >= 0 && v <= 64) maxConc = v;
    }
    if (const char* s = std::getenv("DRT_GPU_CONC_MIN_NODES")) {
      int v = std::atoi(s);
      if (v >= 0) concMinNodes = v;
    }
    if (const char* s = std::getenv("DRT_GPU_KPROF")) {
      kprof = (std::atoi(s) != 0);
    }
    if (const char* s = std::getenv("DRT_GPU_SCHED_YIELD")) {
      if (std::atoi(s) != 0) cudaSetDeviceFlags(cudaDeviceScheduleYield);
    } else {
      cudaSetDeviceFlags(cudaDeviceScheduleYield);
    }
  }
};

struct GpuConcGate {
  std::mutex mtx;
  std::condition_variable cv;
  int active = 0;

  void acquire(int limit) {
    if (limit <= 0) return;
    std::unique_lock<std::mutex> lk(mtx);
    cv.wait(lk, [&]() { return active < limit; });
    ++active;
  }
  void release(int limit) {
    if (limit <= 0) return;
    {
      std::lock_guard<std::mutex> lk(mtx);
      --active;
    }
    cv.notify_one();
  }
};

GpuConcGate& getConcGate() {
  static GpuConcGate* g = new GpuConcGate();
  return *g;
}

GlobalConfig& getGlobalConfig() {
  static GlobalConfig cfg;
  return cfg;
}

static inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }
static inline size_t align16(size_t v) { return (v + 15u) & ~size_t(15u); }

struct GpuSlot {
  cudaStream_t stream = nullptr;
  cudaEvent_t cloneReadyEvent = nullptr;
  uint64_t currentWorkerTag = 0;
  uint64_t lastMetaTag = 0;
  int32_t lastXDim = 0, lastYDim = 0, lastZDim = 0;
  GridCfg cfg{};
  bool needFullFlagClear = true;
  int32_t prevNumSrc = 0;
  int32_t prevNumDst = 0;
  int32_t prevDirtyX1 = 0, prevDirtyY1 = 0, prevDirtyX2 = -1, prevDirtyY2 = -1;

  bool ownsNodes = false, ownsPlanes = false, ownsCoords = false, ownsZ = false;
  bool ownsPref = false, ownsNonPref = false, ownsPrevSD = false, ownsPack = false;
  bool ownsHostPack = false, ownsHostCNodes = false;
  bool uploadPending = false;

  size_t capNodes = 0, capPlanes = 0, capCoords = 0, capZ = 0;
  size_t capPref = 0, capNonPref = 0, capPrevSD = 0, capPackBytes = 0;
  size_t capHostPackBytes = 0, capHostCNodes = 0;
  size_t slabMetaBytes = 0;
  size_t offMetaY = 0, offMetaZ = 0, offMetaIsH = 0, offMetaBlk = 0, offMetaPrefO = 0, offMetaNpO = 0;

  uint32_t* dCNodes = nullptr;
  uint32_t* dDist = nullptr;
  uint8_t* dPrevDir = nullptr;
  uint8_t *dPrefActive = nullptr, *dNonPrefActive = nullptr, *dPillarActive = nullptr;
  int32_t *dXCoords = nullptr, *dYCoords = nullptr, *dZHeights = nullptr;
  uint8_t* dIsHorz = nullptr;
  uint32_t* dBlkPen = nullptr;
  int32_t *dLayerPrefOffs = nullptr, *dLayerNonPrefOffs = nullptr;

  int32_t *dPrevSrcIdx = nullptr, *dPrevDstIdx = nullptr;
  uint8_t* dSearchPack = nullptr;
  unsigned long long* dBestDstPack = nullptr;
  SearchResultPack* dResPack = nullptr;
  int32_t* dOutXYZ = nullptr;

  SearchResultPack* hResPack = nullptr;
  uint8_t* hSearchPack = nullptr;
  uint8_t* hMetaBuf = nullptr;
  uint32_t* hCNodes = nullptr;

  std::vector<int32_t> hXCoords;
  std::vector<int32_t> hYCoords;
  std::vector<int32_t> hPrefOffs;
  std::vector<int32_t> hNonPrefOffs;
  uint8_t hIsHorz[MAX_LAYERS]{};

  static constexpr size_t HOST_META_BYTES = 32 * 1024;

  void initFromSlab(uint8_t* devBase, SearchResultPack* hostRes,
                    uint8_t* hostPackBase, uint8_t* hostMetaBase,
                    uint32_t* hostCNodesBase) {
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&cloneReadyEvent, cudaEventDisableTiming);
    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
      off = align256(off);
      uint8_t* ptr = devBase + off;
      off += bytes;
      return ptr;
    };
    dCNodes = reinterpret_cast<uint32_t*>(take(POOL_NODES * sizeof(uint32_t)));
    dDist = reinterpret_cast<uint32_t*>(take(POOL_NODES * sizeof(uint32_t)));
    dPrevDir = take(POOL_NODES);
    dPillarActive = take(POOL_PLANES);
    uint8_t* metaBase = take(POOL_COORDS * sizeof(int32_t));
    dXCoords = reinterpret_cast<int32_t*>(metaBase);
    uint8_t* pY = take(POOL_COORDS * sizeof(int32_t));
    dYCoords = reinterpret_cast<int32_t*>(pY);
    uint8_t* pZ = take(POOL_Z * sizeof(int32_t));
    dZHeights = reinterpret_cast<int32_t*>(pZ);
    uint8_t* pIsH = take(POOL_Z);
    dIsHorz = pIsH;
    uint8_t* pBlk = take(POOL_Z * sizeof(uint32_t));
    dBlkPen = reinterpret_cast<uint32_t*>(pBlk);
    uint8_t* pPrefO = take(POOL_Z * sizeof(int32_t));
    dLayerPrefOffs = reinterpret_cast<int32_t*>(pPrefO);
    uint8_t* pNpO = take(POOL_Z * sizeof(int32_t));
    dLayerNonPrefOffs = reinterpret_cast<int32_t*>(pNpO);

    offMetaY = static_cast<size_t>(pY - metaBase);
    offMetaZ = static_cast<size_t>(pZ - metaBase);
    offMetaIsH = static_cast<size_t>(pIsH - metaBase);
    offMetaBlk = static_cast<size_t>(pBlk - metaBase);
    offMetaPrefO = static_cast<size_t>(pPrefO - metaBase);
    offMetaNpO = static_cast<size_t>(pNpO - metaBase);
    slabMetaBytes = offMetaNpO + POOL_Z * sizeof(int32_t);

    dPrefActive = take(POOL_LINES);
    dNonPrefActive = take(POOL_LINES);
    dPrevSrcIdx = reinterpret_cast<int32_t*>(take(POOL_PREV_SD * sizeof(int32_t)));
    dPrevDstIdx = reinterpret_cast<int32_t*>(take(POOL_PREV_SD * sizeof(int32_t)));
    dSearchPack = take(POOL_PACK_BYTES);
    dBestDstPack = reinterpret_cast<unsigned long long*>(take(sizeof(unsigned long long)));
    dResPack = reinterpret_cast<SearchResultPack*>(take(sizeof(SearchResultPack)));
    dOutXYZ = reinterpret_cast<int32_t*>(take(MAX_OUT_PTS * 3 * sizeof(int32_t)));

    capNodes = POOL_NODES;
    capPlanes = POOL_PLANES;
    capCoords = POOL_COORDS;
    capZ = POOL_Z;
    capPref = POOL_LINES;
    capNonPref = POOL_LINES;
    capPrevSD = POOL_PREV_SD;
    capPackBytes = POOL_PACK_BYTES;

    hResPack = hostRes;
    hSearchPack = hostPackBase;
    capHostPackBytes = HOST_PINNED_PACK_BYTES;
    hMetaBuf = hostMetaBase;
    hCNodes = hostCNodesBase;
    capHostCNodes = HOST_PINNED_CNODES;
  }

  static size_t slabBytesPerSlot() {
    size_t off = 0;
    auto add = [&](size_t bytes) { off = align256(off) + bytes; };
    add(POOL_NODES * sizeof(uint32_t));
    add(POOL_NODES * sizeof(uint32_t));
    add(POOL_NODES);
    add(POOL_PLANES);
    add(POOL_COORDS * sizeof(int32_t));
    add(POOL_COORDS * sizeof(int32_t));
    add(POOL_Z * sizeof(int32_t));
    add(POOL_Z);
    add(POOL_Z * sizeof(uint32_t));
    add(POOL_Z * sizeof(int32_t));
    add(POOL_Z * sizeof(int32_t));
    add(POOL_LINES);
    add(POOL_LINES);
    add(POOL_PREV_SD * sizeof(int32_t));
    add(POOL_PREV_SD * sizeof(int32_t));
    add(POOL_PACK_BYTES);
    add(sizeof(unsigned long long));
    add(sizeof(SearchResultPack));
    add(MAX_OUT_PTS * 3 * sizeof(int32_t));
    return align256(off);
  }

  void ensureGridCap(size_t nNodes, size_t planeSz, size_t maxXY, size_t zDim,
                     size_t nPref, size_t nNonPref) {
    if (nNodes > capNodes) {
      size_t nc = std::max(nNodes, capNodes ? capNodes * 3 / 2 + 65536 : POOL_NODES);
      if (ownsNodes) { cudaFree(dCNodes); cudaFree(dDist); cudaFree(dPrevDir); }
      cudaMalloc(&dCNodes, nc * sizeof(uint32_t));
      cudaMalloc(&dDist, nc * sizeof(uint32_t));
      cudaMalloc(&dPrevDir, nc);
      ownsNodes = true;
      capNodes = nc;
      needFullFlagClear = true;
    }
    if (planeSz > capPlanes) {
      size_t nc = std::max(planeSz, capPlanes ? capPlanes * 3 / 2 + 16384 : POOL_PLANES);
      if (ownsPlanes) cudaFree(dPillarActive);
      cudaMalloc(&dPillarActive, nc);
      ownsPlanes = true;
      capPlanes = nc;
    }
    if (maxXY > capCoords) {
      size_t nc = std::max(maxXY, capCoords ? capCoords * 3 / 2 + 256 : POOL_COORDS);
      if (ownsCoords) { cudaFree(dXCoords); cudaFree(dYCoords); }
      cudaMalloc(&dXCoords, nc * sizeof(int32_t));
      cudaMalloc(&dYCoords, nc * sizeof(int32_t));
      ownsCoords = true;
      capCoords = nc;
    }
    if (zDim > capZ) {
      size_t nc = std::max(zDim, POOL_Z);
      if (ownsZ) {
        cudaFree(dZHeights); cudaFree(dIsHorz); cudaFree(dBlkPen);
        cudaFree(dLayerPrefOffs); cudaFree(dLayerNonPrefOffs);
      }
      cudaMalloc(&dZHeights, nc * sizeof(int32_t));
      cudaMalloc(&dIsHorz, nc);
      cudaMalloc(&dBlkPen, nc * sizeof(uint32_t));
      cudaMalloc(&dLayerPrefOffs, nc * sizeof(int32_t));
      cudaMalloc(&dLayerNonPrefOffs, nc * sizeof(int32_t));
      ownsZ = true;
      capZ = nc;
    }
    if (nPref > capPref) {
      size_t nc = std::max(nPref, capPref ? capPref * 3 / 2 + 1024 : POOL_LINES);
      if (ownsPref) cudaFree(dPrefActive);
      cudaMalloc(&dPrefActive, nc);
      ownsPref = true;
      capPref = nc;
    }
    if (nNonPref > capNonPref) {
      size_t nc = std::max(nNonPref, capNonPref ? capNonPref * 3 / 2 + 1024 : POOL_LINES);
      if (ownsNonPref) cudaFree(dNonPrefActive);
      cudaMalloc(&dNonPrefActive, nc);
      ownsNonPref = true;
      capNonPref = nc;
    }
  }

  void ensurePrevCap(size_t nSrcDst) {
    if (nSrcDst > capPrevSD) {
      size_t nc = std::max(nSrcDst, capPrevSD ? capPrevSD * 2 + 1024 : POOL_PREV_SD);
      if (ownsPrevSD) { cudaFree(dPrevSrcIdx); cudaFree(dPrevDstIdx); }
      cudaMalloc(&dPrevSrcIdx, nc * sizeof(int32_t));
      cudaMalloc(&dPrevDstIdx, nc * sizeof(int32_t));
      ownsPrevSD = true;
      capPrevSD = nc;
      needFullFlagClear = true;
      prevNumSrc = 0;
      prevNumDst = 0;
    }
  }

  void ensureHostCNodesCap(size_t nNodes) {
    if (nNodes > capHostCNodes) {
      size_t nc = std::max(nNodes, capHostCNodes ? capHostCNodes * 3 / 2 + 65536 : size_t(524288));
      if (ownsHostCNodes) cudaFreeHost(hCNodes);
      cudaHostAlloc(&hCNodes, nc * sizeof(uint32_t), cudaHostAllocDefault);
      ownsHostCNodes = true;
      capHostCNodes = nc;
    }
  }

  void ensurePackCap(size_t bytes) {
    if (bytes > capPackBytes) {
      size_t nc = std::max(bytes, capPackBytes * 2 + 262144);
      if (ownsPack) cudaFree(dSearchPack);
      cudaMalloc(&dSearchPack, nc);
      ownsPack = true;
      capPackBytes = nc;
    }
    if (bytes > capHostPackBytes) {
      size_t nc = std::max(bytes, capHostPackBytes ? capHostPackBytes * 2 + 262144 : HOST_PINNED_PACK_BYTES);
      if (ownsHostPack) cudaFreeHost(hSearchPack);
      cudaHostAlloc(&hSearchPack, nc, cudaHostAllocDefault);
      ownsHostPack = true;
      capHostPackBytes = nc;
    }
  }
};

struct SlotPool {
  std::mutex initMtx;
  std::atomic<bool> initialized{false};
  int numSlots = 0;
  uint8_t* devSlab = nullptr;
  SearchResultPack* hostResSlab = nullptr;
  uint8_t* hostPackSlab = nullptr;
  uint8_t* hostMetaSlab = nullptr;
  uint32_t* hostCNodesSlab = nullptr;
  GpuSlot* slots = nullptr;
  std::atomic<int> nextSlot{0};

  void ensureInit(int requested) {
    if (initialized.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(initMtx);
    if (initialized.load(std::memory_order_relaxed)) return;
    getGlobalConfig();
    numSlots = std::max(POOL_SLOTS, std::min(64, requested));
    const size_t perSlot = GpuSlot::slabBytesPerSlot();
    cudaMalloc(&devSlab, perSlot * numSlots);
    cudaHostAlloc(&hostResSlab, sizeof(SearchResultPack) * numSlots, cudaHostAllocDefault);
    cudaHostAlloc(&hostPackSlab, HOST_PINNED_PACK_BYTES * numSlots, cudaHostAllocDefault);
    cudaHostAlloc(&hostMetaSlab, GpuSlot::HOST_META_BYTES * numSlots, cudaHostAllocDefault);
    cudaHostAlloc(&hostCNodesSlab, HOST_PINNED_CNODES * sizeof(uint32_t) * numSlots, cudaHostAllocDefault);
    slots = new GpuSlot[numSlots];
    for (int i = 0; i < numSlots; ++i) {
      slots[i].initFromSlab(devSlab + i * perSlot, hostResSlab + i,
                            hostPackSlab + i * HOST_PINNED_PACK_BYTES,
                            hostMetaSlab + i * GpuSlot::HOST_META_BYTES,
                            hostCNodesSlab + i * HOST_PINNED_CNODES);
    }
    initialized.store(true, std::memory_order_release);
  }

  GpuSlot* acquire() {
    ensureInit(POOL_SLOTS);
    int idx = nextSlot.fetch_add(1, std::memory_order_relaxed);
    if (idx < numSlots) {
      return &slots[idx];
    }
    GpuSlot* s = new GpuSlot();
    cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&s->cloneReadyEvent, cudaEventDisableTiming);
    cudaMalloc(&s->dBestDstPack, sizeof(unsigned long long));
    cudaMalloc(&s->dResPack, sizeof(SearchResultPack));
    cudaMalloc(&s->dOutXYZ, MAX_OUT_PTS * 3 * sizeof(int32_t));
    cudaHostAlloc(&s->hResPack, sizeof(SearchResultPack), cudaHostAllocDefault);
    s->ensurePackCap(POOL_PACK_BYTES);
    return s;
  }
};

SlotPool& getSlotPool() {
  static SlotPool* pool = new SlotPool();
  return *pool;
}

// Dedicated pre-allocated VRAM pool for intra-tile speculative parallel net routing
// (lazily initialized on first clone call; never collides with OpenMP thread_local slots).
struct SpecSlotPool {
  static constexpr int NUM_SPEC_SLOTS = 16;
  std::mutex mtx;
  bool initialized = false;
  uint8_t* devSlab = nullptr;
  SearchResultPack* hostResSlab = nullptr;
  uint8_t* hostPackSlab = nullptr;
  GpuSlot* slots = nullptr;
  std::vector<GpuSlot*> freeList;

  void ensureInitLocked() {
    if (initialized) return;
    getGlobalConfig();
    const size_t perSlot = GpuSlot::slabBytesPerSlot();
    cudaMalloc(&devSlab, perSlot * NUM_SPEC_SLOTS);
    cudaHostAlloc(&hostResSlab, sizeof(SearchResultPack) * NUM_SPEC_SLOTS, cudaHostAllocDefault);
    cudaHostAlloc(&hostPackSlab, HOST_PINNED_PACK_BYTES * NUM_SPEC_SLOTS, cudaHostAllocDefault);
    slots = new GpuSlot[NUM_SPEC_SLOTS];
    freeList.reserve(NUM_SPEC_SLOTS);
    for (int i = 0; i < NUM_SPEC_SLOTS; ++i) {
      slots[i].initFromSlab(devSlab + i * perSlot, hostResSlab + i,
                            hostPackSlab + i * HOST_PINNED_PACK_BYTES,
                            nullptr, nullptr);
      freeList.push_back(&slots[i]);
    }
    initialized = true;
  }

  GpuSlot* acquire() {
    std::lock_guard<std::mutex> lk(mtx);
    ensureInitLocked();
    if (freeList.empty()) return nullptr;
    GpuSlot* s = freeList.back();
    freeList.pop_back();
    return s;
  }

  void release(GpuSlot* s) {
    if (!s) return;
    std::lock_guard<std::mutex> lk(mtx);
    freeList.push_back(s);
  }
};

SpecSlotPool& getSpecSlotPool() {
  static SpecSlotPool* pool = new SpecSlotPool();
  return *pool;
}

GpuSlot* getThreadSlot() {
  thread_local GpuSlot* slot = getSlotPool().acquire();
  return slot;
}

std::atomic<uint64_t> g_uploads{0};
std::atomic<uint64_t> g_searches{0};
std::atomic<uint64_t> g_roiSearches{0};
std::atomic<uint64_t> g_roiFallbacks{0};
std::atomic<uint64_t> g_roiPenRetries{0};
std::atomic<uint64_t> g_dirtyNodes{0};
std::atomic<uint64_t> g_totalRounds{0};
std::atomic<uint64_t> g_uploadUs{0};
std::atomic<uint64_t> g_searchUs{0};
std::atomic<uint64_t> g_kpSamples{0};
std::atomic<uint64_t> g_kpPrepUs{0}, g_kpDirtyUs{0}, g_kpGuideUs{0}, g_kpSeedUs{0};
std::atomic<uint64_t> g_kpPrefUs{0}, g_kpZUs{0}, g_kpNpUs{0}, g_kpTraceUs{0}, g_kpGateUs{0};

static void fillRoiTotals(GridCfg& c, const uint8_t* isHorz) {
  const int roiW = c.roiX2 - c.roiX1 + 1;
  const int roiH = c.roiY2 - c.roiY1 + 1;
  int pAcc = 0, npAcc = 0;
  for (int z = 0; z < c.zDim; ++z) {
    pAcc += isHorz[z] ? roiH : roiW;
    npAcc += isHorz[z] ? roiW : roiH;
  }
  c.roiPrefTotal = pAcc;
  c.roiNonPrefTotal = npAcc;
}

int32_t runSweepPass(GpuSlot* s,
                     const GridCfg* dCfgPtr,
                     const int32_t* dDirtyIdx,
                     const uint32_t* dDirtyBits,
                     int32_t numDirty,
                     const DrtGpuGuideRect* hGuideOps,
                     const DrtGpuGuideRect* dGuideOps,
                     int32_t numGuideOps,
                     const int32_t* dSrcIdx,
                     int32_t numSrc,
                     const int32_t* dDstIdx,
                     int32_t numDst,
                     int32_t maxRounds,
                     bool isRoiFallback,
                     int32_t& outRounds) {
  const auto& gc = getGlobalConfig();
  const GridCfg& c = s->cfg;
  const int roiW = c.roiX2 - c.roiX1 + 1;
  const int roiH = c.roiY2 - c.roiY1 + 1;
  const int roiPlane = roiW * roiH;

  thread_local uint32_t tlSample = 0;
  const bool doKP = gc.kprof && ((++tlSample & 63u) == 0u);
  auto kpNow = []() { return std::chrono::steady_clock::now(); };
  auto kpDiff = [](std::chrono::steady_clock::time_point a,
                   std::chrono::steady_clock::time_point b) -> uint64_t {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
  };
  if (doKP) {
    cudaStreamSynchronize(s->stream);
    g_kpSamples.fetch_add(1, std::memory_order_relaxed);
  }

  const bool isWarmContinue = (isRoiFallback && gc.warmRoi);

  auto tKP = doKP ? kpNow() : std::chrono::steady_clock::time_point{};
  if (!isWarmContinue) {
    const int clrW = s->prevDirtyX2 - s->prevDirtyX1 + 1;
    const int clrH = s->prevDirtyY2 - s->prevDirtyY1 + 1;
    const int prepWork = s->needFullFlagClear ? c.numNodes : (clrW * clrH * c.zDim);
    const int prepBlocks = std::min(2048, std::max(1, (prepWork + 255) / 256));
    prepSearchKernel<<<prepBlocks, 256, 0, s->stream>>>(
        dCfgPtr, s->dCNodes, s->dIsHorz,
        s->dLayerPrefOffs, s->dLayerNonPrefOffs,
        s->dDist, s->dPrefActive, s->dNonPrefActive, s->dPillarActive,
        s->dBestDstPack, s->needFullFlagClear ? 1 : 0,
        s->prevDirtyX1, s->prevDirtyY1, s->prevDirtyX2, s->prevDirtyY2);
  }
  s->prevDirtyX1 = c.roiX1;
  s->prevDirtyY1 = c.roiY1;
  s->prevDirtyX2 = c.roiX2;
  s->prevDirtyY2 = c.roiY2;
  if (doKP) {
    cudaStreamSynchronize(s->stream);
    auto t1 = kpNow();
    g_kpPrepUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
    tKP = t1;
  }

  if (!isRoiFallback && numDirty > 0) {
    const int dirtyBlocks = std::min(512, std::max(1, (numDirty + 255) / 256));
    applyDirtyKernel<<<dirtyBlocks, 256, 0, s->stream>>>(
        s->dCNodes, dDirtyIdx, dDirtyBits, numDirty);
  }
  if (doKP) {
    cudaStreamSynchronize(s->stream);
    auto t1 = kpNow();
    g_kpDirtyUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
    tKP = t1;
  }

  if (!isRoiFallback && !c.allGuidesOne && numGuideOps > 0 && hGuideOps) {
    int op = 0;
    while (op < numGuideOps) {
      uint8_t val = hGuideOps[op].val;
      int end = op + 1;
      while (end < numGuideOps && hGuideOps[end].val == val) ++end;
      int runLen = end - op;
      int gBlocks = 1;
      if (runLen == 1) {
        int dx = hGuideOps[op].x2 - hGuideOps[op].x1 + 1;
        int dy = hGuideOps[op].y2 - hGuideOps[op].y1 + 1;
        int area = (dx > 0 && dy > 0) ? dx * dy : 1;
        gBlocks = std::min(64, std::max(1, (area + 255) / 256));
      } else {
        gBlocks = std::min(64, runLen);
      }
      applyGuideOpsKernel<<<gBlocks, 256, 0, s->stream>>>(
          dCfgPtr, s->dCNodes, s->dIsHorz, dGuideOps, op, runLen);
      op = end;
    }
  }
  if (doKP) {
    cudaStreamSynchronize(s->stream);
    auto t1 = kpNow();
    g_kpGuideUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
    tKP = t1;
  }

  if (!isWarmContinue) {
    const int maxSD = std::max(std::max(s->prevNumSrc, s->prevNumDst), std::max(numSrc, numDst));
    if (maxSD <= 1024) {
      seedSrcDstKernel<<<1, 256, 0, s->stream>>>(
          dCfgPtr, s->dCNodes,
          s->dPrevSrcIdx, s->prevNumSrc, s->dPrevDstIdx, s->prevNumDst,
          dDstIdx, s->dPrevDstIdx, numDst,
          dSrcIdx, s->dPrevSrcIdx, numSrc,
          s->dIsHorz, s->dLayerPrefOffs, s->dLayerNonPrefOffs,
          s->dDist, s->dPrevDir, s->dPrefActive, s->dNonPrefActive, s->dPillarActive,
          s->dBestDstPack, s->needFullFlagClear ? 1 : 0);
    } else {
      if (!s->needFullFlagClear && (s->prevNumSrc > 0 || s->prevNumDst > 0)) {
        const int clrBlocks = std::min(64, std::max(1, (std::max(s->prevNumSrc, s->prevNumDst) + 255) / 256));
        clearPrevSrcDstKernel<<<clrBlocks, 256, 0, s->stream>>>(
            s->dCNodes, s->dPrevSrcIdx, s->prevNumSrc, s->dPrevDstIdx, s->prevNumDst);
      }
      const int dstBlocks = std::min(64, std::max(1, (numDst + 255) / 256));
      seedDstMultiKernel<<<dstBlocks, 256, 0, s->stream>>>(
          s->dCNodes, dDstIdx, s->dPrevDstIdx, numDst);
      const int srcBlocks = std::min(64, std::max(1, (numSrc + 255) / 256));
      seedSrcMultiKernel<<<srcBlocks, 256, 0, s->stream>>>(
          dCfgPtr, s->dCNodes, dSrcIdx, s->dPrevSrcIdx, numSrc,
          s->dIsHorz, s->dLayerPrefOffs, s->dLayerNonPrefOffs,
          s->dDist, s->dPrevDir, s->dPrefActive, s->dNonPrefActive, s->dPillarActive,
          s->dBestDstPack);
    }
    s->needFullFlagClear = false;
    s->prevNumSrc = numSrc;
    s->prevNumDst = numDst;
  }
  if (doKP) {
    cudaStreamSynchronize(s->stream);
    auto t1 = kpNow();
    g_kpSeedUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
    tKP = t1;
  }

  const int prefBlocks = std::max(1, (c.roiPrefTotal * 32 + 255) / 256);
  const int zBlocks = std::max(1, (roiPlane + 255) / 256);
  const int npBlocks = std::max(1, (c.roiNonPrefTotal * 32 + 255) / 256);

  int rounds = 0;
  while (rounds < maxRounds) {
    int step = (rounds == 0) ? (isWarmContinue ? gc.warmBurstInit : gc.burstInit) : gc.burstCont;
    if (rounds + step > maxRounds) step = maxRounds - rounds;

    for (int k = 0; k < step; ++k) {
      if (k == step - 1) {
        cudaMemsetAsync(&s->dResPack->anyChanged, 0, sizeof(int32_t), s->stream);
      }
      if (doKP) tKP = kpNow();
      prefSweepKernel<<<prefBlocks, 256, 0, s->stream>>>(
          dCfgPtr, s->dCNodes,
          s->dXCoords, s->dYCoords, s->dIsHorz, s->dBlkPen,
          s->dLayerPrefOffs, s->dLayerNonPrefOffs,
          s->dDist, s->dPrevDir, s->dPrefActive, s->dNonPrefActive, s->dPillarActive,
          s->dBestDstPack, &s->dResPack->anyChanged);
      if (doKP) {
        cudaStreamSynchronize(s->stream);
        auto t1 = kpNow();
        g_kpPrefUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
        tKP = t1;
      }
      viaSweepKernel<<<zBlocks, 256, 0, s->stream>>>(
          dCfgPtr, s->dCNodes, s->dXCoords, s->dYCoords, s->dZHeights, s->dIsHorz, s->dBlkPen,
          s->dLayerPrefOffs, s->dLayerNonPrefOffs,
          s->dDist, s->dPrevDir, s->dPrefActive, s->dNonPrefActive, s->dPillarActive,
          s->dBestDstPack, &s->dResPack->anyChanged);
      if (doKP) {
        cudaStreamSynchronize(s->stream);
        auto t1 = kpNow();
        g_kpZUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
        tKP = t1;
      }
      if (c.layerNonPrefMask != 0) {
        nonPrefSweepKernel<<<npBlocks, 256, 0, s->stream>>>(
            dCfgPtr, s->dCNodes,
            s->dXCoords, s->dYCoords, s->dIsHorz, s->dBlkPen,
            s->dLayerPrefOffs, s->dLayerNonPrefOffs,
            s->dDist, s->dPrevDir, s->dPrefActive, s->dNonPrefActive, s->dPillarActive,
            s->dBestDstPack, &s->dResPack->anyChanged);
      }
      if (doKP) {
        cudaStreamSynchronize(s->stream);
        auto t1 = kpNow();
        g_kpNpUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
        tKP = t1;
      }
    }
    rounds += step;
    int forceTrace = (rounds >= maxRounds) ? 1 : 0;
    if (doKP) tKP = kpNow();
    traceBackIfDoneKernel<<<1, 32, 0, s->stream>>>(
        dCfgPtr, s->dCNodes, s->dIsHorz, s->dPrevDir, s->dBestDstPack,
        s->dResPack, s->dOutXYZ, MAX_OUT_PTS, forceTrace);
    cudaMemcpyAsync(s->hResPack, s->dResPack, sizeof(SearchResultPack), cudaMemcpyDeviceToHost, s->stream);
    cudaError_t syncErr = cudaStreamSynchronize(s->stream);
    s->uploadPending = false;
    if (doKP) {
      auto t1 = kpNow();
      g_kpTraceUs.fetch_add(kpDiff(tKP, t1), std::memory_order_relaxed);
    }
    if (syncErr != cudaSuccess) {
      std::fprintf(stderr, "[DRT-GPU ERR] sync failed: %s\n", cudaGetErrorString(syncErr));
      return -12;
    }
    if (s->hResPack->anyChanged == 0) break;
  }

  outRounds = rounds;
  return s->hResPack->hdr.pathLen;
}

}  // namespace

extern "C" {

void drt_gpu_warmup(int maxThreads) {
  getSlotPool().ensureInit(maxThreads > 0 ? maxThreads : POOL_SLOTS);
}

void* drt_gpu_upload_grid(const DrtGpuGridParams* p, uint64_t workerTag) {
  auto t0 = std::chrono::steady_clock::now();
  GpuSlot* s = getThreadSlot();

  const int xDim = p->xDim;
  const int yDim = p->yDim;
  const int zDim = p->zDim;
  const int planeSize = xDim * yDim;
  const int numNodes = planeSize * zDim;

  int totPref = 0, totNonPref = 0;
  for (int z = 0; z < zDim; ++z) {
    s->hIsHorz[z] = p->layerIsHorz[z];
    totPref += p->layerIsHorz[z] ? yDim : xDim;
    totNonPref += p->layerIsHorz[z] ? xDim : yDim;
  }

  if (s->uploadPending) {
    cudaStreamSynchronize(s->stream);
    s->uploadPending = false;
  }

  s->ensureGridCap(numNodes, planeSize, std::max(xDim, yDim), zDim, totPref, totNonPref);
  s->ensureHostCNodesCap(numNodes);

  const GridNode* rawNodes = static_cast<const GridNode*>(p->nodes);
  uint32_t* dstCNodes = s->hCNodes;
  uint16_t prefMask = 0u;
  uint16_t nonPrefMask = 0u;
  for (int z = 0; z < zDim; ++z) {
    const int base = z * planeSize;
    uint32_t anyBits = 0u;
    if (p->allGuidesOne || !p->guides) {
      for (int k = 0; k < planeSize; ++k) {
        uint32_t bits = packNodeBits16(rawNodes[base + k]);
        anyBits |= (bits & 0x3u);
        dstCNodes[base + k] = bits | CN_BIT_GUIDE;
      }
    } else {
      const uint8_t* rawGuides = p->guides;
      for (int k = 0; k < planeSize; ++k) {
        uint32_t bits = packNodeBits16(rawNodes[base + k]);
        anyBits |= (bits & 0x3u);
        dstCNodes[base + k] = bits | (rawGuides[base + k] ? CN_BIT_GUIDE : 0u);
      }
    }
    if (z < 16) {
      const uint32_t pBit = p->layerIsHorz[z] ? 1u : 2u;
      const uint32_t npBit = p->layerIsHorz[z] ? 2u : 1u;
      if (anyBits & pBit) prefMask |= static_cast<uint16_t>(1u << z);
      if (anyBits & npBit) nonPrefMask |= static_cast<uint16_t>(1u << z);
    }
  }
  s->cfg.layerPrefMask = prefMask;
  s->cfg.layerNonPrefMask = nonPrefMask;

  s->hXCoords.assign(p->xCoords, p->xCoords + xDim);
  s->hYCoords.assign(p->yCoords, p->yCoords + yDim);

  s->hPrefOffs.resize(zDim);
  s->hNonPrefOffs.resize(zDim);
  int pOff = 0, npOff = 0;
  for (int z = 0; z < zDim; ++z) {
    s->hPrefOffs[z] = pOff;
    s->hNonPrefOffs[z] = npOff;
    pOff += p->layerIsHorz[z] ? yDim : xDim;
    npOff += p->layerIsHorz[z] ? xDim : yDim;
  }

  s->cfg.xDim = xDim;
  s->cfg.yDim = yDim;
  s->cfg.zDim = zDim;
  s->cfg.planeSize = planeSize;
  s->cfg.numNodes = numNodes;
  s->cfg.numPrefLines = totPref;
  s->cfg.numNonPrefLines = totNonPref;
  s->cfg.roiX1 = 0;
  s->cfg.roiY1 = 0;
  s->cfg.roiX2 = xDim - 1;
  s->cfg.roiY2 = yDim - 1;
  s->cfg.allGuidesOne = p->allGuidesOne;
  s->cfg.useRoi = 0;
  fillRoiTotals(s->cfg, s->hIsHorz);
  s->currentWorkerTag = workerTag;
  s->needFullFlagClear = true;
  s->prevNumSrc = 0;
  s->prevNumDst = 0;
  s->prevDirtyX1 = 0;
  s->prevDirtyY1 = 0;
  s->prevDirtyX2 = xDim - 1;
  s->prevDirtyY2 = yDim - 1;

  cudaMemcpyAsync(s->dCNodes, s->hCNodes, numNodes * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream);
  if (s->hMetaBuf && !s->ownsCoords && !s->ownsZ &&
      static_cast<size_t>(xDim) <= POOL_COORDS &&
      static_cast<size_t>(yDim) <= POOL_COORDS &&
      static_cast<size_t>(zDim) <= POOL_Z) {
    uint8_t* mb = s->hMetaBuf;
    std::memcpy(mb, p->xCoords, xDim * sizeof(int32_t));
    std::memcpy(mb + s->offMetaY, p->yCoords, yDim * sizeof(int32_t));
    std::memcpy(mb + s->offMetaZ, p->zHeights, zDim * sizeof(int32_t));
    std::memcpy(mb + s->offMetaIsH, p->layerIsHorz, zDim);
    std::memcpy(mb + s->offMetaBlk, p->layerBlkPen, zDim * sizeof(uint32_t));
    std::memcpy(mb + s->offMetaPrefO, s->hPrefOffs.data(), zDim * sizeof(int32_t));
    std::memcpy(mb + s->offMetaNpO, s->hNonPrefOffs.data(), zDim * sizeof(int32_t));
    cudaMemcpyAsync(s->dXCoords, mb, s->slabMetaBytes, cudaMemcpyHostToDevice, s->stream);
  } else {
    cudaMemcpyAsync(s->dXCoords, p->xCoords, xDim * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->dYCoords, p->yCoords, yDim * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->dZHeights, p->zHeights, zDim * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->dIsHorz, p->layerIsHorz, zDim, cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->dBlkPen, p->layerBlkPen, zDim * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->dLayerPrefOffs, s->hPrefOffs.data(), zDim * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
    cudaMemcpyAsync(s->dLayerNonPrefOffs, s->hNonPrefOffs.data(), zDim * sizeof(int32_t), cudaMemcpyHostToDevice, s->stream);
  }
  s->uploadPending = true;

  auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
  g_uploads.fetch_add(1, std::memory_order_relaxed);
  g_uploadUs.fetch_add(static_cast<uint64_t>(us), std::memory_order_relaxed);
  return s;
}

int32_t drt_gpu_search(void* slotPtr,
                       uint64_t workerTag,
                       const DrtGpuSearchParams* sp,
                       int32_t* outXYZ,
                       int32_t maxOutPts,
                       uint32_t* outBestCost,
                       int32_t* outRounds) {
  auto t0 = std::chrono::steady_clock::now();
  GpuSlot* s = static_cast<GpuSlot*>(slotPtr);
  if (!s || s->currentWorkerTag != workerTag || sp->numSrc <= 0 || sp->numDst <= 0) {
    return -10;
  }

  const auto& gc = getGlobalConfig();
  s->cfg.gridCostCfg = sp->gridCostCfg;
  s->cfg.drcCost = sp->drcCost;
  s->cfg.markerCost = sp->markerCost;
  s->cfg.fixedCost = sp->fixedCost;
  {
    uint64_t gm = static_cast<uint64_t>(sp->guideCostCfg) * sp->jumperMult;
    s->cfg.guideMultEff = (gm >= INF32) ? (INF32 - 1u) : static_cast<uint32_t>(gm);
  }
  s->cfg.allGuidesOne = sp->allGuidesOne;

  int32_t dMinX = 0x7FFFFFFF, dMaxX = -0x7FFFFFFF;
  int32_t dMinY = 0x7FFFFFFF, dMaxY = -0x7FFFFFFF;
  {
    const int planeSize = s->cfg.planeSize;
    const int xDim = s->cfg.xDim;
    const int yDim = s->cfg.yDim;
    for (int i = 0; i < sp->numDst; ++i) {
      const int idx = sp->dstIdx[i];
      const int z = idx / planeSize;
      const int rem = idx - z * planeSize;
      const int x = s->hIsHorz[z] ? (rem % xDim) : (rem / yDim);
      const int y = s->hIsHorz[z] ? (rem / xDim) : (rem % yDim);
      const int32_t cx = s->hXCoords[x];
      const int32_t cy = s->hYCoords[y];
      if (cx < dMinX) dMinX = cx;
      if (cx > dMaxX) dMaxX = cx;
      if (cy < dMinY) dMinY = cy;
      if (cy > dMaxY) dMaxY = cy;
    }
  }
  s->cfg.dstMinX = dMinX;
  s->cfg.dstMaxX = dMaxX;
  s->cfg.dstMinY = dMinY;
  s->cfg.dstMaxY = dMaxY;
  s->cfg.roiMinExitCost = sp->roiMinExitCost;

  bool useRoi = false;
  if (gc.useRoi &&
      sp->roiX1 >= 0 && sp->roiY1 >= 0 &&
      sp->roiX2 >= sp->roiX1 && sp->roiY2 >= sp->roiY1 &&
      sp->roiX2 < s->cfg.xDim && sp->roiY2 < s->cfg.yDim) {
    int roiArea = (sp->roiX2 - sp->roiX1 + 1) * (sp->roiY2 - sp->roiY1 + 1);
    if (roiArea < (s->cfg.planeSize * 3) / 4) {
      useRoi = true;
    }
  }
  if (useRoi) {
    s->cfg.roiX1 = sp->roiX1;
    s->cfg.roiY1 = sp->roiY1;
    s->cfg.roiX2 = sp->roiX2;
    s->cfg.roiY2 = sp->roiY2;
    s->cfg.useRoi = 1;
    g_roiSearches.fetch_add(1, std::memory_order_relaxed);
  } else {
    s->cfg.roiX1 = 0;
    s->cfg.roiY1 = 0;
    s->cfg.roiX2 = s->cfg.xDim - 1;
    s->cfg.roiY2 = s->cfg.yDim - 1;
    s->cfg.useRoi = 0;
  }
  fillRoiTotals(s->cfg, s->hIsHorz);

  s->ensurePrevCap(std::max(sp->numSrc, sp->numDst));

  size_t offCfg = 0;
  size_t off = align16(sizeof(GridCfg));
  size_t offDirtyIdx = off;
  if (sp->numDirty > 0) off = align16(off + sp->numDirty * sizeof(int32_t));
  size_t offDirtyBits = off;
  if (sp->numDirty > 0) off = align16(off + sp->numDirty * sizeof(uint32_t));
  size_t offGuideOps = off;
  if (!sp->allGuidesOne && sp->numGuideOps > 0) {
    off = align16(off + sp->numGuideOps * sizeof(DrtGpuGuideRect));
  }
  size_t offSrcIdx = off;
  off = align16(off + sp->numSrc * sizeof(int32_t));
  size_t offDstIdx = off;
  off = align16(off + sp->numDst * sizeof(int32_t));
  size_t totalPackBytes = off;

  s->ensurePackCap(totalPackBytes);
  uint8_t* hp = s->hSearchPack;
  if (sp->numDirty > 0) {
    std::memcpy(hp + offDirtyIdx, sp->dirtyIdx, sp->numDirty * sizeof(int32_t));
    const GridNode* dn = static_cast<const GridNode*>(sp->dirtyNodes);
    uint32_t* db = reinterpret_cast<uint32_t*>(hp + offDirtyBits);
    for (int i = 0; i < sp->numDirty; ++i) {
      uint32_t bits = packNodeBits16(dn[i]);
      db[i] = bits;
      if (bits & 0x3u) {
        int z = sp->dirtyIdx[i] / s->cfg.planeSize;
        if (z >= 0 && z < 16) {
          const uint32_t pBit = s->hIsHorz[z] ? 1u : 2u;
          const uint32_t npBit = s->hIsHorz[z] ? 2u : 1u;
          if (bits & pBit) s->cfg.layerPrefMask |= static_cast<uint16_t>(1u << z);
          if (bits & npBit) s->cfg.layerNonPrefMask |= static_cast<uint16_t>(1u << z);
        }
      }
    }
    g_dirtyNodes.fetch_add(sp->numDirty, std::memory_order_relaxed);
  }
  std::memcpy(hp + offCfg, &s->cfg, sizeof(GridCfg));
  if (!sp->allGuidesOne && sp->numGuideOps > 0) {
    std::memcpy(hp + offGuideOps, sp->guideOps, sp->numGuideOps * sizeof(DrtGpuGuideRect));
  }
  std::memcpy(hp + offSrcIdx, sp->srcIdx, sp->numSrc * sizeof(int32_t));
  std::memcpy(hp + offDstIdx, sp->dstIdx, sp->numDst * sizeof(int32_t));

  const int concLimit = (gc.maxConc > 0 && s->cfg.numNodes >= gc.concMinNodes) ? gc.maxConc : 0;
  auto tGate0 = gc.kprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  getConcGate().acquire(concLimit);
  if (gc.kprof && concLimit > 0) {
    g_kpGateUs.fetch_add(
        static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - tGate0).count()),
        std::memory_order_relaxed);
  }

  cudaMemcpyAsync(s->dSearchPack, hp, totalPackBytes, cudaMemcpyHostToDevice, s->stream);

  const GridCfg* dCfgPtr = reinterpret_cast<const GridCfg*>(s->dSearchPack + offCfg);
  const int32_t* dDirtyIdx = (sp->numDirty > 0)
                                 ? reinterpret_cast<const int32_t*>(s->dSearchPack + offDirtyIdx)
                                 : nullptr;
  const uint32_t* dDirtyBits = (sp->numDirty > 0)
                                   ? reinterpret_cast<const uint32_t*>(s->dSearchPack + offDirtyBits)
                                   : nullptr;
  const DrtGpuGuideRect* dGuideOps = (!sp->allGuidesOne && sp->numGuideOps > 0)
                                         ? reinterpret_cast<const DrtGpuGuideRect*>(s->dSearchPack + offGuideOps)
                                         : nullptr;
  const int32_t* dSrcIdx = reinterpret_cast<const int32_t*>(s->dSearchPack + offSrcIdx);
  const int32_t* dDstIdx = reinterpret_cast<const int32_t*>(s->dSearchPack + offDstIdx);

  const int maxRounds = sp->maxSweepRounds > 0 ? sp->maxSweepRounds : 32;
  int32_t rounds = 0;
  int32_t plen = runSweepPass(
      s, dCfgPtr, dDirtyIdx, dDirtyBits, sp->numDirty, sp->guideOps, dGuideOps, sp->numGuideOps,
      dSrcIdx, sp->numSrc, dDstIdx, sp->numDst, maxRounds, false, rounds);

  const uint32_t pass1Cost = static_cast<uint32_t>(s->hResPack->hdr.bestDstPack >> 32);
  const bool roiExitCertified = (sp->roiMinExitCost > 0 && pass1Cost < sp->roiMinExitCost);
  const bool penRetry = (useRoi && sp->allGuidesOne && plen > 0 &&
                         !roiExitCertified &&
                         s->hResPack->hdr.pathHasPenalty != 0);
  if (useRoi && (plen <= 0 || penRetry)) {
    g_roiFallbacks.fetch_add(1, std::memory_order_relaxed);
    if (penRetry) {
      g_roiPenRetries.fetch_add(1, std::memory_order_relaxed);
    }
    const int32_t oldX1 = s->cfg.roiX1;
    const int32_t oldY1 = s->cfg.roiY1;
    const int32_t oldX2 = s->cfg.roiX2;
    const int32_t oldY2 = s->cfg.roiY2;
    s->cfg.roiX1 = 0;
    s->cfg.roiY1 = 0;
    s->cfg.roiX2 = s->cfg.xDim - 1;
    s->cfg.roiY2 = s->cfg.yDim - 1;
    s->cfg.useRoi = 0;
    fillRoiTotals(s->cfg, s->hIsHorz);
    std::memcpy(hp + offCfg, &s->cfg, sizeof(GridCfg));
    cudaMemcpyAsync(s->dSearchPack + offCfg, hp + offCfg, sizeof(GridCfg), cudaMemcpyHostToDevice, s->stream);
    if (gc.warmRoi) {
      const int perLayer = (oldX2 - oldX1 + 1) + (oldY2 - oldY1 + 1);
      const int bTotal = s->cfg.zDim * perLayer;
      const int bBlocks = std::min(256, std::max(1, (bTotal + 255) / 256));
      activateRoiBoundaryKernel<<<bBlocks, 256, 0, s->stream>>>(
          dCfgPtr, s->dDist, s->dXCoords, s->dYCoords, s->dIsHorz,
          s->dLayerPrefOffs, s->dLayerNonPrefOffs, s->dBestDstPack,
          s->dPrefActive, s->dNonPrefActive,
          oldX1, oldY1, oldX2, oldY2);
    }
    int32_t fbRounds = 0;
    plen = runSweepPass(
        s, dCfgPtr, nullptr, nullptr, 0, nullptr, nullptr, 0,
        dSrcIdx, sp->numSrc, dDstIdx, sp->numDst, maxRounds, true, fbRounds);
    rounds += fbRounds;
  }

  int capPts = std::min(maxOutPts, MAX_OUT_PTS);
  if (outBestCost) *outBestCost = static_cast<uint32_t>(s->hResPack->hdr.bestDstPack >> 32);
  if (outRounds) *outRounds = rounds;

  if (plen > 0 && plen <= capPts) {
    if (plen <= PREFETCH_PTS) {
      std::memcpy(outXYZ, s->hResPack->prefXYZ, plen * 3 * sizeof(int32_t));
    } else {
      cudaMemcpyAsync(outXYZ, s->dOutXYZ, plen * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, s->stream);
      cudaStreamSynchronize(s->stream);
    }
  }
  getConcGate().release(concLimit);

  auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
  g_searches.fetch_add(1, std::memory_order_relaxed);
  g_totalRounds.fetch_add(rounds, std::memory_order_relaxed);
  g_searchUs.fetch_add(static_cast<uint64_t>(us), std::memory_order_relaxed);
  return plen;
}

void drt_gpu_print_stats() {
  uint64_t up = g_uploads.load();
  uint64_t sr = g_searches.load();
  uint64_t rs = g_roiSearches.load();
  uint64_t rf = g_roiFallbacks.load();
  uint64_t rpr = g_roiPenRetries.load();
  uint64_t dn = g_dirtyNodes.load();
  uint64_t rd = g_totalRounds.load();
  double upMs = g_uploadUs.load() / 1000.0;
  double srMs = g_searchUs.load() / 1000.0;
  std::fprintf(stderr,
               "[DRT-GPU STATS] grid_uploads=%lu (%.1f ms, avg %.2f ms) | "
               "gpu_searches=%lu (%.1f ms, avg %.2f ms, avg_rounds=%.2f) | "
               "roi=%lu (fb=%lu, pen_retry=%lu) | avg_dirty=%.1f\n",
               static_cast<unsigned long>(up), upMs, up ? upMs / up : 0.0,
               static_cast<unsigned long>(sr), srMs, sr ? srMs / sr : 0.0,
               sr ? static_cast<double>(rd) / sr : 0.0,
               static_cast<unsigned long>(rs), static_cast<unsigned long>(rf),
               static_cast<unsigned long>(rpr),
               sr ? static_cast<double>(dn) / sr : 0.0);
  uint64_t ks = g_kpSamples.load();
  if (ks > 0) {
    double inv = 1.0 / (1000.0 * static_cast<double>(ks));
    std::fprintf(stderr,
                 "[DRT-GPU KPROF] samples=%lu avg_ms: Prep=%.3f Dirty=%.3f Guide=%.3f "
                 "Seed=%.3f Pref=%.3f Z=%.3f NonPref=%.3f Trace=%.3f | GateAvg=%.3f\n",
                 static_cast<unsigned long>(ks),
                 g_kpPrepUs.load() * inv, g_kpDirtyUs.load() * inv,
                 g_kpGuideUs.load() * inv, g_kpSeedUs.load() * inv,
                 g_kpPrefUs.load() * inv, g_kpZUs.load() * inv,
                 g_kpNpUs.load() * inv, g_kpTraceUs.load() * inv,
                 sr ? g_kpGateUs.load() / (1000.0 * sr) : 0.0);
  }
}

int32_t drt_gpu_sync_dirty(void* mainSlotPtr,
                           uint64_t workerTag,
                           const int32_t* dirtyIdx,
                           const void* dirtyNodes,
                           int32_t numDirty) {
  GpuSlot* s = static_cast<GpuSlot*>(mainSlotPtr);
  if (!s || s->currentWorkerTag != workerTag) return -1;

  // Ensure mainSlot->dCNodes has zero stale SRC/DST bits before cloning.
  if (!s->needFullFlagClear && (s->prevNumSrc > 0 || s->prevNumDst > 0)) {
    const int clrBlocks = std::min(64, std::max(1, (std::max(s->prevNumSrc, s->prevNumDst) + 255) / 256));
    clearPrevSrcDstKernel<<<clrBlocks, 256, 0, s->stream>>>(
        s->dCNodes, s->dPrevSrcIdx, s->prevNumSrc, s->dPrevDstIdx, s->prevNumDst);
    s->prevNumSrc = 0;
    s->prevNumDst = 0;
  }

  if (numDirty > 0 && dirtyIdx && dirtyNodes) {
    size_t offIdx = 0;
    size_t offBits = align16(numDirty * sizeof(int32_t));
    size_t totalBytes = align16(offBits + numDirty * sizeof(uint32_t));
    s->ensurePackCap(totalBytes);
    uint8_t* hp = s->hSearchPack;
    std::memcpy(hp + offIdx, dirtyIdx, numDirty * sizeof(int32_t));
    const GridNode* dn = static_cast<const GridNode*>(dirtyNodes);
    uint32_t* db = reinterpret_cast<uint32_t*>(hp + offBits);
    for (int i = 0; i < numDirty; ++i) {
      uint32_t bits = packNodeBits16(dn[i]);
      db[i] = bits;
      if (bits & 0x3u) {
        int z = dirtyIdx[i] / s->cfg.planeSize;
        if (z >= 0 && z < 16) {
          const uint32_t pBit = s->hIsHorz[z] ? 1u : 2u;
          const uint32_t npBit = s->hIsHorz[z] ? 2u : 1u;
          if (bits & pBit) s->cfg.layerPrefMask |= static_cast<uint16_t>(1u << z);
          if (bits & npBit) s->cfg.layerNonPrefMask |= static_cast<uint16_t>(1u << z);
        }
      }
    }
    cudaMemcpyAsync(s->dSearchPack, hp, totalBytes, cudaMemcpyHostToDevice, s->stream);
    const int dirtyBlocks = std::min(512, std::max(1, (numDirty + 255) / 256));
    applyDirtyKernel<<<dirtyBlocks, 256, 0, s->stream>>>(
        s->dCNodes,
        reinterpret_cast<const int32_t*>(s->dSearchPack + offIdx),
        reinterpret_cast<const uint32_t*>(s->dSearchPack + offBits),
        numDirty);
    g_dirtyNodes.fetch_add(numDirty, std::memory_order_relaxed);
  }
  cudaEventRecord(s->cloneReadyEvent, s->stream);
  return 0;
}

void* drt_gpu_clone_slot(void* mainSlotPtr, uint64_t workerTag, uint64_t cloneTag) {
  GpuSlot* s = static_cast<GpuSlot*>(mainSlotPtr);
  if (!s || s->currentWorkerTag != workerTag) return nullptr;
  GpuSlot* c = getSpecSlotPool().acquire();
  if (!c) return nullptr;

  const int xDim = s->cfg.xDim;
  const int yDim = s->cfg.yDim;
  const int zDim = s->cfg.zDim;
  const int planeSize = s->cfg.planeSize;
  const int numNodes = s->cfg.numNodes;

  c->ensureGridCap(numNodes, planeSize, std::max(xDim, yDim), zDim,
                   s->cfg.numPrefLines, s->cfg.numNonPrefLines);

  const bool sameDims = (c->lastXDim == xDim && c->lastYDim == yDim && c->lastZDim == zDim);
  const bool sameMeta = (c->lastMetaTag == workerTag && sameDims);
  c->cfg = s->cfg;
  if (!sameMeta) {
    c->hXCoords = s->hXCoords;
    c->hYCoords = s->hYCoords;
    c->hPrefOffs = s->hPrefOffs;
    c->hNonPrefOffs = s->hNonPrefOffs;
    std::memcpy(c->hIsHorz, s->hIsHorz, MAX_LAYERS);
  }

  cudaStreamWaitEvent(c->stream, s->cloneReadyEvent, 0);
  // Asynchronous device-to-device copy of the CompactNode grid.
  cudaMemcpyAsync(c->dCNodes, s->dCNodes, numNodes * sizeof(uint32_t),
                  cudaMemcpyDeviceToDevice, c->stream);
  if (!sameMeta) {
    if (!s->ownsCoords && !s->ownsZ && !c->ownsCoords && !c->ownsZ && s->slabMetaBytes > 0) {
      cudaMemcpyAsync(c->dXCoords, s->dXCoords, s->slabMetaBytes,
                      cudaMemcpyDeviceToDevice, c->stream);
    } else {
      cudaMemcpyAsync(c->dXCoords, s->dXCoords, xDim * sizeof(int32_t), cudaMemcpyDeviceToDevice, c->stream);
      cudaMemcpyAsync(c->dYCoords, s->dYCoords, yDim * sizeof(int32_t), cudaMemcpyDeviceToDevice, c->stream);
      cudaMemcpyAsync(c->dZHeights, s->dZHeights, zDim * sizeof(int32_t), cudaMemcpyDeviceToDevice, c->stream);
      cudaMemcpyAsync(c->dIsHorz, s->dIsHorz, zDim, cudaMemcpyDeviceToDevice, c->stream);
      cudaMemcpyAsync(c->dBlkPen, s->dBlkPen, zDim * sizeof(uint32_t), cudaMemcpyDeviceToDevice, c->stream);
      cudaMemcpyAsync(c->dLayerPrefOffs, s->dLayerPrefOffs, zDim * sizeof(int32_t), cudaMemcpyDeviceToDevice, c->stream);
      cudaMemcpyAsync(c->dLayerNonPrefOffs, s->dLayerNonPrefOffs, zDim * sizeof(int32_t), cudaMemcpyDeviceToDevice, c->stream);
    }
    c->lastMetaTag = workerTag;
  }

  if (!sameDims || c->prevDirtyX2 < 0 || c->prevDirtyX2 >= xDim || c->prevDirtyY2 >= yDim) {
    c->needFullFlagClear = true;
    c->prevDirtyX1 = 0;
    c->prevDirtyY1 = 0;
    c->prevDirtyX2 = xDim - 1;
    c->prevDirtyY2 = yDim - 1;
  } else {
    c->needFullFlagClear = false;
  }
  c->lastXDim = xDim;
  c->lastYDim = yDim;
  c->lastZDim = zDim;
  c->currentWorkerTag = cloneTag;
  c->prevNumSrc = 0;
  c->prevNumDst = 0;
  c->uploadPending = false;
  return c;
}

void drt_gpu_release_clone(void* cloneSlotPtr) {
  GpuSlot* c = static_cast<GpuSlot*>(cloneSlotPtr);
  getSpecSlotPool().release(c);
}

}  // extern "C"
