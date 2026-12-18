"""Stage one candidate against the pinned InfiniOps CUDA source."""
from pathlib import Path
import sys

base = Path(sys.argv[1])
kernel = base / "kernel.h"
legacy = base / "chunk_gated_delta_rule_legacy_kernel.cuh"
edits = {
    kernel: [
        ("#include <climits>", "#include <climits>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>"),
        ("template <typename Data, typename Gate, size_t D>\n__global__ void kernel",
         "template <typename Data, typename Gate, size_t D, bool Shared = false>\n__global__ void kernel"),
        ("  chunkGatedDeltaRuleRecurrentKernel<Data, Gate, float, D, D, D>(\n      workspace, out,",
         """  extern __shared__ float shared_state[];
  chunkGatedDeltaRuleRecurrentKernel<Data, Gate, float, D, D, D, Shared>(
      Shared ? shared_state : workspace, out,"""),
        ("  size_t bytes_{0};", """  static bool SharedRequested() {
    const char* value = std::getenv("INFINIOPS_CHUNK_DELTA_SHARED");
    return value && std::strcmp(value, "1") == 0;
  }

  template <typename Data, typename Gate, size_t D>
  bool CanUseShared() const {
    if constexpr (D != 128) {
      return false;
    } else {
      // Keep attribute changes out of graph capture and leave short decode
      // workloads and unsupported devices on the original implementation.
      if (!SharedRequested() || T_ <= 1) return false;
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream_), &capture)
              != cudaSuccess || capture != cudaStreamCaptureStatusNone)
        return false;
      constexpr int bytes = D * D * sizeof(float);
      auto fn = chunk_native_detail::kernel<Data, Gate, D, true>;
      int limit = 0;
      cudaFuncAttributes attributes{};
      if (cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                 device_.index()) != cudaSuccess ||
          cudaFuncGetAttributes(&attributes, fn) != cudaSuccess ||
          limit < bytes || attributes.sharedSizeBytes > size_t(limit - bytes))
        return false;
      const auto status = cudaFuncSetAttribute(
          fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      if (status != cudaSuccess)
        throw std::runtime_error("chunk delta shared-memory opt-in failed");
      return true;
    }
  }

  size_t bytes_{0};"""),
        ("    chunk_native_detail::kernel<Data, Gate, D><<<grid, D, 0, stream>>>(",
         """    if constexpr (D == 128) {
      if (CanUseShared<Data, Gate, D>()) {
        static thread_local bool reported = false;
        if (!reported) {
          std::fprintf(stderr, "CHUNK_DELTA_SHARED_SELECTED device=%d\u005cn",
                       device_.index());
          reported = true;
        }
        chunk_native_detail::kernel<Data, Gate, D, true>
            <<<grid, D, D * D * sizeof(float), stream>>>(
                nullptr, static_cast<const Data*>(ptr(0)),
                static_cast<const Data*>(ptr(1)),
                static_cast<const Data*>(ptr(2)),
                static_cast<const Gate*>(ptr(3)),
                static_cast<const Gate*>(ptr(4)),
                static_cast<Data*>(ptr(5)), ptr(6), ptr(7), ptr(8),
                static_cast<Data*>(ptr(9)), static_cast<Data*>(ptr(10)), p_);
        return;
      }
    }
    chunk_native_detail::kernel<Data, Gate, D><<<grid, D, 0, stream>>>("""),
    ],
    legacy: [
        ("          size_t Dv, size_t NUM_THREADS>",
         "          size_t Dv, size_t NUM_THREADS, bool Shared = false>"),
        ("  Tcompute* state_local = state_workspace + workspace_block;",
         "  Tcompute* state_local = Shared ? state_workspace : state_workspace + workspace_block;"),
    ],
}

result = {}
for path, replacements in edits.items():
    text = path.read_text()
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected source for {path.name}: {old}")
        text = text.replace(old, new, 1)
    result[path] = text
for path, text in result.items():
    path.write_text(text, newline="\n")
