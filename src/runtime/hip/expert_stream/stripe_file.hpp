#pragma once

/* Packed expert files for the expert store (store.cpp): the GUFOETL1 header
 * that tools/models/deepseek41flash/pack_expert_tails.py writes for tails,
 * heads and N-drive stripes, read and checked against the model's experts. */

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/hip/expert_stream/store.hpp"

namespace gufo::expert_stream {

/* An expert projection's slice in a packed file: bytes [start, end) of each
 * expert's projection, at first + slot * stride. */
struct TailSource {
  uint64_t start = 0;   // byte offset in the projection where this slice starts
  uint64_t end = 0;     // byte offset in the projection where this slice ends
  uint64_t first = 0;   // first record's slice offset in the packed file
  uint64_t stride = 0;  // bytes between consecutive records in the packed file
};

/* What the file must hold: a tails file ends every projection, a heads file
 * starts it, a stripe may hold any slice. */
enum class PackedKind { kTail, kHead, kStripe };

/* One model projection the file must match: its tensor offset and expert
 * size in the model shard, and that shard's size. */
struct PackedExpect {
  uint64_t offset = 0;
  uint64_t bytes = 0;
  std::optional<uint64_t> shard_size;
};

struct PackedHeader {
  uint32_t version = 0;
  uint32_t start_ppm = 0;
  uint32_t end_ppm = 0;
  std::vector<std::array<TailSource, kMaxPieces>> slices;  // [layer][piece]
  std::vector<uint16_t> slot_of;  // [layer * n_expert + e], empty if identity
  uint64_t end = 0;               // bytes the records span
};

/* Reads `file`'s header into `out` and checks it against `expect`
 * ([layer * n_pieces + piece]). Returns nullptr, or why the file does not
 * fit this model. */
const char* read_packed_header(platform::PlatformFile file, PackedKind kind,
                               uint32_t n_layer, uint32_t n_pieces,
                               uint32_t n_expert,
                               const std::vector<PackedExpect>& expect,
                               PackedHeader& out);

}  // namespace gufo::expert_stream
