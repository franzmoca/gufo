#include "src/runtime/hip/expert_stream/stripe_file.hpp"

#include <cstring>

#include "src/runtime/hip/expert_stream/file_reads.hpp"

namespace gufo::expert_stream {

namespace {

/* Header layout (little endian). */
constexpr char kTailMagic[8] = {'G', 'U', 'F', 'O', 'E', 'T', 'L', '1'};
constexpr uint32_t kTailVersion = 1;
constexpr uint32_t kTailVersionV2 = 2;
constexpr uint32_t kTailFlagIsHead = 1;
constexpr uint32_t kTailFlagHasSlotMap = 2;
constexpr size_t kTailHeader = 8192;
constexpr size_t kTailHeaderV2 = 40960;

template<typename T>
T read_le(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

}  // namespace

const char* read_packed_header(platform::PlatformFile fd, PackedKind kind,
                               uint32_t n_layer, uint32_t n_pieces,
                               uint32_t n_expert,
                               const std::vector<PackedExpect>& expect,
                               PackedHeader& out) {
  std::vector<uint8_t> header(kTailHeader);
  auto& slices = out.slices;
  auto& slot_of = out.slot_of;
  slices.assign(n_layer, {});
  slot_of.clear();
  bool ok = read_all(fd, header.data(), header.size(), 0);
  const uint8_t* h = header.data();
  const uint32_t version = ok ? read_le<uint32_t>(h + 8) : 0;
  if (!ok || std::memcmp(h, kTailMagic, sizeof(kTailMagic)) != 0 ||
      (version != kTailVersion && version != kTailVersionV2) ||
      (version == kTailVersion && kind == PackedKind::kHead) ||
      read_le<uint32_t>(h + 12) != n_layer ||
      read_le<uint32_t>(h + 16) != n_expert)
    return "not a packed expert file for this model layout";
  uint32_t flags = 0, n_files = 0;
  size_t pos = 0;
  out.version = version;
  if (version == kTailVersion) {
    out.start_ppm = read_le<uint32_t>(h + 20);
    out.end_ppm = 1000000;
    n_files = read_le<uint32_t>(h + 24);
    pos = 28;
  } else {
    out.start_ppm = read_le<uint32_t>(h + 20);
    out.end_ppm = read_le<uint32_t>(h + 24);
    flags = read_le<uint32_t>(h + 28);
    n_files = read_le<uint32_t>(h + 32);
    pos = 36;
    if (kind == PackedKind::kHead && !(flags & kTailFlagIsHead))
      return "file is a tails file, not heads";
    if (kind == PackedKind::kTail && (flags & kTailFlagIsHead))
      return "file is a heads file, not tails";
  }
  std::vector<uint64_t> file_size(n_files);
  for (uint32_t i = 0; i < n_files && pos + 8 <= kTailHeader; ++i, pos += 8)
    file_size[i] = read_le<uint64_t>(h + pos);
  for (uint32_t l = 0; l < n_layer && ok; ++l)
    for (uint32_t p = 0; p < n_pieces && ok; ++p) {
      const size_t entry_bytes = version == kTailVersion ? 36 : 44;
      if (pos + entry_bytes > kTailHeader) {
        ok = false;
        break;
      }
      uint64_t bytes = 0, start = 0, end = 0, padded = 0, base = 0;
      uint32_t file = 0;
      if (version == kTailVersion) {
        bytes = read_le<uint64_t>(h + pos);
        start = read_le<uint64_t>(h + pos + 8);
        end = bytes;
        padded = read_le<uint64_t>(h + pos + 16);
        base = read_le<uint64_t>(h + pos + 24);
        file = read_le<uint32_t>(h + pos + 32);
      } else {
        bytes = read_le<uint64_t>(h + pos);
        start = read_le<uint64_t>(h + pos + 8);
        end = read_le<uint64_t>(h + pos + 16);
        padded = read_le<uint64_t>(h + pos + 24);
        base = read_le<uint64_t>(h + pos + 32);
        file = read_le<uint32_t>(h + pos + 40);
      }
      pos += entry_bytes;
      const PackedExpect& src = expect[size_t{l} * n_pieces + p];
      ok = bytes == src.bytes && base == src.offset && start < end &&
           end <= bytes && padded >= end - start && file < n_files &&
           src.shard_size && *src.shard_size == file_size[file];
      if (kind == PackedKind::kHead)
        ok = ok && start == 0 && end < bytes;
      else if (kind == PackedKind::kTail)
        ok = ok && start > 0 && end == bytes;
      slices[l][p].start = start;
      slices[l][p].end = end;
      slices[l][p].stride = padded;
    }
  for (uint32_t l = 0; l < n_layer && ok; ++l, pos += 16) {
    if (pos + 16 > kTailHeader) {
      ok = false;
      break;
    }
    const uint64_t first = read_le<uint64_t>(h + pos),
                   record = read_le<uint64_t>(h + pos + 8);
    uint64_t piece = 0;
    for (uint32_t p = 0; p < n_pieces; ++p) {
      const uint64_t padded = slices[l][p].stride;
      slices[l][p].first = first + piece;
      slices[l][p].stride = record;
      piece += padded;
    }
    ok = piece == record && first % kDirectAlign == 0 &&
         record % kDirectAlign == 0;
  }
  if (ok && version == kTailVersionV2 && (flags & kTailFlagHasSlotMap)) {
    const size_t map_bytes = static_cast<size_t>(n_layer) * n_expert * 2;
    if (kTailHeader + map_bytes > kTailHeaderV2) {
      ok = false;
    } else {
      std::vector<uint8_t> raw(map_bytes);
      ok = read_all(fd, raw.data(), raw.size(), kTailHeader);
      slot_of.resize(static_cast<size_t>(n_layer) * n_expert);
      for (uint32_t l = 0; l < n_layer && ok; ++l) {
        std::vector<uint8_t> seen(n_expert, 0);
        for (uint32_t e = 0; e < n_expert && ok; ++e) {
          const uint16_t s =
              read_le<uint16_t>(raw.data() + (size_t{l} * n_expert + e) * 2);
          if (s >= n_expert || seen[s]) {
            ok = false;
          } else {
            seen[s] = 1;
            slot_of[size_t{l} * n_expert + e] = s;
          }
        }
      }
    }
  }
  out.end = slices[n_layer - 1][0].first +
            (uint64_t)n_expert * slices[n_layer - 1][0].stride;
  const std::optional<uint64_t> fsize = platform::FileSizeBytes(fd);
  if (ok && (!fsize || *fsize < out.end))
    ok = false;
  return ok ? nullptr
            : "it does not match this model's expert tensors; rebuild it";
}

}  // namespace gufo::expert_stream
