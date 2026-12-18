#include "src/platform/os/async_reader.hpp"

namespace gufo::platform {

struct AsyncReader::Impl {};

std::unique_ptr<AsyncReader> AsyncReader::Create(std::uint32_t) noexcept {
  return nullptr;
}

AsyncReader::~AsyncReader() noexcept = default;

bool AsyncReader::Submit(const AsyncReadRequest*, std::uint32_t) noexcept {
  return false;
}

int AsyncReader::Wait(AsyncReadCompletion*, std::uint32_t,
                      std::uint32_t) noexcept {
  return -1;
}

}  // namespace gufo::platform
