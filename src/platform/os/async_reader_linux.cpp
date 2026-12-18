#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <new>

#include "src/platform/os/async_reader.hpp"

namespace gufo::platform {

namespace {

int sys_io_uring_setup(std::uint32_t entries, io_uring_params* params) {
  return static_cast<int>(syscall(__NR_io_uring_setup, entries, params));
}

int sys_io_uring_enter(int fd, std::uint32_t to_submit,
                       std::uint32_t min_complete, std::uint32_t flags) {
  return static_cast<int>(syscall(__NR_io_uring_enter, fd, to_submit,
                                  min_complete, flags, nullptr, 0));
}

}  // namespace

struct AsyncReader::Impl {
  int fd = -1;
  void* sq_ptr = MAP_FAILED;
  std::size_t sq_map_size = 0;
  void* cq_ptr = MAP_FAILED;
  std::size_t cq_map_size = 0;
  io_uring_sqe* sqes = nullptr;
  std::size_t sqes_map_size = 0;
  bool single_mmap = false;

  std::uint32_t* sq_head = nullptr;
  std::uint32_t* sq_tail = nullptr;
  std::uint32_t* sq_ring_mask = nullptr;
  std::uint32_t* sq_array = nullptr;

  std::uint32_t* cq_head = nullptr;
  std::uint32_t* cq_tail = nullptr;
  std::uint32_t* cq_ring_mask = nullptr;
  io_uring_cqe* cqes = nullptr;

  std::uint32_t sq_mask = 0;
  std::uint32_t sq_entries = 0;
  std::uint32_t cq_mask = 0;

  ~Impl() noexcept {
    if (sqes && sqes != MAP_FAILED)
      munmap(sqes, sqes_map_size);
    if (!single_mmap && cq_ptr != MAP_FAILED)
      munmap(cq_ptr, cq_map_size);
    if (sq_ptr != MAP_FAILED)
      munmap(sq_ptr, sq_map_size);
    if (fd >= 0)
      close(fd);
  }
};

std::unique_ptr<AsyncReader> AsyncReader::Create(
    std::uint32_t entries) noexcept {
  if (entries == 0)
    return nullptr;
  auto impl = std::unique_ptr<Impl>(new (std::nothrow) Impl());
  if (!impl)
    return nullptr;

  io_uring_params params{};
  impl->fd = sys_io_uring_setup(entries, &params);
  if (impl->fd < 0)
    return nullptr;

  impl->sq_entries = params.sq_entries;
  impl->sq_map_size =
      params.sq_off.array + params.sq_entries * sizeof(std::uint32_t);
  impl->cq_map_size =
      params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
  if (params.features & IORING_FEAT_SINGLE_MMAP) {
    impl->single_mmap = true;
    if (impl->cq_map_size > impl->sq_map_size)
      impl->sq_map_size = impl->cq_map_size;
    impl->cq_map_size = impl->sq_map_size;
  }

  impl->sq_ptr = mmap(nullptr, impl->sq_map_size, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, impl->fd, IORING_OFF_SQ_RING);
  if (impl->sq_ptr == MAP_FAILED)
    return nullptr;

  if (impl->single_mmap) {
    impl->cq_ptr = impl->sq_ptr;
  } else {
    impl->cq_ptr =
        mmap(nullptr, impl->cq_map_size, PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_POPULATE, impl->fd, IORING_OFF_CQ_RING);
    if (impl->cq_ptr == MAP_FAILED)
      return nullptr;
  }

  impl->sqes_map_size = params.sq_entries * sizeof(io_uring_sqe);
  void* sqes_raw = mmap(nullptr, impl->sqes_map_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, impl->fd, IORING_OFF_SQES);
  if (sqes_raw == MAP_FAILED)
    return nullptr;
  impl->sqes = static_cast<io_uring_sqe*>(sqes_raw);

  auto* sq_base = static_cast<std::uint8_t*>(impl->sq_ptr);
  impl->sq_head =
      reinterpret_cast<std::uint32_t*>(sq_base + params.sq_off.head);
  impl->sq_tail =
      reinterpret_cast<std::uint32_t*>(sq_base + params.sq_off.tail);
  impl->sq_ring_mask =
      reinterpret_cast<std::uint32_t*>(sq_base + params.sq_off.ring_mask);
  impl->sq_array =
      reinterpret_cast<std::uint32_t*>(sq_base + params.sq_off.array);
  impl->sq_mask = *impl->sq_ring_mask;

  auto* cq_base = static_cast<std::uint8_t*>(impl->cq_ptr);
  impl->cq_head =
      reinterpret_cast<std::uint32_t*>(cq_base + params.cq_off.head);
  impl->cq_tail =
      reinterpret_cast<std::uint32_t*>(cq_base + params.cq_off.tail);
  impl->cq_ring_mask =
      reinterpret_cast<std::uint32_t*>(cq_base + params.cq_off.ring_mask);
  impl->cqes = reinterpret_cast<io_uring_cqe*>(cq_base + params.cq_off.cqes);
  impl->cq_mask = *impl->cq_ring_mask;

  return std::unique_ptr<AsyncReader>(new (std::nothrow)
                                          AsyncReader(impl.release()));
}

AsyncReader::~AsyncReader() noexcept {
  delete impl_;
}

bool AsyncReader::Submit(const AsyncReadRequest* reqs,
                         std::uint32_t count) noexcept {
  if (count == 0)
    return true;
  if (!impl_ || !reqs)
    return false;

  std::uint32_t tail = *impl_->sq_tail;
  const std::uint32_t head = *impl_->sq_head;
  std::atomic_thread_fence(std::memory_order_acquire);
  if (impl_->sq_entries - (tail - head) < count)
    return false;

  for (std::uint32_t i = 0; i < count; ++i) {
    const std::uint32_t idx = (tail + i) & impl_->sq_mask;
    io_uring_sqe& sqe = impl_->sqes[idx];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = IORING_OP_READ;
    sqe.fd = reqs[i].file;
    sqe.off = reqs[i].offset;
    sqe.addr = reinterpret_cast<std::uint64_t>(reqs[i].buffer);
    sqe.len = reqs[i].bytes;
    sqe.user_data = reqs[i].user_data;
    impl_->sq_array[idx] = idx;
  }

  std::atomic_thread_fence(std::memory_order_release);
  *impl_->sq_tail = tail + count;
  std::atomic_thread_fence(std::memory_order_seq_cst);

  std::uint32_t left = count;
  while (left > 0) {
    const int rc = sys_io_uring_enter(impl_->fd, left, 0, 0);
    if (rc < 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (rc == 0)
      return false;
    left -= static_cast<std::uint32_t>(rc);
  }
  return true;
}

int AsyncReader::Wait(AsyncReadCompletion* out, std::uint32_t max_out,
                      std::uint32_t min_complete) noexcept {
  if (!impl_ || !out || max_out == 0)
    return -1;
  min_complete = std::min(min_complete, max_out);

  for (;;) {
    std::uint32_t head = *impl_->cq_head;
    const std::uint32_t tail = *impl_->cq_tail;
    std::atomic_thread_fence(std::memory_order_acquire);
    const std::uint32_t avail = tail - head;
    if (avail > 0) {
      const std::uint32_t take = std::min(avail, max_out);
      for (std::uint32_t i = 0; i < take; ++i) {
        const io_uring_cqe& cqe = impl_->cqes[(head + i) & impl_->cq_mask];
        out[i].user_data = cqe.user_data;
        out[i].result = cqe.res;
      }
      std::atomic_thread_fence(std::memory_order_release);
      *impl_->cq_head = head + take;
      return static_cast<int>(take);
    }
    if (min_complete == 0)
      return 0;
    const int rc =
        sys_io_uring_enter(impl_->fd, 0, min_complete, IORING_ENTER_GETEVENTS);
    if (rc < 0 && errno != EINTR)
      return -1;
  }
}

}  // namespace gufo::platform
