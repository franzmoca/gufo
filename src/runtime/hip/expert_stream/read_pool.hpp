/* The expert store's reader threads: demand read phases, and the prefetch
 * jobs that run between and beside them. Internal to store.cpp. */
#ifndef GUFO_RUNTIME_HIP_EXPERT_STREAM_READ_POOL_HPP_
#define GUFO_RUNTIME_HIP_EXPERT_STREAM_READ_POOL_HPP_

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/fs.hpp"
#include "src/runtime/hip/expert_stream/store.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace gufo::expert_stream {

/* Read tasks are at most 1 MiB, cut at kDirectAlign file offsets: a missed
 * expert's piece spreads over the workers instead of one worker's
 * single-stream read (3 MB through dm-crypt: 4.2 ms as one read, 2.0 ms as
 * three). Each worker also waits on its upload, so 32 workers keep the
 * drive's queue full: a 4.5K-token prefill ran 4% faster than with 16, 48
 * were slower, and 2 MiB tasks slowed decode's misses. */
constexpr uint64_t kReadBytes = 1ull << 20;
/* A demand phase of at most kBurstBytes (seven 18 MiB experts) reads in
 * kBurstReadBytes tasks instead. As a burst's last commands finish the
 * drive has less and less queued, and with 1 MiB tasks that tail was a
 * quarter of one expert's read: 7.05 ms against 6.55 ms (the drive alone
 * needs 5.0-5.3 ms for 18 MiB at 3.4 GiB/s). 512 KiB is what one drive
 * command carries here, so a phase issues no more commands than with 1 MiB
 * tasks, which the kernel splits in two. Smaller tasks are faster still
 * (128 KiB: 5.8 ms) but multiply the commands, and the drive throttles
 * sooner the more commands it serves: 128 KiB tasks throttled a second
 * consecutive run's replies to a third of their read speed. The gain fades
 * with size (two experts 12.3 -> 11.7 ms, four none), so larger phases, the
 * seed and prefetch keep 1 MiB and its fewer uploads. */
constexpr uint64_t kBurstReadBytes = 512ull << 10;
constexpr uint64_t kBurstBytes = 128ull << 20;
constexpr uint64_t kDirectAlign = 4096;
constexpr uint32_t kReadWorkers = 32;

constexpr uint32_t kNoLayer = std::numeric_limits<uint32_t>::max();

/* A prediction window: the layer the next prepare handles (low 32 bits) and
 * the count of windows opened before it (high 32 bits). Its parity picks the
 * prefetch half its jobs write, so consecutive windows use different halves
 * whatever the layer count: where an odd number of layers wraps to layer 0,
 * layer parity would give the last layer and the first the same half. */
constexpr uint64_t window_of(uint64_t sequence, uint32_t layer) {
  return sequence << 32 | layer;
}
constexpr uint32_t window_layer(uint64_t window) {
  return static_cast<uint32_t>(window);
}
constexpr uint32_t window_half(uint64_t window) {
  return static_cast<uint32_t>(window >> 32) & 1;
}
/* The window after `window`, for `layer`. */
constexpr uint64_t window_next(uint64_t window, uint32_t layer) {
  return window_of((window >> 32) + 1, layer);
}
/* Matches no job: jobs target layers below kNoLayer. */
constexpr uint64_t kNoWindow = ~0ull;

struct ReadTask {
  platform::PlatformFile file;
  platform::PlatformFile direct;
  uint64_t offset;
  uint64_t bytes;
  uint8_t* destination;
  /* Prefetch bookkeeping of the owning job; null for demand reads. */
  std::atomic<uint64_t>* job_bytes = nullptr;
  std::atomic<bool>* job_failed = nullptr;
};

/* A background read job submitted between demand phases. Workers run its
 * tasks whenever no demand phase is active; the next prepare of the same
 * layer adopts the still-unrun tasks of the experts it routes into its
 * phase, any other prepare drops the job after the in-flight tasks drain.
 * Tasks are grouped per expert so adoption can skip unrouted experts:
 * waiting for a wrong prediction would cost the phase its whole read. */
struct PrefetchJob {
  std::vector<ReadTask> tasks;
  std::vector<uint32_t> task_begin;  // first task per expert
  std::vector<uint32_t> task_count;  // tasks per expert
  std::vector<uint32_t> row_of;      // compact stage row per expert
  std::vector<uint32_t> experts;     // experts the completed job stages
  std::atomic<uint64_t> bytes{0};
  std::atomic<bool> failed{false};
  uint32_t layer = 0;
  uint64_t window = 0;  // the prediction window it was built for
  /* A prefill-scale prediction; only a batch-scale prepare adopts it, so a
   * decode step never inherits a whole-prompt expert set. */
  bool wide = false;
  size_t taken = 0;  // tasks already handed to workers

  /* A decode batch's prediction (Policy::decode_prefetch_experts): most of it
   * is wrong and its layer follows within a few milliseconds, so it must
   * never hold back a demand read. Its tasks also run beside a demand phase
   * whose own tasks are all taken, at most `limit` in flight; the layer's
   * prepare settles it without waiting: routed experts join the phase,
   * wherever their reads are, and the others' queued tasks never run. The
   * pool's mutex guards the fields below. */
  bool coordinated = false;
  uint32_t limit = 0;
  std::vector<uint32_t> expert_of;  // expert per task
  std::vector<uint8_t> slot_of;     // compact index in `experts` per task
  std::vector<uint8_t> landed;      // per task
  std::vector<uint8_t> needed;      // per expert, once settled
  std::atomic<uint64_t> abandoned_mask{0};
  bool settled = false;
};

/* One positional read, retried when interrupted; 0 on failure or EOF. */
inline size_t read_at(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
                      uint64_t offset) {
  std::error_code ec;
  for (;;) {
    const size_t got =
        platform::ReadAt(file, offset, dst, static_cast<size_t>(bytes), ec);
    if (got || ec != std::errc::interrupted)
      return got;
  }
}

inline bool read_all(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
                     uint64_t offset) {
  while (bytes) {
    const size_t got = read_at(file, dst, bytes, offset);
    if (!got)
      return false;
    dst += got;
    offset += static_cast<uint64_t>(got);
    bytes -= static_cast<uint64_t>(got);
  }
  return true;
}

/* Direct reads need aligned buffers and ranges. The last read can end at an
 * unaligned EOF, provided it contains the entire requested tensor span. */
inline bool read_direct(platform::PlatformFile file, uint8_t* dst,
                        uint64_t bytes, uint64_t offset, uint64_t* skip) {
  if (!platform::FileValid(file))
    return false;
  const uint64_t aligned = offset / kDirectAlign * kDirectAlign;
  *skip = offset - aligned;
  const uint64_t need = *skip + bytes;
  const uint64_t length =
      (need + kDirectAlign - 1) / kDirectAlign * kDirectAlign;
  uint64_t done = 0;
  while (done < need) {
    const size_t got = read_at(file, dst + done, length - done, aligned + done);
    if (!got)
      return false;
    done += static_cast<uint64_t>(got);
    if (done < need && static_cast<uint64_t>(got) % kDirectAlign)
      return false;
  }
  return true;
}

/* The queue is sorted before dispatch. Workers read independent ranges into
 * their own pinned buffers and upload on their own streams, so the copies
 * overlap the legacy stream's kernels instead of queueing behind them; each
 * upload is awaited before its buffer is reused. Demand phases always
 * preempt the background prefetch sweep, which resumes between phases. No
 * work outlives Execute, so stage buffers and shard descriptors stay
 * valid. */
class ReadPool {
public:
  ReadPool(const std::array<uint8_t*, kReadWorkers>& buffers, int device)
      : buffers_(buffers), device_(device) {
    bool streams_ok = true;
    for (uint32_t i = 0; i < kReadWorkers && streams_ok; ++i)
      streams_ok = hipStreamCreateWithFlags(
                       &streams_[i], hipStreamNonBlocking) == hipSuccess &&
                   hipEventCreateWithFlags(&events_[i],
                                           hipEventDisableTiming) == hipSuccess;
    if (!streams_ok) {
      ReleaseResources();
      throw std::runtime_error("expert read pool streams");
    }
    try {
      for (uint32_t i = 0; i < kReadWorkers; ++i)
        threads_.emplace_back([this, i] { Work(i); });
    } catch (...) {
      Stop();
      throw;
    }
  }
  ~ReadPool() {
    Stop();
    ReleaseResources();
  }

  /* Runs one demand phase for `layer`: resolves any background job (adopting
   * a same-layer, healthy job whose reads the batch will consume, parking a
   * next-layer job for after the phase, dropping anything overtaken), lets
   * `build` assemble the task list around the adopted job, then keeps the
   * workers on it while the caller's overlap callback runs. `adopt_wide`
   * gates prefill-scale jobs, which a small batch must drop instead of
   * reading a whole prompt's experts. */
  /* Resolves the background job before a demand phase of `layer` is
   * planned: quiesces its tasks and adopts a healthy same-layer job (a wide
   * one only when adopt_wide), parks a next-layer job to resume after the
   * phase, and drops anything overtaken. Callers need the adopted job's row
   * assignment to build the weight table, which is why this is separate
   * from RunPhase. A job submitted between Resolve and RunPhase runs as
   * background after the phase and is simply double-read if it targeted
   * this layer — harmless, and rarer than the prediction it loses. Jobs are
   * matched by prediction window: `window` is the phase's own (kNoWindow
   * when nothing may be adopted), `next` the one its prepare opened. */
  std::shared_ptr<PrefetchJob> Resolve(uint64_t window, uint64_t next,
                                       bool adopt_wide,
                                       const std::vector<uint8_t>& needed,
                                       uint64_t* dropped_bytes) {
    std::unique_lock lock(mutex_);
    // One thread stops the background job at a time: a submission that is
    // replacing it finishes first. Two waiters would race on pf_idle_: if the
    // submission woke first it restarted the workers with pf_stop_ cleared,
    // so they never signalled this wait again (a hang); if this wait woke
    // first it reset pf_, which the submission then dereferenced.
    pf_idle_.wait(lock, [this] { return !resolving_; });
    if (!pf_run_)
      return nullptr;
    std::shared_ptr<PrefetchJob> job;
    if (pf_->coordinated) {
      if (pf_->window == next)
        return nullptr;
      job = pf_;
      const bool adopt = job->window == window && !job->failed.load();
      Settle(adopt ? &needed : nullptr);
      return adopt ? job : nullptr;
    }
    pf_stop_ = true;
    resolving_ = true;
    pf_idle_.wait(lock, [this] { return pf_inflight_ == 0; });
    pf_run_ = false;
    pf_stop_ = false;
    resolving_ = false;
    pf_->taken = pf_next_;
    if (pf_->window == window && !pf_->failed.load() &&
        (adopt_wide || !pf_->wide))
      job = pf_;  // its un-run, routed tasks join the phase
    else if (pf_->window == next && !pf_->failed.load())
      parked_ = pf_;  // the next window's half is free; resume after
    else
      *dropped_bytes += pf_->bytes.load();
    pf_.reset();
    pf_next_ = 0;
    return job;
  }

  /* Drops a coordinated job the prepare of a layer without misses overtook;
   * false when other background work needs a Resolve and a phase. */
  bool DropCoordinated(uint64_t next) {
    std::lock_guard lock(mutex_);
    if (resolving_ || pending_ || parked_ || pf_inflight_ ||
        (pf_run_ && !pf_->coordinated && pf_next_ < pf_->tasks.size()))
      return false;
    if (pf_run_ && pf_->coordinated && pf_->window != next)
      Settle(nullptr);
    return true;
  }

  bool RunPhase(uint64_t next, const std::vector<ReadTask>& tasks,
                bool (*overlap)(void*, const Overlap*), void* overlap_context,
                const Overlap& info) {
    /* A phase runs once per layer of every pass and decode step, so it wakes
     * only as many workers as it has tasks: waking all 32 for a few reads
     * queued them on the mutex ahead of the thread that launches the model's
     * kernels, and cost a 400-row UD-IQ2_XXS prompt pass after a 12K-token
     * prompt 5% against 16 workers (now level). It ends once its tasks
     * finished and no prefetch task is in flight: a worker busy with one
     * joins the phase when that task ends. */
    {
      std::lock_guard lock(mutex_);
      demand_ = &tasks;
      demand_next_ = 0;
      demand_done_ = 0;
      demand_inflight_ = {};
      demand_dual_ = false;
      if (platform::FileValid(dispatch_tail_) && tasks.size() > 1) {
        demand_queue_[0].clear();
        demand_queue_[1].clear();
        for (size_t i = 0; i < tasks.size(); ++i)
          demand_queue_[tasks[i].file == dispatch_tail_].push_back(i);
        if (!demand_queue_[0].empty() && !demand_queue_[1].empty()) {
          demand_head_ = {0, 0};
          demand_dual_ = true;
        }
      }
      phase_failed_.store(false);
      ++wake_;
    }
    for (size_t i = 0, n = std::min(tasks.size(), threads_.size()); i < n; ++i)
      start_.notify_one();
    const bool overlap_ok = !overlap || overlap(overlap_context, &info);
    bool should_wake = false;
    {
      const auto wait_start = std::chrono::steady_clock::now();
      std::unique_lock lock(mutex_);
      done_.wait(lock, [this] { return PhaseDone(); });
      last_wait_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - wait_start)
                          .count();
      demand_ = nullptr;
      demand_dual_ = false;
      /* After the phase: a job submitted mid-phase runs next; otherwise the
       * parked next-window job resumes. Both target `next`; anything else
       * was overtaken by events and is not queued in the first place. */
      std::shared_ptr<PrefetchJob> resume;
      if (pending_ && pending_->window == next)
        resume = std::move(pending_);
      else if (parked_ && parked_->window == next)
        resume = std::move(parked_);
      pending_.reset();
      parked_.reset();
      if (resume) {
        if (pf_run_ && pf_->coordinated)
          Settle(nullptr);
        pf_ = std::move(resume);
        pf_next_ = pf_->taken;  // a parked job resumes where it stopped
        pf_run_ = true;
        ++wake_;
      }
      should_wake =
          resume != nullptr || (pf_run_ && pf_ && pf_next_ < pf_->tasks.size());
    }
    /* Also wakes the workers the phase left asleep, whose older wake count
     * lets them join the resumed job: without them a cold 1500-token prompt
     * prefetched less and ran 12% slower. */
    if (should_wake)
      start_.notify_all();
    return overlap_ok && !phase_failed_.load();
  }

  /* Under mutex_ during a phase: its tasks finished, and no prefetch task
   * runs, except a coordinated job's that the phase does not need. */
  bool PhaseDone() const {
    return demand_done_ == demand_->size() && pf_inflight_ == 0 &&
           adopted_inflight_ == 0;
  }

  /* Time the last phase blocked on its reads after the overlapped work. */
  uint64_t last_wait_ns() const { return last_wait_ns_; }

  /* `expected` is the prediction window of the next prepare. Checked under
   * the lock a prepare's Resolve takes after advancing it, so a job that an
   * evaluation overtook while it was built never starts: its half may hold
   * the rows the current layer's kernels are reading. */
  bool SubmitPrefetch(std::shared_ptr<PrefetchJob> job,
                      const std::atomic<uint64_t>& expected) {
    std::unique_lock lock(mutex_);
    // A submission racing a phase's job resolution is simply dropped: the
    // prediction is best effort, and adopting half-resolved state is unsound.
    if (stopping_ || resolving_ || !job || job->tasks.empty() ||
        job->window != expected.load(std::memory_order_acquire))
      return false;
    // Dropped reads may still write rows of the job's half.
    if (abandoned_[window_half(job->window)])
      return false;
    if (pf_run_ && pf_->coordinated)
      Settle(nullptr);
    if (job->coordinated && !pf_run_) {
      const size_t wake = std::min<size_t>(job->limit, job->tasks.size());
      pf_ = std::move(job);
      pf_next_ = 0;
      pf_run_ = true;
      ++wake_;
      lock.unlock();
      for (size_t i = 0; i < wake; ++i)
        start_.notify_one();
      return true;
    }
    if (job->coordinated)
      return false;
    if (demand_) {
      // Submitted mid-phase: run right after it, replacing any queued job
      // (a queued job has not run, so nothing is wasted).
      pending_ = std::move(job);
      return true;
    }
    if (pf_run_) {
      pf_stop_ = true;
      resolving_ = true;
      pf_idle_.wait(lock, [this] { return pf_inflight_ == 0; });
      pf_stop_ = false;
      resolving_ = false;
      orphaned_.fetch_add(pf_->bytes.load());
    }
    pf_ = std::move(job);
    pf_next_ = 0;
    pf_run_ = true;
    ++wake_;
    start_.notify_all();
    pf_idle_.notify_all();  // a Resolve may wait for this replacement
    return true;
  }

  /* Stops and drops the background job, queued or running, so the caller
   * may move slots while no phase runs (Store::Release); prefetch is best
   * effort. Its bytes count as displaced (TakeOrphaned). No submission may
   * race it. */
  void Cancel() {
    std::unique_lock lock(mutex_);
    pf_idle_.wait(lock, [this] { return !resolving_; });
    if (pf_run_ && pf_->coordinated)
      Settle(nullptr);
    if (pf_run_) {
      pf_stop_ = true;
      resolving_ = true;
      pf_idle_.wait(lock, [this] { return pf_inflight_ == 0; });
      pf_run_ = false;
      pf_stop_ = false;
      resolving_ = false;
    }
    for (const auto* job : {&pf_, &pending_, &parked_})
      if (*job)
        orphaned_.fetch_add((*job)->bytes.load());
    pf_.reset();
    pending_.reset();
    parked_.reset();
    pf_next_ = 0;
    pf_idle_.notify_all();
    pf_idle_.wait(lock, [this] { return coordinated_inflight_ == 0; });
  }

  /* Bytes of jobs displaced before any phase consumed them; the store folds
   * them into its statistics from its own thread. */
  uint64_t TakeOrphaned() { return orphaned_.exchange(0); }

  /* Per-drive read accounting: drive 0 holds the model files, drive 1 the
   * expert-tails file. busy_ns is the time with at least one of the drive's
   * reads in flight, depth_ns the integral of reads in flight over time. */
  struct DriveStats {
    uint64_t bytes = 0, reads = 0, busy_ns = 0, depth_ns = 0;
  };
  void SetTailFile(platform::PlatformFile file) {
    {
      std::lock_guard lock(mutex_);
      dispatch_tail_ = file;
    }
    std::lock_guard lock(drive_mutex_);
    tail_file_ = file;
  }
  std::array<DriveStats, 2> TakeDriveStats() {
    std::lock_guard lock(drive_mutex_);
    AdvanceDrives(std::chrono::steady_clock::now());
    std::array<DriveStats, 2> out = drive_stats_;
    drive_stats_ = {};
    return out;
  }

  /* Idle for the caller's fast path: no phase is running and no prefetch
   * task is queued or in flight. A job whose tasks all completed still
   * waits for the next phase to resolve it. */
  bool Idle() {
    std::lock_guard lock(mutex_);
    return !demand_ && !pending_ && pf_inflight_ == 0 &&
           coordinated_inflight_ == 0 &&
           (!pf_run_ || pf_next_ >= pf_->tasks.size());
  }

  uint64_t direct_reads() const { return direct_reads_.load(); }
  uint64_t buffered_reads() const { return buffered_reads_.load(); }

private:
  /* Under mutex_: ends the running coordinated job without waiting for its
   * reads. Tasks in flight for experts in `needed` hold the coming phase;
   * the rest are abandoned, and their half takes no job until they land. */
  void Settle(const std::vector<uint8_t>* needed) {
    PrefetchJob& job = *pf_;
    job.settled = true;
    if (needed)
      job.needed = *needed;
    else
      job.needed.assign(job.task_count.size(), 0);
    uint64_t mask = 0;
    for (size_t s = 0; s < job.experts.size() && s < 64; ++s)
      if (!job.needed[job.experts[s]])
        mask |= uint64_t{1} << s;
    job.abandoned_mask.store(mask, std::memory_order_release);
    job.taken = pf_next_;
    for (size_t i = 0; i < job.taken; ++i) {
      const bool need = job.needed[job.expert_of[i]];
      if (!job.landed[i])
        ++(need ? adopted_inflight_ : abandoned_[window_half(job.window)]);
      else
        (need ? job.bytes : orphaned_).fetch_add(job.tasks[i].bytes);
    }
    pf_.reset();
    pf_next_ = 0;
    pf_run_ = false;
  }

  /* Under mutex_: a coordinated job's task `i` ended. */
  void Land(PrefetchJob& job, size_t i, bool ok) {
    --coordinated_inflight_;
    job.landed[i] = 1;
    const bool need = !job.settled || job.needed[job.expert_of[i]];
    if (!ok && need)
      job.failed.store(true);
    if (job.settled) {
      --(need ? adopted_inflight_ : abandoned_[window_half(job.window)]);
      (need ? job.bytes : orphaned_).fetch_add(job.tasks[i].bytes);
      if (demand_ && PhaseDone())
        done_.notify_one();
    }
    if (coordinated_inflight_ == 0)
      pf_idle_.notify_all();
  }

  void ReleaseResources() {
    for (uint32_t i = 0; i < kReadWorkers; ++i) {
      if (events_[i])
        (void)hipEventDestroy(events_[i]);
      if (streams_[i])
        (void)hipStreamDestroy(streams_[i]);
      events_[i] = nullptr;
      streams_[i] = nullptr;
    }
  }
  void Stop() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    start_.notify_all();
    for (std::thread& thread : threads_)
      if (thread.joinable())
        thread.join();
  }

  bool RunTask(const ReadTask& task, uint32_t index,
               const std::atomic<uint64_t>* skip_mask = nullptr,
               uint64_t skip_bit = 0) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(buffers_[index]);
    auto* buffer = reinterpret_cast<uint8_t*>((raw + kDirectAlign - 1) /
                                              kDirectAlign * kDirectAlign);
    uint64_t skip = 0;
    const int drive = DriveBegin(task.file);
    const bool direct =
        read_direct(task.direct, buffer, task.bytes, task.offset, &skip);
    if (direct)
      ++direct_reads_;
    else {
      skip = 0;
      ++buffered_reads_;
    }
    if (!direct && !read_all(task.file, buffer, task.bytes, task.offset)) {
      DriveEnd(drive, 0);
      return false;
    }
    DriveEnd(drive, task.bytes);
    if (skip_mask && (skip_mask->load(std::memory_order_acquire) & skip_bit))
      return true;
    {
      // Device work of this thread's own: a remap barrier elsewhere waits
      // for it and holds the next upload back (RemapBarrier).
      const mem::DeviceWorkScope device_work;
      if (hipMemcpyAsync(task.destination, buffer + skip, task.bytes,
                         hipMemcpyHostToDevice,
                         streams_[index]) != hipSuccess ||
          hipEventRecord(events_[index], streams_[index]) != hipSuccess ||
          hipEventSynchronize(events_[index]) != hipSuccess)
        return false;
    }
    if (task.job_bytes)
      task.job_bytes->fetch_add(task.bytes);
    return true;
  }

  void Work(uint32_t index) {
    const bool device_ok = hipSetDevice(device_) == hipSuccess;
    uint64_t seen = 0;
    for (;;) {
      std::unique_lock lock(mutex_);
      start_.wait(lock, [&] { return stopping_ || wake_ != seen; });
      if (stopping_)
        return;
      seen = wake_;
      lock.unlock();
      for (;;) {
        const ReadTask* task = nullptr;
        bool demand = false;
        int demand_drive = -1;
        std::shared_ptr<PrefetchJob> coordinated;
        size_t coordinated_task = 0;
        {
          std::lock_guard lock(mutex_);
          if (stopping_)
            return;
          if (demand_ && demand_next_ < demand_->size()) {
            if (demand_dual_) {
              const bool has0 = demand_head_[0] < demand_queue_[0].size();
              const bool has1 = demand_head_[1] < demand_queue_[1].size();
              const int d = (has0 && (!has1 || demand_inflight_[0] <=
                                                   demand_inflight_[1]))
                                ? 0
                                : 1;
              task = &(*demand_)[demand_queue_[d][demand_head_[d]++]];
              ++demand_inflight_[d];
              demand_drive = d;
            } else {
              task = &(*demand_)[demand_next_];
            }
            ++demand_next_;
            demand = true;
          } else if (pf_run_ && pf_->coordinated &&
                     pf_next_ < pf_->tasks.size() &&
                     coordinated_inflight_ < pf_->limit) {
            coordinated = pf_;
            coordinated_task = pf_next_++;
            task = &coordinated->tasks[coordinated_task];
            ++coordinated_inflight_;
          } else if (demand_) {
            /* Leave the phase once: a worker that joined it from a
             * prefetch task still holds an older wake count and would
             * otherwise wake for this phase again. */
            seen = wake_;
            break;
          } else if (pf_run_ && !pf_->coordinated && !pf_stop_ &&
                     pf_next_ < pf_->tasks.size()) {
            task = &pf_->tasks[pf_next_++];
            demand = false;
            ++pf_inflight_;
          } else {
            break;
          }
        }
        const std::atomic<uint64_t>* skip_mask = nullptr;
        uint64_t skip_bit = 0;
        if (coordinated && coordinated_task < coordinated->slot_of.size() &&
            coordinated->slot_of[coordinated_task] < 64) {
          skip_mask = &coordinated->abandoned_mask;
          skip_bit = uint64_t{1} << coordinated->slot_of[coordinated_task];
        }
        const bool ok = device_ok && RunTask(*task, index, skip_mask, skip_bit);
        std::lock_guard lock(mutex_);
        if (demand) {
          // Adopted prefetch tails carry job pointers but belong to the
          // phase, so their failure ends the evaluation like a demand read.
          if (!ok)
            phase_failed_.store(true);
          if (demand_drive >= 0)
            --demand_inflight_[demand_drive];
          ++demand_done_;
          if (PhaseDone())
            done_.notify_one();
        } else if (coordinated) {
          Land(*coordinated, coordinated_task, ok);
        } else {
          --pf_inflight_;
          if (!ok && task->job_failed)
            task->job_failed->store(true);
          if (demand_ && PhaseDone())
            done_.notify_one();
          if (pf_stop_ && pf_inflight_ == 0)
            pf_idle_.notify_all();
        }
      }
    }
  }

  std::array<uint8_t*, kReadWorkers> buffers_;
  int device_;
  std::vector<std::thread> threads_;
  std::array<hipStream_t, kReadWorkers> streams_{};
  std::array<hipEvent_t, kReadWorkers> events_{};
  std::mutex mutex_;
  std::condition_variable start_, done_, pf_idle_;
  const std::vector<ReadTask>* demand_ = nullptr;
  size_t demand_next_ = 0;
  size_t demand_done_ = 0;  // the phase's tasks finished
  platform::PlatformFile dispatch_tail_ = platform::kInvalidFile;
  std::array<std::vector<size_t>, 2> demand_queue_;
  std::array<size_t, 2> demand_head_{};
  std::array<uint32_t, 2> demand_inflight_{};
  bool demand_dual_ = false;
  std::atomic<bool> phase_failed_{false};
  std::shared_ptr<PrefetchJob> pf_, pending_, parked_;
  bool pf_run_ = false, pf_stop_ = false, resolving_ = false;
  size_t pf_next_ = 0;
  uint32_t pf_inflight_ = 0;
  /* Coordinated tasks in flight: all of them, those the current phase needs,
   * and the abandoned ones of each prefetch half. */
  uint32_t coordinated_inflight_ = 0, adopted_inflight_ = 0;
  std::array<uint32_t, 2> abandoned_{};
  uint64_t last_wait_ns_ = 0;
  uint64_t wake_ = 0;
  bool stopping_ = false;
  std::atomic<uint64_t> direct_reads_{0}, buffered_reads_{0};
  std::atomic<uint64_t> orphaned_{0};
  std::mutex drive_mutex_;
  platform::PlatformFile tail_file_ = platform::kInvalidFile;
  std::array<DriveStats, 2> drive_stats_{};
  std::array<uint32_t, 2> drive_inflight_{};
  std::chrono::steady_clock::time_point drive_last_ =
      std::chrono::steady_clock::now();

  void AdvanceDrives(std::chrono::steady_clock::time_point now) {
    const auto dt = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - drive_last_)
            .count());
    for (size_t d = 0; d < drive_stats_.size(); ++d)
      if (drive_inflight_[d]) {
        drive_stats_[d].busy_ns += dt;
        drive_stats_[d].depth_ns += dt * drive_inflight_[d];
      }
    drive_last_ = now;
  }
  int DriveBegin(platform::PlatformFile file) {
    std::lock_guard lock(drive_mutex_);
    AdvanceDrives(std::chrono::steady_clock::now());
    const int drive = platform::FileValid(tail_file_) && file == tail_file_;
    ++drive_inflight_[drive];
    return drive;
  }
  void DriveEnd(int drive, uint64_t bytes) {
    std::lock_guard lock(drive_mutex_);
    AdvanceDrives(std::chrono::steady_clock::now());
    --drive_inflight_[drive];
    drive_stats_[drive].bytes += bytes;
    ++drive_stats_[drive].reads;
  }
};

}  // namespace gufo::expert_stream

#endif  // GUFO_RUNTIME_HIP_EXPERT_STREAM_READ_POOL_HPP_
