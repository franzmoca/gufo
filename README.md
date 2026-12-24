# Gufo: The ***Open Source*** AMD Ryzen AI engine

<p align="center">
  <img src="assets/gufo-logo.jpg" alt="Gufo logo" width="180">
</p>

<p align="center">
  <a href="https://github.com/gufo-org/gufo/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/gufo-org/gufo?label=release&amp;logo=github&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="https://gufo.blog/docs"><img alt="Documentation" src="https://img.shields.io/badge/docs-gufo.blog-2f5d3a?logo=readthedocs&amp;logoColor=white&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="docs/extension-api.md#versions"><img alt="Extension API series" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fgufo-org%2Fgufo%2Fmain%2Finclude%2Fgufo%2Fext%2Fapi-series.json&amp;query=%24.minor&amp;prefix=0.&amp;label=extension%20API&amp;logo=cplusplus&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/github/license/gufo-org/gufo?logo=opensourceinitiative&amp;logoColor=white&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
</p>

<p align="center">
  <a href="https://gufo.blog/blog"><img alt="Blog" src="https://img.shields.io/badge/blog-gufo.blog-2f5d3a?logo=rss&amp;logoColor=white&amp;style=flat&amp;labelColor=141714"></a>
  <a href="https://huggingface.co/gufo-org"><img alt="Hugging Face" src="https://img.shields.io/badge/hugging%20face-gufo--org-2f5d3a?logo=huggingface&amp;style=flat&amp;labelColor=141714"></a>
  <a href="https://x.com/gufoengine"><img alt="Follow on X" src="https://img.shields.io/badge/follow-%40gufoengine-2f5d3a?logo=x&amp;logoColor=white&amp;style=flat&amp;labelColor=141714"></a>
</p>

Gufo is an open-source inference engine for AMD Ryzen AI machines with
unified memory: Strix Halo, Gorgon Halo, Strix Point and Gorgon Point, from
32 GiB to 192 GiB. It serves language and vision, embedding, reranking, speech
recognition, speech synthesis, image, video and music models over
OpenAI-compatible APIs, from a single binary with kernels tuned
for RDNA 3.5. It runs on Linux, where releases are built and tested, and
natively on Windows.

Gufo supports at most two models per slot of each class, the best that fit,
and checks each one against the original before optimizing it. Its cache is built for coding agents that
resend long conversations, and extensions let you bring your own model. Large
models can also run across [two machines](docs/two-machines/README.md) joined by USB4.

## Experimental branch: `perf/ds41-streaming-ports` (Multi-Drive Streamed DeepSeek V4.1 Flash)

This fork branch adds **N-drive packed-stripe expert streaming** (up to 8 NVMe/USB4 drives) on top of upstream `gufo-org/gufo` for large streamed MoE builds such as `DeepSeek-V4.1-Flash-1214` `UD-Q4_K_XL` (keeping full weight quality without dense requantization):

- **Hotness-sorted `GUFOETL1` v2 stripes (`*.expert-stripe.0..N-1`):** packs every expert's `gate`, `up`, and `down` projections into contiguous, 4 KiB-aligned, hotness-ordered stripe files across N drives (with automatic fallback to `.expert-heads`/`.expert-tails`).
- **Per-drive `io_uring` bulk sweeps:** single-submitter `io_uring` reader + decoupled batched H2D copy thread per drive (plain host-memory arena, per-drive queue depth), reaching **96.4% of raw 3-drive `fio` bandwidth** (`16.74 / 17.36 GB/s`).
- **Weighted multi-drive decode & direct-to-slot reads:** dispatches burst decode reads proportional to each drive's share (`inflight / weight`), keeps all stripe drives awake on a 10 ms 4 KiB keepalive, and reads admitted striped misses directly into cache slots (skipping Stream 0 D2D staging copies).

### Measured results (`gfx1151` Strix Halo 128 GiB, `UD-Q4_K_XL`, DSpark greedy)

| Setup (identical greedy hashes throughout) | Startup `seed` read (~102.5 GiB) | Cold ~15K prefill | `12×256` short prompts | `12×256` decode |
| --- | ---: | ---: | ---: | ---: |
| 2-drive v1 (`p1`, 990 PRO + KIOXIA) | `12.6 s` | `21.7–22.0 s` (`652 tok/s`) | `2,540 ms` | `17.00 tok/s` |
| 2-drive v2 + `io_uring` | `8.6 s` | `21.2 s` (`713 tok/s`) | `2,295 ms` | `17.23 tok/s` |
| 3-drive v2 (`47/39/14`, + USB4 NVMe, direct-to-slot) | `6.8–7.3 s` | `20.2–21.0 s` (`734–756 tok/s`) | `2,031 ms` | `18.67–18.70 tok/s` |
| **4-drive v2 (`39/31/15/15`, + second USB4 NVMe)** | **`6.1 s`** | not measured | **`1,551 ms`** | **`20.42–20.44 tok/s`** |

The rows come from different builds of this branch. On one build, with two runs per setup and matching replies:

| Setup (same build) | `12×256` short prompts | `12×256` decode | Coding-agent replay decode (14 requests) |
| --- | ---: | ---: | ---: |
| 3 drives (`47/39/14`) | `1,831 ms` | `18.76 tok/s` | `23.75 tok/s` |
| 4 drives (`41/34/12.5/12.5`) | `1,626 ms` | `19.66 tok/s` | `24.92 tok/s` |
| 4 drives (`39/31/15/15`) | `1,551 ms` | `20.43 tok/s` | `25.75 tok/s` |

The four drives are a Samsung 990 PRO and a KIOXIA (internal), and a Micron 2400 and a Samsung 970 EVO Plus on separate USB4 controllers. In the second table, the 3-drive setup uses the 970 EVO Plus as its third drive; in the first, the Micron. The `41/34/12.5/12.5` split was measured again beside `39/31/15/15`: `19.52` and `25.01 tok/s`.

See [docs/internal/models/deepseek-v4.1-flash/EXPERIMENTS.md](docs/internal/models/deepseek-v4.1-flash/EXPERIMENTS.md) for the full experiment log.

### Quickstart for trying this branch

1. **Build `gufo`:**
   ```sh
   nix develop -c cmake --preset release
   nix develop -c cmake --build --preset release --target gufo --parallel 8
   ```
2. **Pack N-drive v2 stripes** (choose `--weights` proportional to each drive's sustained `fio --direct=1` speed; use `--rank-inc` with `src/models/deepseek41flash/runtime/expert_rank.inc` or a `DS41_EXPERT_HISTOGRAM_V1` file):
   ```sh
   nix develop -c python3 -u tools/models/deepseek41flash/pack_expert_tails.py \
     --model /path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
     --stripe-out /mnt/nvme0/ds41.expert-stripe.0 \
     --stripe-out /mnt/nvme1/ds41.expert-stripe.1 \
     --stripe-out /mnt/usb4/ds41.expert-stripe.2 \
     --weights 47,39,14 \
     --rank-inc src/models/deepseek41flash/runtime/expert_rank.inc \
     --verify 200
   ```
   *(You can also pass explicit `--stripe PATH:START:END` ranges. On btrfs, `pack_expert_tails.py` automatically marks new stripe files `+C` NOCOW for `O_DIRECT`. On XFS/ext4, mount stripe drives with `noatime,discard`. For USB4 enclosures, prefer **TLC** NVMe drives; if using a QLC drive, keep its stripe small enough to stay in pSLC.)*
3. **Symlink the stripes beside shard 1** (and optionally place a matching `DS41_EXPERT_HISTOGRAM_V1` file at `MODEL-00001-of-NNNNN.gguf.expert-histogram`):
   ```sh
   M=/path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf
   ln -sfn /mnt/nvme0/ds41.expert-stripe.0 "${M}.expert-stripe.0"
   ln -sfn /mnt/nvme1/ds41.expert-stripe.1 "${M}.expert-stripe.1"
   ln -sfn /mnt/usb4/ds41.expert-stripe.2  "${M}.expert-stripe.2"
   ```
4. **Serve with `--stream-experts`** — Gufo auto-discovers `*.expert-stripe.0..N-1` on startup and logs per-drive throughput:
   ```sh
   ./build/release/gufo serve --host 127.0.0.1 --port 8080 --sessions 1 \
     llm --model "$M" --context 32768 --stream-experts \
     --speculative dspark --dspark-model /path/to/DSpark-draft.gguf
   ```

## Choose a model

<p align="center">
  <img src="docs/figures/model-classes.svg" alt="Gufo runs on five AMD machines with 32 to 192 GiB of memory; its models fall into classes, each class has slots of at most two models, and the class decides what one machine can run at once." width="760">
</p>

<p align="center"><em>The machine sets the memory; the class sets what fits in it.</em></p>

A model's **class** is its size and architecture: dense models read every
weight for every token, mixtures of experts (MoE) only a few billion. The class
decides its speed and how much memory it leaves for other models, such as a
**companion** that adds voice or search to a text model. Each class has slots
of at most two models: one for a text class, one per task for companions
(embedding, reranking, speech to text, text to speech, and decision, which is
in progress) and studio models
(image, video, music, and 3D, which is in progress).

[Models](docs/models/README.md#choose-a-model) defines each class and what fits
beside it; the table below gives each model's peak memory.

## Models

<!-- BEGIN GENERATED README MODELS -->
| Model | Class | Memory | What it does | Weights license |
| --- | --- | ---: | --- | --- |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1-flash.md) | Frontier | 123 GiB | Text and images, experts streamed from SSD | MIT |
| [Qwen3.8 Flash-Next](docs/models/qwen3.8-flash-next.md) | Large MoE | 91-96 GiB | Text and images | [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) |
| [NemoChonk Nano 95B-A7B](docs/models/nemochonk-nano.md) | Large MoE | 61-70 GiB | Text and images | [Mistral 5 Ecosystem Open Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md); model-as-a-service providers and companies over $1B in revenue need a separate license |
| [Qwen3.8 27B](docs/models/qwen3.8-27b.md) | Medium dense | 35-38 GiB | Text and images | Apache 2.0 |
| [Qwen4 35B-A3B](docs/models/qwen4-35b-a3b.md) | Medium MoE | 35-39 GiB | Text and images | Apache 2.0 |
| [Inkling 2 Mini](docs/models/inkling-2-mini.md) | Medium MoE | 32-34 GiB | Text and images | Apache 2.0 |
| [EmbeddingGemma 2](docs/models/embeddinggemma-2.md) | Embedding | 1.1 GiB | Embeddings for text, images, audio and video | Apache 2.0 |
| [Qwen3-Reranker 0.6B](docs/models/qwen3-reranker-0.6b.md) | Reranking | 3.0 GiB | Reranking search results | Apache 2.0 |
| [Qwen3-ASR 1.7B](docs/models/qwen3-asr.md) | Speech to text | 5.1 GiB | Speech to text | Apache 2.0 |
| [Qwen3-TTS 1.7B](docs/models/qwen3-tts.md) | Text to speech | 6.5 GiB | Text to speech and voice cloning | Apache 2.0 |
| Work in progress | Decision | | Typed answers about text and media | |
| [Qwen-Image-2.1](docs/models/qwen-image-2.1.md) | Image | 30-35 GiB | Image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), non-commercial |
| [Qwen-Image-2.1-Turbo](docs/models/qwen-image-2.1.md#qwen-image-21-turbo) | Image | 30-35 GiB | Eight-step image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE), non-commercial |
| [MiniMax H3](docs/models/minimax-h3.md) | Video | Not measured | Video with sound | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |
| [YuE2 3B](docs/models/yue2.md) | Music | Not measured | Songs from a style and lyrics | CC BY-NC 4.0, non-commercial |
| Work in progress | 3D | | 3D objects from text or images | |
<!-- END GENERATED README MODELS -->

Each model page lists the files to download, the modes and the measured speed.
Gufo's own code is MIT; the weights keep their publishers' terms.

Extensions add more models without changing Gufo. With `gufo` set up as in the
[quickstart](#quickstart), install a reviewed one from the
[extension registry](https://github.com/gufo-org/gufo-extension):

```sh
gufo extension install lfm3
```

[Extensions](docs/extensions.md) explains what that runs and how to trust it;
the [catalogue](https://gufo.blog/extensions) lists the official and community
extensions.

Gufo also runs [Loom packages](docs/models/loom.md): every
[loom-fun](https://huggingface.co/loom-fun) text package, on AMD's Loom
kernels, served through the same APIs. Each package keeps its own model's
license.

## Quickstart

This is the short form of the [quickstart](docs/quickstart.md): it runs Gufo in
its container and serves Qwen4 35B-A3B, which needs about 40 GiB of free memory.

Define `gufo` to run in the container, with the GPU and a writable models folder:

```sh
mkdir -p models
gufo() {
  podman run --rm -it --network host \
    --userns=keep-id:uid=1000,gid=1000 --group-add keep-groups \
    --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
    --ulimit memlock=-1 \
    -e GUFO_MODELS_DIR=/models -v ./models:/models \
    -v gufo-extensions:/home/gufo/.local/share/gufo/extensions \
    ghcr.io/gufo-org/toolboxes/gufo-runtime:latest gufo "$@"
}
```

Serve the model. The first start downloads it with its DFlash2 draft model and
image projector, about 37 GB, and checks every file:

```sh
gufo serve llm --model qwen4-35b-a3b-q4 --served-model-name qwen
```

Then ask it something from another terminal:

```sh
curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "Say something"}]}'
```

Any OpenAI client works with the base URL `http://localhost:8080/v1`: Open
WebUI, the OpenAI SDKs, Codex and other agents. With less than 64 GiB of
memory, pick a model that fits from [models](docs/models/README.md#memory). If
the GPU isn't found, run `gufo diagnose` and see
[troubleshooting](docs/troubleshooting.md#the-gpu-isnt-found). For the Debian
or Arch Linux package, Nix, a source build or Windows, see
[install](docs/install/README.md).

## Documentation

The documentation is on [gufo.blog/docs](https://gufo.blog/docs), one version
per release, and in [`docs/`](docs/README.md) for the development version.

- **Get started:** [install](docs/install/README.md), [models](docs/models/README.md),
  [command line](docs/cli/README.md), [server API](docs/server/README.md).
- **Run it well:** [cache](docs/cache.md),
  [troubleshooting](docs/troubleshooting.md), [benchmarks](docs/benchmarks.md),
  [versions](docs/versions.md).
- **Extend it:** [extensions](docs/extensions.md),
  [writing an extension](docs/writing-extensions.md),
  [extension API](docs/extension-api.md).

The [changelog](CHANGELOG.md) and [releases](https://github.com/gufo-org/gufo/releases)
list what changed.

## Principles

- **Unified memory.** Every kernel is written for AMD's unified-memory APUs and
  tuned on Strix Halo. The memory decides which classes fit; two machines
  together serve what one can't hold.
- **The best models per slot.** Each slot of a class holds at most two models.
  Fewer models means less code to maintain and more time to optimize and test
  each one. Each model keeps its own kernels, so a change to one can't break
  another.
- **Quality before speed.** Every model has a quality report that compares it
  with an independent reference; an optimization that changes the output isn't
  one.
- **Real workloads.** Concurrent requests, cancellation and long conversations
  are first-class, not afterthoughts.
- **Small production footprint.** Few runtime dependencies; development and
  reference tools stay out of the package.

## Contributing

Contributions are welcome: Gufo needs the Ryzen AI community to keep
improving. [CONTRIBUTING.md](CONTRIBUTING.md) explains what belongs in Gufo
and what belongs in an extension. To add a model without changing Gufo,
[write an extension](docs/writing-extensions.md).

## License

Gufo's original code is [MIT licensed](LICENSE). Its design builds on other
open-source engines, listed in [reference projects](docs/reference-projects.md). Adapted code and dependencies
keep their own notices in [NOTICE](NOTICE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`, installed
under `share/licenses/gufo`. Model weights aren't bundled and keep their
publishers' terms.
