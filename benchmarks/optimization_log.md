# Optimization log

## P01 - Batch CUDA projections during prefill

- Bottleneck and hypothesis. One-token projection launches repeatedly read
  weight matrices during prefill. Reusing each matrix across up to 128 prompt
  tokens should reduce TTFT with no greedy output changes.
- Change. `cuda/qwen_gpu.cpp`, `cuda/qwen_gpu.hpp`,
  `cuda/kernels/qwen_ops.cuh`, and `engine/runtime/cli.cpp` add an opt-in
  prefill path with FP32 cuBLAS GEMM. Packed matrices expand in a reusable
  device scratch buffer. Attention and DeltaNet updates stay causal. The
  existing single-token path still processes the final prompt token and
  subsequent tokens.
- Control. SPARK `1fa4a53`, packed GGUF, FP32 KV and no graphs.
- Correctness. Packed decoder, recurrent and CUDA operation unit tests passed.
  All 20 golden prompts matched all 64 continuation IDs. Maximum absolute
  first-step relative logit-gap error was 0.040231 over the full vocabulary,
  against the FP32-expanded artifact running on CUDA. All ten measured
  pairs against the original GGUF matched every generated token.
- Primary workload. 512 prompt and 128 generated tokens, 5 warm-ups and
  10 measurements. Values below are medians except where specified.

| Metric | Serial control | Batched prefill | Change |
| --- | ---: | ---: | ---: |
| TTFT | 6,969.26 ms | 785.80 ms | -88.7% |
| Prefill | 73.48 tok/s | 653.09 tok/s | +789% |
| Decode | 50.29 tok/s | 50.35 tok/s | +0.1% |
| Total latency | 9,504.01 ms | 3,309.40 ms | -65.2% |
| Peak board VRAM | 683 MiB | 717 MiB | +34 MiB |
| Peak process working set | 384.97 MiB | 408.88 MiB | +23.91 MiB |
| GPU board efficiency | 0.163 tok/J | 0.499 tok/J | +206% |

Decision **KEEP**. The first-token improvement is large and passes the
generation gate. Treat the decode difference as unchanged within run
variation. The same-session llama.cpp medians were 136.64 ms TTFT,
3,821.83 tok/s prefill, 121.64 tok/s decode and 761 MiB peak VRAM.

[Control](baseline.json) |
[Raw candidate trials](experiments/batch-prefill-primary.json) |
[Golden evidence](experiments/batch-prefill-golden.jsonl)

## D01 - Replay packed decode with bucketed CUDA Graphs

- Bottleneck and hypothesis. The audited decoder submits hundreds of kernels
  per token. Replay should reduce decode latency with packed weights and
  unchanged prefill behavior.
- Change. Enable the existing bucket capture path for the persistent CUDA
  worker. Worker and runner entry points changed in `engine/runtime/cli.cpp`
  and `benchmark/comparison/compare_cuda.cjs`. The batch-prefill control
  and candidate use the same single-token math and prompt path.
- Correctness. CUDA operation tests passed. All 1,280 golden continuation
  IDs matched. Largest first-step logit-gap error 0.040231. All ten scored
  pairs against the original GGUF matched every generated token.
- Results. 50.35 to 51.83 median decode tok/s (+2.94%). P95 decode latency
  2,529.41 to 2,467.12 ms (-2.46%). Total median latency 3,309.40 to
  3,258.02 ms (-1.55%). TTFT 785.80 to 805.32 ms (+2.48%).
  Peak board VRAM rose from 717 to 753 MiB. Peak process working set rose
  from 408.88 to 427.01 MiB.
- Decision **KEEP** as a selectable mode. The primary decode change improved
  across measured trials at a 36 MiB board-memory cost. Continue tracking
  tail latency and memory at the other two prompt lengths before treating
  the gain as general.

[Raw trials](experiments/packed-graph-primary.json) |
[Golden evidence](experiments/packed-graph-golden.jsonl)

## D02 - Reuse Q6_K block bytes in packed GEMV

- Bottleneck and hypothesis. The baseline reads the tied vocabulary matrix
  every token and spends 4.45 ms in its final norm and output projection
  on a short decode step. Reusing Q6_K low and high nibble stripes and
  the block multiplier across consecutive products should reduce decode
  time without changing reduction order.
- Change. `cuda/kernels/qwen_ops.cuh` adds a Q6_K-specific warp kernel.
  `cuda/qwen_gpu.cpp` dispatches Q6_K matrices to it when enabled.
  The route uses identical packed storage, FP32 arithmetic and launch
  geometry. Other GGUF types use the original kernel. Both arms use
  batched prefill and bucketed graphs.
- Correctness. CUDA tests passed, including Q6_K projection versus decoded
  CPU weights. Golden output matched 1,280/1,280 IDs, maximum logit-gap
  error 0.040231. All ten matched GGUF benchmark pairs agreed exactly.
- Results. Median decode 51.83 to 69.56 tok/s (+34.2%). P95 decode latency
  2,467.12 to 1,834.88 ms (-25.6%). Total latency 3,258.02 to 2,624.71 ms
  (-19.4%). TTFT 805.32 to 794.56 ms (-1.3%). Peak VRAM 753 MiB on both arms.
  Peak working set 427.01 to 427.02 MiB.
- Decision **KEEP**. The pinned llama.cpp comparison measured 121.72 tok/s,
  140.44 ms TTFT and 761 MiB peak board memory on this run.

[Raw trials](experiments/q6-block-primary.json) |
[Golden evidence](experiments/q6-block-golden.jsonl) |
[Packed baseline CUDA event trace](packed-baseline-profile.jsonl)

## P02 - FP16 operands for batched prefill GEMM

- Bottleneck and hypothesis. Nsight measured 137.85 ms in the dominant
  SGEMM kernel and 67.95 ms in packed expansion before the first token.
  FP16 matrix and activation scratch with FP32 accumulation could make
  the projection fraction faster and lower end-to-end TTFT.
- Change. `cuda/qwen_gpu.cpp`, `cuda/kernels/qwen_ops.cuh`, and
  `engine/runtime/cli.cpp` isolate lower precision to packed prefill
  GEMM operands. The mixed scratch, FP32 output, and separate cuBLAS
  handle leave the packed decode path unchanged.
- Correctness. All 1,280 golden decode IDs matched. Maximum first-step
  logit-gap error was 0.035286. All ten scored comparison pairs matched.
- Results. TTFT 794.56 to 815.15 ms (+2.59%). Prefill 646.16 to 629.70
  tok/s (-2.55%). Decode 69.56 to 69.57 tok/s. P95 decode latency
  1,834.88 to 1,836.36 ms. Peak board VRAM 753 MiB on both arms.
  Peak process working set increased from 427.02 to 526.77 MiB.
- Decision **REVERT from the default**. Keep the opt-in path for
  reproducing the experiment. Additional conversion and library state
  could offset savings from GEMM. The wall-clock result does not support
  changing the default precision.

[Raw trials](experiments/fp16-prefill-primary.json) |
[Golden evidence](experiments/fp16-prefill-golden.jsonl) |
[FP32 prefill CUDA trace totals](prefill-profile-kernels.csv)

## D03 - Reuse packed Q4_K nibbles in decode

- Bottleneck and hypothesis. The packed baseline spent 7.48 ms in MLP
  stages in a profiled decode step. The inventory shows Q4_K in its
  up and gate matrices. Reusing each packed byte for both of its
  nibbles and each block multiplier across the loop should reduce
  decode time.
- Change. `cuda/kernels/qwen_ops.cuh` and `cuda/qwen_gpu.cpp` add
  a Q4_K-only warp kernel with the existing FP32 accumulation order.
  Q6_K, graph mode and FP32 chunked prefill are identical in both arms.
  The runner and CLI add an independent `--q4-block-gemv` switch.
- Correctness. CUDA projection and layout unit tests passed. The 20-prompt
  gate matched 1,280/1,280 greedy IDs. Maximum first-step logit-gap
  error was 0.040231. All ten scored output pairs matched.
- Results. Against the Q6-only repeat at 512 input tokens, decode rose from
  68.57 to 111.06 tok/s (+62.0%), P95 decode latency fell from 1,877.07 to
  1,150.19 ms (-38.7%), and median total latency fell from 2,664.66 to
  1,989.21 ms (-25.3%). TTFT moved from 816.39 to 849.63 ms, +4.1% between
  sessions. The new kernel changes single-token projections, including the
  final prefill token. Peak board VRAM stayed at 753 MiB. Peak process
  working set moved from 427.40 to 427.02 MiB.
- Decision **KEEP**. An independent final session reproduced 111.10 tok/s
  at this prompt length. llama.cpp measured 121.65 tok/s in the full
  final run and 124.53 tok/s in its independent repeat.

[Raw candidate trials](experiments/q4-block-primary.json) |
[Golden evidence](experiments/q4-block-golden.jsonl) |
[Q6 control repeat](optimized-repeat-primary.json) |
[Final full run](optimized-q4.json) |
[Final repeat](optimized-q4-repeat-primary.json)

## P03 - Batched attention preparation

- Baseline commit c70657b. The prior 512-token Nsight trace attributed
  157.38 ms to attention score and readout kernels and 17.53 ms to
  normalization, RoPE and KV cache writes.
- Hypothesis. Batch the three per-token normalization, RoPE and KV-write
  launches within each prompt chunk to lower median TTFT without changing
  causal attention or greedy output.
- Change. Commit 9876ac8 adds the opt-in SPARK_BATCH_ATTN=1 path. Each
  chunk batches query and key normalization and KV writes. The score and
  readout kernels remain position-ordered and respect each causal length.
  The existing preparation path remains the default.
- Correctness. CUDA operation tests passed, including two-token batched
  RoPE and cache comparisons. All 20 golden prompts matched 64 output IDs
  and the maximum relative logit-gap error was 0.040231. All ten benchmark
  output pairs matched llama.cpp in both runs.
- Results. On the 512-prompt, 128-output workload with 5 warm-ups and
  10 measured trials, median TTFT fell from 637.99 to 583.34 ms (8.57%).
  Median prefill rose from 803.60 to 879.74 tokens/s (9.48%). Decode
  median moved from 124.20 to 124.03 tokens/s. P95 decode latency was
  1,048.37 versus 1,026.94 ms. Peak sampled board VRAM was 794 MiB for
  both runs and peak process working set was 427.04 versus 427.54 MiB.
- Decision KEEP as opt-in. Re-test other prompt lengths and hardware
  before making this the default. Both reports were generated using the
  same executable built from the uncommitted code later committed as
  9876ac8. The report's spark_commit field records its parent c70657b.
  Control used SPARK_BATCH_ATTN=0 and candidate used SPARK_BATCH_ATTN=1.

[Control](experiments/attention-control.json) |
[Candidate](experiments/attention-batched.json) |
[Golden output](experiments/batched-attention-golden.jsonl)

## P04 - Parallel causal attention across a prefill chunk

- Baseline commit b6ec182. An earlier 512-token CUDA trace recorded
  94.10 ms in score kernels and 63.29 ms in attention readout.
- Hypothesis. Compute causal attention for all prompt positions in a chunk
  with two launches per layer to reduce TTFT. Each position attends only to
  keys at or before its absolute position.
- Change. Commit 9a38da7 adds SPARK_PARALLEL_ATTN=1, requiring
  SPARK_BATCH_ATTN=1. A preallocated score buffer holds a separate row for
  each token and query head. The existing serial score and readout path
  remains the default. This is parallel attention over the existing FP32
  layout and is not a tiled FlashAttention implementation.
- Correctness. CUDA causal attention passed a CPU-reference unit test for
  two positions and the complete CUDA operation suite passed. All 20
  golden prompts matched 64 generated IDs, with maximum logit-gap error
  0.040231. Both benchmark configurations matched llama.cpp for all ten
  measured 128-token outputs.
- Results. Five warm-ups and ten trials at 512 input and 128 output tokens.
  Median TTFT fell from 652.75 to 538.95 ms (17.43%). Median prefill rose
  from 786.46 to 953.81 tokens/s (21.28%). Median decode was 113.33 versus
  112.71 tokens/s. P95 decode latency was 1122.99 versus 1130.77 ms.
  Peak sampled GPU board memory rose from 794 to 802 MiB. Peak sampled
  process working set moved from 427.82 to 427.38 MiB. llama.cpp measured
  144.07 ms TTFT and 125.25 decode tokens/s during the candidate comparison.
- Decision KEEP as opt-in. The 512-token workload improved, while the
  score buffer consumes 8 MiB at a 2048-token context and scales with
  configured context. Benchmark other context lengths before choosing a
  default. Both reports used the same executable built from the uncommitted
  source later committed as 9a38da7. Their spark_commit field records the
  parent b6ec182. Both used SPARK_BATCH_ATTN=1, with
  SPARK_PARALLEL_ATTN=0 for control and =1 for candidate.

[Control](experiments/parallel-attention-control.json) |
[Candidate](experiments/parallel-attention-candidate.json) |
[Golden output](experiments/parallel-attention-golden.jsonl)

## P05 - Larger prefill chunks

- Baseline commit 0dee734. The 512-token prefill profile recorded
  137.85 ms in the main FP32 GEMM kernel and 67.95 ms in weight unpacking.
- Hypothesis. Increasing chunks from 128 to 256 tokens reduces repeated
  matrix unpacking and launch overhead and improves median TTFT.
- Change. Commit 0fd9ece adds SPARK_PREFILL_CHUNK=256. Scratch buffers and
  score storage scale with the selected chunk size. The default stays 128.
- Correctness. CUDA operation tests passed. All 20 golden prompts matched
  64 generated IDs, with maximum first-logit gap error 0.040228. All ten
  measured output pairs matched llama.cpp in both configurations.
- Results. On 512 input and 128 output tokens, five warm-ups and ten trials,
  median TTFT decreased from 535.72 to 517.09 ms (3.48%). Median prefill
  rose from 958.93 to 992.58 tokens/s (3.51%). Median decode moved from
  113.23 to 113.53 tokens/s and P95 decode latency from 1126.90 to
  1126.01 ms. Peak board VRAM increased from 802 to 820 MiB and process
  working set was 427.19 versus 427.30 MiB. In the candidate run llama.cpp
  measured 137.03 ms median TTFT and 123.81 tokens/s decode.
- Decision KEEP as opt-in. Both reports used the same binary compiled from
  the source later committed as 0fd9ece. Their recorded spark_commit is
  parent 0dee734. Both enabled SPARK_BATCH_ATTN and SPARK_PARALLEL_ATTN.
  Only SPARK_PREFILL_CHUNK differed. Benchmark other lengths before choosing
  a default.

[Control](experiments/chunk128-control.json) |
[Candidate](experiments/chunk256-candidate.json) |
[Golden output](experiments/chunk256-golden.jsonl)

## P06 - Persistent FP32 prefill weights

- Baseline commit 3675e98. Previous profiling attributed 67.95 ms to
  repeated unpacking during 512-token prefill.
- Hypothesis. Holding dequantized FP32 layer matrices in the device arena
  reduces TTFT by eliminating repeated prefill weight expansion.
- Change tested. A temporary opt-in path allocated an additional FP32 copy
  of packed layer matrices and expanded them once at load. The packed
  matrices remained available for decode.
- Correctness. The first golden case failed. Its 64-token sequence diverged
  and the maximum relative logit-gap error was 8.3853. A follow-up diagnostic
  found the first value of blk.0.attn_gate.weight differed between the cached
  GPU expansion (0) and CPU decoding (-0.031130). Root cause remains
  unconfirmed. CUDA operation tests passed, which did not exercise this
  load-time caching path.
- Decision REJECT pending a fix. The candidate was removed from the
  inference path after failing the correctness gate. No performance timing
  was collected. The existing memory budget and inference paths remain.
  The incomplete golden output is retained as diagnostic evidence.

[Failed first golden case](experiments/cached-prefill-golden.jsonl)

## P07 - Persistent GPU prefill weights with synchronized upload

- Baseline commit 8d66b61. The earlier 512-token profile attributed
  67.95 ms to repeated packed-weight expansion during prefill.
- Hypothesis. Retaining expanded FP32 layer projections in the GPU arena
  will lower TTFT by eliminating per-chunk weight expansion.
- Change. Commit 22dd12a adds SPARK_CACHE_PREFILL=1 for packed FP32 batched
  prefill. Packed weights stay available for decode. A load-time CUDA
  context synchronization orders each pageable host upload before expansion
  on the non-blocking stream. The earlier P06 error was caused by expanding
  before the upload completed.
- Correctness. An explicit diagnostic compared every cached matrix with
  CPU decoding. CUDA operation tests and all 20 golden prompts passed.
  Maximum logit-gap error was 0.040228. Both head-to-head runs matched
  llama.cpp for all ten measured 128-token sequences.
- Results. Five warm-ups and ten trials, 512 prompt and 128 output tokens.
  Median TTFT decreased from 534.52 to 487.35 ms (8.83%). Median prefill
  increased from 960.66 to 1054.41 tokens/s (9.76%). Median decode was
  113.45 versus 113.52 tokens/s. P95 decode latency was 1128.80 versus
  1123.36 ms. Median sampled board VRAM increased from 820 to 2716 MiB.
  Peak sampled process RAM was 427.38 versus 427.11 MiB. Process-ready
  load time was 2100.92 versus 2143.65 ms, one observation each.
  llama.cpp in the candidate run measured 139.41 ms TTFT and 124.63
  decode tokens/s, with 802 MiB sampled peak board VRAM.
- Decision KEEP as an opt-in for workloads where the extra VRAM is
  available. The standard memory budget is enforced. Both runs used
  the same executable built from the source later committed as 22dd12a.
  The raw reports identify its parent 8d66b61. Both enabled batched and
  parallel attention and 256-token chunks. SPARK_CACHE_PREFILL alone
  differed between the paired runs.

[Control](experiments/cache-fixed-control.json) |
[Candidate](experiments/cache-fixed-candidate.json) |
[Golden output](experiments/cached-prefill-fixed-golden.jsonl)

## P08 - Chunked recurrent prefill

- Baseline 7ee7197. A fresh Nsight Systems trace of the cached 256-token
  path recorded 87.61 ms in 9,234 DeltaNet launches and 15.67 ms in 9,234
  convolution launches, including a decode step. The same trace recorded
  102.72 ms in the largest cuBLAS SGEMM and 94.33 ms in prefill_scores.
- Hypothesis. Process the positions of one chunk inside one convolution
  launch and one recurrent launch per layer, preserving causal update
  order, to reduce first-token latency and launch overhead.
- Change. Commit a54f0fe adds opt-in SPARK_RECURRENT_CHUNK=1. The CUDA
  convolution processes each channel's history in position order and the
  DeltaNet kernel processes each head's recurrent state in position order.
  The original per-token path remains the default.
- Correctness. Fixed-input CUDA unit tests compare chunked convolution,
  history, DeltaNet outputs, and state to CPU references. All 20 golden
  prompts matched 64 tokens each with maximum relative logit-gap error
  0.040228. All ten measured output sequences matched llama.cpp in
  both the candidate run and repeat.
- Results. On 512 prompt tokens and 128 generated tokens with 5 warm-ups
  and 10 trials, median TTFT decreased from 540.77 to 308.12 ms (43.0%).
  Median prefill increased from 950.67 to 1672.04 tokens/s (75.9%).
  Median decode was 113.68 versus 113.33 tokens/s. P95 decode latency was
  1136.95 versus 1130.07 ms. Sampled peak GPU board memory was 2802 versus
  2796 MiB, with process working set 427.10 versus 427.15 MiB. A separate
  repeat measured 307.47 ms TTFT and 113.89 decode tokens/s. In that repeat,
  llama.cpp measured 139.83 ms and 122.53 decode tokens/s.
- Decision KEEP as an opt-in. The control displayed additional background
  board memory and a wider latency spread, so the magnitude against control
  should be rechecked in a quiet environment. Candidate and repeat are
  consistent. Both runs used the same executable built from source later
  committed as a54f0fe. Raw spark_commit fields refer to parent 3b453fd.
  Both enable SPARK_BATCH_ATTN, SPARK_PARALLEL_ATTN, SPARK_PREFILL_CHUNK=256
  and SPARK_CACHE_PREFILL. Only SPARK_RECURRENT_CHUNK differed. Prompt
  batching remains an experimental option, with 128/256 chunk support.

[Control](experiments/recurrent-chunk-control.json) |
[Candidate](experiments/recurrent-chunk-candidate.json) |
[Repeat](experiments/recurrent-chunk-repeat.json) |
[Golden output](experiments/recurrent-chunk-golden.jsonl)

## P09 - 512-token prefill chunks with chunked recurrence

- Baseline commit 71a9976. The latest 512-token trace showed 102.72 ms in
  the dominant FP32 GEMM kernel and 94.33 ms in prefill attention scores.
- Hypothesis. Increasing the chunk from 256 to 512 tokens improves TTFT
  through larger GEMMs and fewer launches.
- Change. Commit 0c5a055 adds SPARK_PREFILL_CHUNK=512. Cached GPU weights,
  parallel attention and chunked recurrent prefill stay enabled in both
  configurations.
- Correctness. CUDA operation tests and all 20 golden prompts passed.
  All ten measured sequences matched llama.cpp. Maximum first-logit gap
  error was 0.040231.
- Result. Compared with the preceding independent 256-token repeat, median
  TTFT changed from 307.47 to 312.31 ms (+1.57%), prefill from 1675.10 to
  1652.10 tokens/s (-1.37%), and decode from 113.89 to 113.84 tokens/s.
  P95 decode latency changed from 1121.16 to 1120.03 ms. Peak sampled board
  VRAM was 2791 versus 2785.5 MiB and peak working set was 427.33 versus
  427.14 MiB. Different board-memory baselines across runs limit precision.
  llama.cpp measured 139.55 ms TTFT and 123.26 decode tokens/s in the
  candidate comparison.
- Decision REJECT for the primary workload. The 512 option remains available
  for reproduction and other shape experiments. Default remains 128 and the
  validated 256 setting is the faster tested configuration on this workload.
  The raw report identifies parent commit 71a9976. The tested source was
  committed as 0c5a055. SPARK_BATCH_ATTN, SPARK_PARALLEL_ATTN,
  SPARK_CACHE_PREFILL and SPARK_RECURRENT_CHUNK were enabled in both runs.

[256-token repeat](experiments/recurrent-chunk-repeat.json) |
[512-token candidate](experiments/recurrent-chunk512-candidate.json) |
[Golden output](experiments/recurrent-chunk512-golden.jsonl)

## P10 - Warp-reduced prefill attention scores

- Baseline commit 12969a3. A 512-token Nsight Systems trace on the cached
  256-token prefill configuration measured 94.33 ms in prefill_scores.
- Hypothesis. Replacing the shared-memory tree reduction for each attention
  score with warp shuffles and one cross-warp reduction lowers median TTFT.
- Change. Commit f7e9e49 adds SPARK_WARP_SCORES=1. Eight warps each reduce
  32 products and a warp combines their partial sums. The original score
  kernel stays available and is the default.
- Correctness. The CUDA causal attention unit test passed against CPU
  reference. All 20 golden prompts matched 64 generated IDs and the maximum
  relative first-step logit-gap error was 0.040226. All ten measured
  sequences in both comparisons matched llama.cpp.
- Results. Five warm-ups and ten trials, 512 prompt and 128 output tokens.
  Median TTFT decreased from 307.36 to 264.40 ms (13.98%). Median prefill
  rose from 1676.26 to 1949.01 tokens/s (16.27%). Median decode changed
  from 113.84 to 113.71 tokens/s. P95 decode latency changed from 1131.49
  to 1121.44 ms. Median sampled board VRAM was 2787 versus 2786 MiB, and
  peak working set 427.24 versus 427.42 MiB. In the candidate run,
  llama.cpp measured 140.26 ms TTFT and 123.26 decode tokens/s.
- Decision KEEP as opt-in. Both comparisons used the same binary built
  from source committed as f7e9e49. The raw report identifies the parent
  commit 12969a3. SPARK_BATCH_ATTN, SPARK_PARALLEL_ATTN,
  SPARK_PREFILL_CHUNK=256, SPARK_CACHE_PREFILL and SPARK_RECURRENT_CHUNK
  were enabled in both runs. SPARK_WARP_SCORES alone differed. The
  changed FP32 reduction order is reflected in the golden output.

[Control](experiments/warp-scores-control.json) |
[Candidate](experiments/warp-scores-candidate.json) |
[Golden output](experiments/warp-scores-golden.jsonl)

## P11 - Cache FP16 prefill projection weights

- Baseline source `157f928`, with batched attention, parallel attention, 256-token chunks, FP32 cache, recurrent chunks, warp scores, Q4/Q6 GEMV and bucketed graphs. The candidate binary includes the isolated FP16 cache change in `cuda/qwen_gpu.cpp`.
- Bottleneck and hypothesis. Earlier profiling found prefill matrix multiplication expensive. Caching half-precision weights and using FP16 GEMM operands with FP32 accumulation may lower prefill time and VRAM.
- Correctness. All 20 golden prompts and 64 continuation tokens per prompt matched the FP32 reference. All ten benchmark sequences matched llama.cpp. Packed weights, recurrence and sampling CPU unit tests passed. The cache option is selected with `SPARK_CACHE_PREFILL=1` and `--fp16-prefill`. `SPARK_VERIFY_CACHE` currently applies to FP32 caches only.
- Results. 512 prompt tokens, 128 output tokens, 5 warmups and 10 measured trials. FP32 control versus FP16 candidate median TTFT 269.91 to 196.84 ms (-27.1%), prefill 1908.61 to 2626.47 tokens/s (+37.6%), decode 113.34 to 113.93 tokens/s, P95 decode 1124.34 to 1121.02 ms, sampled median peak board VRAM 2749 to 1833 MiB. Same-session llama.cpp for the candidate was 141.09 ms TTFT and 126.10 decode tokens/s. Trials are sequential and laptop clocks may vary.
- Decision **KEEP as opt-in** for lower measured prefill latency and memory. The original FP32 cache remains available.
- Fresh Nsight Systems capture `build/latest-prefill-profile.nsys-rep` used the candidate with a repeated prompt and two output tokens. Across the full process including cache construction and prefill, `prefill_delta` totaled 94.63 ms, `prefill_scores_warp` 80.38 ms, and `unpack_matrix_half` 16.26 ms. These totals include initialization and are not per-request timings. CPU scheduling trace was unavailable without administrator privileges.

[FP32 control](experiments/cached-fp16-control.json) | [FP16 candidate](experiments/cached-fp16-candidate.json) | [Golden output](experiments/cached-fp16-golden.jsonl)

## D04 - Current bucketed decode graph comparison

- Baseline and change. Same binary and FP32 cache settings as P11 control. Compare graph replay enabled versus disabled with all other flags unchanged.
- Correctness. The graph-on run passed 20 golden prompts with 64 matching continuation tokens per prompt. Both benchmark configurations matched llama.cpp for all ten measured sequences.
- Results. Five warmups and ten trials at 512 prompt and 128 output tokens. Graph off versus on median decode 76.65 to 113.34 tokens/s (+47.9%), P95 decode latency 1715.46 to 1124.34 ms, sampled median peak VRAM 2713 to 2749 MiB. Graph-on TTFT 269.91 ms versus 268.65 ms off. Trials were sequential.
- Decision **KEEP** bucketed graphs. The earlier 113.71 tokens/s comparison already used them.

[Graphs off](experiments/current-graphs-off.json) | [Graphs on](experiments/cached-fp16-control.json) | [Golden output](experiments/current-graphs-golden.jsonl)

## P12 - Tiled fused causal prefill attention

- Baseline `3994759`; recent profile recorded 80.38 ms in prefill score kernels over a full process capture.
- Hypothesis. Combining score calculation, online softmax and value accumulation in eight-key tiles reduces intermediate traffic and improves 512-token TTFT.
- Change. `cuda/kernels/qwen_ops.cuh` and `cuda/qwen_gpu.cpp` add the opt-in `SPARK_TILED_ATTN=1` path. `benchmark/comparison/compare_cuda.cjs` records the flag.
- Correctness. CUDA kernel tests and all 20 golden prompts of 64 generated tokens passed. All ten measured sequences matched llama.cpp.
- Results. Five warmups and ten trials, 512 input and 128 output tokens. Same binary with tiled attention off versus on yielded median TTFT 195.99 to 171.43 ms (-12.53%), prefill 2639.37 to 3019.99 tokens/s, decode 113.00 to 113.33 tokens/s, P95 decode latency 1129.24 to 1130.55 ms, and median sampled peak board VRAM 1810 to 1813 MiB. Runs were sequential.
- Decision **KEEP as opt-in** for the measured prefill win. The parallel score-buffer implementation remains available.

[Control](experiments/tiled-attention-control.json) | [Candidate](experiments/tiled-attention-candidate.json) | [Golden](experiments/tiled-attention-golden.jsonl)

## D05 - Eight-warp packed GEMV blocks

- Baseline `1ba4641`. Prior kernel capture showed Q4_K and Q6_K projections in decode. Hypothesis. Eight rows per block improve occupancy or scheduling enough to increase decode throughput compared with four rows.
- Change. `cuda/kernels/qwen_ops.cuh` derives rows per block from block size. `cuda/qwen_gpu.cpp` selects four or eight warps. Eight requires a build with `SPARK_EXPERIMENTAL_GEMV_WARPS` and `SPARK_GEMV_WARPS=8` after the experiment. The original benchmark binary did not require the build flag. The same arithmetic per row is retained.
- Correctness. Both Q4_K and Q6_K CUDA projection tests passed at eight warps. All 20 golden prompts matched 64 generated IDs. All ten measured output sequences matched llama.cpp.
- Results. Five warmups and ten trials, 512 input and 128 generated tokens, same binary and tiled attention. Four versus eight warps median decode 113.52 to 113.04 tokens/s (-0.42%), P95 decode latency 1125.69 to 1129.37 ms, TTFT 170.65 to 170.41 ms, median sampled peak board VRAM 1796 MiB in both. Sequential runs.
- Decision **REJECT** for speed. Preserve the experiment behind its build flag. Four warps remain the default.

[Four warps](experiments/gemv-warps4.json) | [Eight warps](experiments/gemv-warps8.json) | [Golden](experiments/gemv-warps-golden.jsonl)

## D06 - Fuse residual addition with RMS normalization

- Baseline `e4ea8c6`. The decoder launches separate residual and RMS kernels after each layer's output projection. Hypothesis. Fusing them reduces per-token launch and memory overhead even with graph replay.
- Change. `cuda/kernels/qwen_ops.cuh` adds a 256-thread fused residual/RMS kernel and `cuda/qwen_gpu.cpp` adds an optional decode dispatch. After the experiment it requires build flag `SPARK_EXPERIMENTAL_RESIDUAL_RMS` and `SPARK_FUSE_RESIDUAL_RMS=1`. The benchmark executable predates the build-time gate.
- Correctness. CUDA operation tests compared residual and normalization with CPU values. All 20 golden prompts matched 64 generated IDs and all ten measured sequences matched llama.cpp.
- Results. Five warmups and ten trials, 512 input and 128 output tokens, tiled attention and bucketed graphs. Off versus on median decode 114.46 to 114.19 tokens/s (-0.24%), P95 decode 1125.40 to 1123.74 ms, TTFT 170.96 to 171.36 ms, median sampled peak board VRAM 1727 MiB in both. Runs were sequential.
- Decision **REJECT** for speed. Retain behind a build flag for reproducibility. Fusion changes the boundary of the profiled attention and MLP stages when profiling is enabled.

[Control](experiments/fused-residual-rms-off.json) | [Candidate](experiments/fused-residual-rms-on.json) | [Golden](experiments/fused-residual-rms-golden.jsonl)
