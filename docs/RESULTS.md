# Results

| Gate | Status | Evidence |
| --- | --- | --- |
| CUDA runtime bootstrap | Passed | RTX 3050 detected. CUDA 12.8 allocated and freed 4,096 bytes. |
| Qwen GGUF import | Passed | Native C++ inspection validated the supplied file layout and classified all blocks. |
| Packed weight decoding | Passed | Fixed FP32, FP16, BF16, Q4_K, Q5_K, Q6_K, and Q8_0 cases passed. The native inspector read and decoded the first real embedding row. |
| Qwen tokenizer smoke | Passed | Eight prompts matched the external reference token for token and round-tripped byte for byte. [Raw output](../benchmark/results/qwen-local-smoke/native-tokenizer.jsonl) |
| Gated DeltaNet recurrence | Passed | A two-step CPU test checked state decay, the delta update, and query readout against hand-computed values. |
| Native Qwen CPU generation | Smoke passed | Native output matched the independent FP32 comparison on 3/3 prompts and 33/33 generated IDs. |
| 1 — Qwen CPU parity | Passed | All 20 first tokens and 1,280 greedy continuation IDs matched. Maximum first-step logit-gap error with FP32 KV on both sides was 0.001041. |
| Native Qwen CUDA generation | Smoke passed | CUDA generated `4` on the RTX 3050 from the supplied GGUF. The arena used 3,088,575,744 bytes at 2,048 context. Fixed-seed CUDA operation tests passed. |
| 2 — Qwen CUDA parity and baseline | Passed | All 20 first tokens and 1,280 continuation IDs matched. Maximum first-step logit-gap error was 0.001081. Baseline and profiler evidence recorded below. |
| 3 — Optimized Qwen decode | Passed | Packed GGUF CUDA raised median native decode throughput from 40.46 to 51.21 tokens/sec. The bucketed graph variant reached 46.08. Both passed full parity. |
| 4 — GPU comparison and control API | Passed | The one-command harness compared both runtimes at 128, 512, and 1,024 prompt tokens. The dashboard loads all three workloads and links the raw trials. |

Target file `Qwen_Qwen3.5-0.8B-Q4_K_M.gguf`, SHA-256
`fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
The source revision of the supplied GGUF is unverified. The file is 579,615,840
bytes and contains 335 tensors in 25 blocks, including 18 recurrent blocks,
six attention blocks, and one auxiliary block. Hidden width is 1,024 and the
stored vocabulary has 248,320 entries.
The first Q6_K embedding row decoded to finite values from `-0.0759277` to
`0.0695343`. A deliberately truncated copy of the GGUF header was rejected.

The original [external Qwen API smoke test](../benchmark/results/qwen-local-smoke/02-qwen-api.png)
ran on CPU. The matched GPU comparison is recorded below.

The staged b10159 build (`f95de9776`) detected the RTX 3050 as `CUDA0`
after installing the official CUDA 13.3 runtime bundle beside its binaries.
`llama-cli.exe` offloaded all 26 reported layers, returned `4` for the
arithmetic prompt, and exited with code zero.
[GPU smoke output](../benchmark/results/qwen-local-smoke/llama-cuda-enumeration.json)

[Sandbox verification chart](../benchmark/results/qwen-local-smoke/native-qwen-coverage.svg)

The native CPU smoke used the supplied GGUF as SPARK's input. The external
reference used a separate FP32 GGUF created from the same packed weights with
`llama-quantize --allow-requantize --pure ... F32 6` at b10159. Each runtime
received identical prompt IDs. The maximum first-step logit-gap difference
over the reference's top eight tokens was 0.004061. The packed CPU reference
diverged on the multilingual prompt and had a higher first-step error.
[Raw smoke output](../benchmark/results/qwen-local-smoke/native-generation-f32.jsonl)
· [Logit gap chart](../benchmark/results/qwen-local-smoke/native-generation-f32.svg)

The first full run matched all 64 greedy IDs on each of 20 prompts from 16
through 1,500 tokens, satisfying the CPU gate. The maximum first-step gap
difference across the 248,320 logits exceeded 0.05 at 768 and 1,500 tokens
when the external comparison used FP16 KV. Repeating the 768-token reference
with FP32 K and V and flash attention disabled reduced that difference from
0.125093 to 0.000602 using the same native logits.
[Initial full-run output](../benchmark/results/qwen-local-smoke/native-generation-fp16-kv-reference.jsonl)

With FP32 K and V on both sides, all 20 continuations again matched and the
maximum first-step logit-gap error was 0.001041 over 248,320 logits per prompt.
[Matched-precision full-run output](../benchmark/results/qwen-local-smoke/native-generation-fp32-kv-reference.jsonl)

Native CUDA also matched every continuation with FP32 KV. Its largest
first-step logit-gap error was 0.001081 across the full vocabulary.
[CUDA full-run output](../benchmark/results/qwen-local-smoke/native-cuda-generation-fp32-kv-reference.jsonl)

## Native CUDA baseline

RTX 3050 6 GB Laptop GPU, driver 596.08, CUDA 12.8, Windows Balanced power
scheme on AC. The session used 512 fixed prompt IDs, forced 128 output tokens,
2,048-token context, five warm-ups, and ten measured requests. First-token
timing starts at prefill because the harness passes pretokenized input.

| Metric | Median | IQR | P95 |
| --- | ---: | ---: | ---: |
| Decode tokens/sec | 40.46 | 0.75 | 42.27 |
| Prefill tokens/sec | 70.18 | 7.45 | 70.81 |
| First token from prefill (ms) | 7,296.86 | 858.56 | 8,865.95 |
| Decode latency (ms) | 3,139.06 | 58.13 | 3,433.72 |

The FP32 arena used 3,088,575,744 bytes. The short-prompt CUDA event profile
recorded 5.76 ms for recurrent layers, 1.54 ms for attention layers, 7.17 ms
for MLP, and 6.23 ms for the output projection and final norm. Nsight Systems
saved a CUDA trace. Nsight Compute returned `ERR_NVGPUCTRPERM` because GPU
performance counters were unavailable to the current account.
[Raw baseline](../benchmark/results/spark-qwen-v0.json)
· [Nsight Systems report](profiles/spark-qwen-v0.nsys-rep)

## Bucketed CUDA Graph result

On the same model, device, prompt, and trial protocol, median decode
throughput rose to 46.08 tokens/sec (+13.90%). Median prefill was 70.85
tokens/sec. P95 decode latency was 2,760.61 ms. All 1,280 generated IDs
matched, with a maximum first-step logit-gap error of 0.001081.
This comparison is against the native SPARK baseline.
[Raw trials](../benchmark/results/spark-qwen-graph-bucket.json)
· [CUDA Graph parity](../benchmark/results/qwen-local-smoke/native-cuda-bucket-parity.jsonl)

The single-graph variant also passed all 20 prompts. Median decode was
45.92 tokens/sec, and P95 decode latency was 2,774.40 ms. The bucketed
variant had the higher measured median of the two graph modes.
Both graph measurements used the executable built from `b87af6d`.
The single-graph raw metadata also records the later documentation-only
checkout commit present at measurement time.
[Single-graph raw trials](../benchmark/results/spark-qwen-graph-single.json)
· [Native throughput chart](../benchmark/results/spark-qwen-native-throughput.svg)

## Packed CUDA result

With graph replay disabled, the packed GGUF path reached 51.21 median
decode tokens/sec (+26.57% versus the expanded FP32 baseline), 74.43 median
prefill tokens/sec, and 3,270.22 ms P95 decode latency. Its arena was
625,908,992 bytes. All 1,280 continuation IDs matched and the maximum
first-step logit-gap error was 0.001083.
[Raw trials](../benchmark/results/spark-qwen-packed.json)
· [Packed CUDA parity](../benchmark/results/qwen-local-smoke/native-cuda-packed-parity.jsonl)

## Dashboard smoke run

The local server returned HTTP 200 for the dashboard and JavaScript.
The native worker returned `4` for the arithmetic prompt and produced
16 tokens on a second request using the same loaded worker. The runs API
returned the baseline and graph data and accepted a new benchmark request.
The dashboard-triggered benchmark completed and stored all ten measured
trials. Median decode throughput was 46.33 tokens/sec. Windows denied
launching the interactive browser from the sandbox, so the frontend was
verified through its HTTP assets and API.
[Raw generation events](../benchmark/results/qwen-local-smoke/dashboard-generation.jsonl)
· [Dashboard-triggered raw trials](../benchmark/results/spark-qwen-dashboard-repeat.json)

The dashboard was restarted with the packed CUDA worker and again streamed
`4` from the supplied Qwen model. The status endpoint confirmed that the
packed model remained loaded and the runs endpoint returned the packed
benchmark results. [Packed dashboard events](../benchmark/results/qwen-local-smoke/dashboard-packed-generation.jsonl)

## Matched CUDA comparison with llama.cpp

Both engines used the same Qwen Q4_K_M GGUF and pretokenized requests, a
2,048-token context, 128 forced output tokens, greedy sampling, and FP32
KV. Each runtime ran alone on the RTX 3050. Each workload used five
warm-ups and ten measured trials per runtime. SPARK was built from
`8e6c1b2` with the CUDA 12.8 toolkit. The b10159 llama.cpp binary
(`f95de9776`) used its CUDA 13.3 runtime and offloaded all 26 reported
layers. The NVIDIA driver was 596.08 and Windows used the Balanced power
scheme.

| Input tokens | SPARK decode tok/s | llama.cpp decode tok/s | SPARK first token | llama.cpp first token | SPARK peak VRAM | llama.cpp peak VRAM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 52.79 | 130.12 | 1,682.68 ms | 101.32 ms | 683 MiB | 761 MiB |
| 512 | 50.39 | 123.76 | 6,929.95 ms | 150.64 ms | 683 MiB | 761 MiB |
| 1,024 | 48.49 | 119.88 | 14,377.17 ms | 246.59 ms | 683 MiB | 761 MiB |

The table shows medians. llama.cpp led on decode, first-token latency,
and prefill in every measured workload. SPARK used 78 MiB less sampled
peak board memory in each workload. All 3,840 generated token IDs
matched across the 30 measured pairs. The raw report includes IQR,
P95, prefill throughput, GPU utilization, clocks, power, temperature,
full outputs, and each runtime's cold-load timing.
[Raw trials](../benchmark/results/spark-vs-llama-cuda.json)
· [Decode dashboard capture](../benchmark/results/dashboard/spark-dashboard-decode.png)
· [VRAM dashboard capture](../benchmark/results/dashboard/spark-dashboard-vram.png)

## Optimized Qwen runtime on the RTX 3050

SPARK commit `77358ec` used packed weights with 128-token FP32 projection
batches, bucketed decode graphs, and specialized Q4_K and Q6_K GEMV.
llama.cpp b10159 (`f95de9776`) offloaded all 26 reported layers. Both used
the same Qwen3.5-0.8B Q4_K_M GGUF and FP32 KV. Hardware was the RTX 3050 6 GB
Laptop GPU and Intel Core i5-13450HX under Windows build 26300, NVIDIA driver
596.08, CUDA Toolkit 12.8.61 for SPARK and the CUDA 13.3 companion runtime
for llama.cpp. Windows was on AC under Balanced power mode.

Medians from five warm-ups and ten measured trials per runtime and task.
Each trial generated 128 forced greedy tokens at context size 2,048.

| Prompt tokens | Runtime | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Total (ms) | Peak VRAM (MiB) | Peak process RAM (MiB) | Board GPU use |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | SPARK tuned | 227.99 | 566.17 | 117.77 | 1,306.06 | 753 | 427.41 | 76.33% |
| 128 | llama.cpp | 98.02 | 1,349.10 | 124.65 | 1,121.55 | 761 | 1,146.70 | 68.09% |
| 512 | SPARK serial control | 6,969.26 | 73.48 | 50.29 | 9,504.01 | 683 | 384.97 | 97.66% |
| 512 | SPARK tuned | 838.72 | 611.92 | 111.18 | 1,981.90 | 753 | 427.02 | 73.50% |
| 512 | llama.cpp | 144.40 | 3,618.39 | 121.65 | 1,185.59 | 761 | 1,148.61 | 72.55% |
| 1,024 | SPARK tuned | 1,781.93 | 575.33 | 103.24 | 3,014.95 | 753 | 427.25 | 82.42% |
| 1,024 | llama.cpp | 247.59 | 4,187.84 | 117.59 | 1,327.34 | 761 | 1,168.61 | 72.88% |

The 512-token tuned path delivered 2.21x SPARK's baseline decode throughput
and 88.0% lower first-token latency. In a separate repeat, SPARK measured
111.10 tok/s, 844.20 ms TTFT and 1,986.87 ms total median latency.
The corresponding llama.cpp repeat measured 124.53 tok/s, 142.81 ms and
1,162.57 ms. P95 total latency in the full run was 2,001.16 ms for SPARK
and 1,203.22 ms for llama.cpp at 512 tokens. SPARK delivered 94.5% of the
llama.cpp median decode speed at 128 prompt tokens. llama.cpp led the
speed metrics across the three matched workloads. SPARK used 8 MiB less
sampled peak board memory and approximately 63% less sampled process RAM
at the primary workload.

The final configured model matched the reference on all 20 golden prompts,
including the 1,500-token prompt, and matched all 1,280 continuation IDs.
Maximum first-token logit-gap error was 0.040231 against the expanded FP32
reference. An independent native CPU/CUDA case matched 16/16 tokens and
all 248,320 first-step logits within 0.0000161 absolute error. Across the
main final comparison plus its independent repeat, all 5,120 emitted
token IDs matched llama.cpp. A 4,096-token stress test matched between
fresh launches and rejected an over-limit input. Compute Sanitizer found
zero errors and zero leaked bytes in the CUDA operation suite.

[Detailed statistics](../benchmarks/optimized-q4.md) |
[Historical baseline](../benchmarks/baseline.md) |
[Final raw trials](../benchmarks/optimized-q4.json) |
[Independent repeat](../benchmarks/optimized-q4-repeat-primary.json) |
[Native parity and memory tests](../benchmarks/verification/) |
[Protocol](BENCHMARKING.md) |
[Showcase](showcase/README.md)

## Batched attention preparation experiment

At 512 prompt tokens and 128 generated tokens, the opt-in batched attention
preparation path achieved 583.34 ms median TTFT and 879.74 prompt tokens/s,
versus 637.99 ms and 803.60 tokens/s for the retained control. Both used
the same binary, five warm-ups and ten measured trials. The 20-prompt
golden gate passed with 1,280 matching generated IDs. Peak sampled board
memory was 794 MiB in both runs. The original path remains the default.
[Experiment details and raw data](../benchmarks/optimization_log.md)

## Parallel causal prefill attention experiment

With 512 input tokens and 128 generated tokens, opt-in parallel prefill
attention reduced median TTFT from 652.75 ms to 538.95 ms across ten
measured trials, compared with 144.07 ms for llama.cpp in the candidate
run. All 20 golden prompts and all ten head-to-head generated sequences
matched. Median sampled GPU board memory increased from 794 to 802 MiB.
[Protocol, P95, and raw trial data](../benchmarks/optimization_log.md)

## 256-token prefill experiment

The opt-in 256-token chunk measured 517.09 ms median TTFT at 512 input
tokens versus 535.72 ms for a fresh 128-token control. llama.cpp measured
137.03 ms in the same candidate comparison. All 20 golden prompts passed.
[Trial data and memory trade-off](../benchmarks/optimization_log.md)

## GPU-resident prefill weight experiment

Caching expanded FP32 projection weights on the GPU reduced median
512-token TTFT from 534.52 to 487.35 ms, with sampled peak board VRAM
rising from 820 to 2716 MiB. llama.cpp measured 139.41 ms on the same
candidate comparison. The full 20-prompt golden set passed. This path is
opt-in using SPARK_CACHE_PREFILL=1 and remains subject to the memory
budget. [Experiment and raw trials](../benchmarks/optimization_log.md)

## Chunked recurrent prefill experiment

On 512 prompt tokens and 128 generated tokens, the opt-in chunked recurrent
path measured 308.12 ms median TTFT, compared with 540.77 ms for the
control and 140.74 ms for llama.cpp in the candidate run. A repeat measured
307.47 ms for SPARK and 139.83 ms for llama.cpp. All 20 golden prompts and
all measured comparison sequences matched. The control had signs of
background GPU activity, so the size of the improvement needs a quiet
rerun. [Detailed experiment and raw trials](../benchmarks/optimization_log.md)

## 512-token chunk experiment

For the 512-token prompt, increasing the chunk from 256 to 512 tokens
produced a median TTFT of 312.31 ms against 307.47 ms in the preceding
256-token repeat. The 512 setting remains opt-in for reproduction. All
20 golden prompts passed. [Experiment](../benchmarks/optimization_log.md)

## Warp-reduced attention score experiment

At 512 prompt tokens and 128 output tokens, opt-in warp-reduced scores
produced a median TTFT of 264.40 ms versus 307.36 ms for the control.
llama.cpp measured 140.26 ms in the candidate comparison. All 20 golden
prompts and all measured output sequences matched.
[Raw results and test details](../benchmarks/optimization_log.md)

## Cached FP16 prefill and current decode graphs

On the RTX 3050, the 512-token prompt and 128-token generation workload used five warm-ups and ten measured trials. With bucketed graphs, cached FP16 prefill measured 196.84 ms median TTFT, 2626.47 prefill tokens/s, and 113.93 decode tokens/s. The same-build cached FP32 control measured 269.91 ms, 1908.61 tokens/s, and 113.34 tokens/s respectively. The FP16 candidate used 1833 MiB median sampled peak board memory versus 2749 MiB for the control. The candidate's same-session llama.cpp comparison measured 141.09 ms TTFT and 126.10 decode tokens/s. All 20 golden prompts matched for 64 tokens, and all ten candidate benchmark sequences matched llama.cpp.

The graph-off FP32 control reached 76.65 median decode tokens/s, versus 113.34 with bucketed graphs. Measurements are sequential. Detailed settings, profiling scope, and raw data appear in the [optimization log](../benchmarks/optimization_log.md).

The opt-in tiled causal attention path subsequently measured 171.43 ms median TTFT and 3019.99 prefill tokens/s for the same 512-token workload. Its same-binary control measured 195.99 ms and 2639.37 tokens/s. Both passed the golden generation gate. See [P12](../benchmarks/optimization_log.md) for trial data and context.

The eight-warp Q4_K/Q6_K launch and fused decode residual/RMS experiments passed their correctness checks but did not improve median decode throughput in their respective comparisons. Both remain disabled behind build flags. See [D05 and D06](../benchmarks/optimization_log.md) for measurements.
