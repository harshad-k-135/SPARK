// Qwen 0.8B CUDA prefill and decode operations.
// Activations are contiguous [token][feature] rows. Decode uses one token,
// and batched elementwise kernels map grid.y to the prompt row.
// Reductions use 128 or 256 lanes to cover the native heads.
// DeltaNet state is [head][key channel][value channel].
R"CUDA(
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float silu(float x) { return x * sigmoid(x); }

__device__ float sum_block(float value, float* scratch) {
    int i = threadIdx.x;
    scratch[i] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (i < stride) scratch[i] += scratch[i + stride];
        __syncthreads();
    }
    float total = scratch[0];
    __syncthreads();
    return total;
}

extern "C" __global__ void rms(const float* in, const float* w, float* out,
                                 int width, float eps) {
    in += blockIdx.y * width;
    out += blockIdx.y * width;
    __shared__ float scratch[256];
    int lane = threadIdx.x;
    float total = 0;
    for (int i = lane; i < width; i += blockDim.x) total += in[i] * in[i];
    float scale = rsqrtf(sum_block(total, scratch) / width + eps);
    for (int i = lane; i < width; i += blockDim.x) out[i] = in[i] * scale * w[i];
}

extern "C" __global__ void residual(float* x, const float* y, int width) {
    x += blockIdx.y * width;
    y += blockIdx.y * width;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) x[i] += y[i];
}

// One 256-lane block updates the residual row and computes its RMS norm.
// The block covers the 1024-feature decode row with four elements per lane.
extern "C" __global__ void residual_rms(float* x, const float* y, const float* w,
                                         float* out, int width, float eps) {
    __shared__ float scratch[256];
    const int lane = threadIdx.x;
    float total = 0.f;
    for (int i = lane; i < width; i += blockDim.x) {
        const float value = x[i] + y[i];
        x[i] = value;
        total += value * value;
    }
    const float scale = rsqrtf(sum_block(total, scratch) / width + eps);
    for (int i = lane; i < width; i += blockDim.x) out[i] = x[i] * scale * w[i];
}

extern "C" __global__ void swiglu(float* gate, const float* up, int width) {
    gate += blockIdx.y * width;
    up += blockIdx.y * width;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) gate[i] = silu(gate[i]) * up[i];
}

extern "C" __global__ void convolve(float* qkv, float* history, const float* weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float* h = history + 3 * i;
    const float* w = weights + 4 * i;
    float x = qkv[i];
    qkv[i] = silu(h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + x * w[3]);
    h[0] = h[1]; h[1] = h[2]; h[2] = x;
}

extern "C" __global__ void delta(const float* qkv, const float* z, const float* alpha,
                                   const float* beta, const float* a, const float* bias,
                                   const float* weights, float* states, float* out, float eps) {
    __shared__ float scratch[128];
    __shared__ float normalized_k[128];
    __shared__ float normalized_q[128];
    int h = blockIdx.x, i = threadIdx.x;
    const float* q = qkv + h * 128;
    const float* k = q + 2048;
    const float* v = k + 2048;
    float* state = states + h * 128 * 128;
    const float q_norm = sum_block(q[i] * q[i], scratch);
    const float k_norm = sum_block(k[i] * k[i], scratch);
    normalized_q[i] = q[i] * rsqrtf(q_norm + eps) * rsqrtf(128.f);
    normalized_k[i] = k[i] * rsqrtf(k_norm + eps);
    __syncthreads();
    const float x = alpha[h] + bias[h];
    const float decay = expf(a[h] * (fmaxf(0.f, x) + log1pf(expf(-fabsf(x)))));
    float previous = 0;
    for (int j = 0; j < 128; ++j) {
        float decayed = state[j * 128 + i] * decay;
        state[j * 128 + i] = decayed;
        previous += normalized_k[j] * decayed;
    }
    float change = (v[i] - previous) * sigmoid(beta[h]);
    float result = 0;
    for (int j = 0; j < 128; ++j) {
        float next = state[j * 128 + i] + normalized_k[j] * change;
        state[j * 128 + i] = next;
        result += normalized_q[j] * next;
    }
    const float rms_value = sum_block(result * result, scratch);
    out[h * 128 + i] = result * rsqrtf(rms_value / 128.f + eps)
                       * weights[i] * silu(z[h * 128 + i]);
}

// Each channel owns its three-value history. 256 lanes cover a contiguous
// channel stripe and process positions in causal order inside the block.
extern "C" __global__ void prefill_convolve(float* qkv, float* history, const float* weights, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float* h = history + 3 * i;
    const float* w = weights + 4 * i;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int token = 0; token < count; ++token) {
        float x = qkv[token * 6144 + i];
        qkv[token * 6144 + i] = silu(h0 * w[0] + h1 * w[1] + h2 * w[2] + x * w[3]);
        h0 = h1; h1 = h2; h2 = x;
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

// One 128-thread block owns a recurrent head and processes positions in
// causal order. State layout is [head][key channel][value channel].
extern "C" __global__ void prefill_delta(const float* all_qkv, const float* all_z,
    const float* all_alpha, const float* all_beta, const float* a, const float* bias,
    const float* weights, float* states, float* all_out, float eps, int count) {
    __shared__ float scratch[128];
    __shared__ float normalized_k[128];
    __shared__ float normalized_q[128];
    int h = blockIdx.x, i = threadIdx.x;
    for (int token = 0; token < count; ++token) {
    const float* qkv = all_qkv + token * 6144;
    const float* z = all_z + token * 2048;
    const float* alpha = all_alpha + token * 16;
    const float* beta = all_beta + token * 16;
    float* out = all_out + token * 2048;
    const float* q = qkv + h * 128;
    const float* k = q + 2048;
    const float* v = k + 2048;
    float* state = states + h * 128 * 128;
    const float q_norm = sum_block(q[i] * q[i], scratch);
    const float k_norm = sum_block(k[i] * k[i], scratch);
    normalized_q[i] = q[i] * rsqrtf(q_norm + eps) * rsqrtf(128.f);
    normalized_k[i] = k[i] * rsqrtf(k_norm + eps);
    __syncthreads();
    const float x = alpha[h] + bias[h];
    const float decay = expf(a[h] * (fmaxf(0.f, x) + log1pf(expf(-fabsf(x)))));
    float previous = 0;
    for (int j = 0; j < 128; ++j) {
        float decayed = state[j * 128 + i] * decay;
        state[j * 128 + i] = decayed;
        previous += normalized_k[j] * decayed;
    }
    float change = (v[i] - previous) * sigmoid(beta[h]);
    float result = 0;
    for (int j = 0; j < 128; ++j) {
        float next = state[j * 128 + i] + normalized_k[j] * change;
        state[j * 128 + i] = next;
        result += normalized_q[j] * next;
    }
    const float rms_value = sum_block(result * result, scratch);
    out[h * 128 + i] = result * rsqrtf(rms_value / 128.f + eps)
                       * weights[i] * silu(z[h * 128 + i]);
    __syncthreads();
    }
}

extern "C" __global__ void norm_rope(float* values, const float* w, int stride,
                                       int position, float base, float eps, const int* cursor) {
    if (cursor) position = *cursor;
    position += blockIdx.y;
    values += blockIdx.y * gridDim.x * stride;
    __shared__ float scratch[256];
    __shared__ float rotated[256];
    int i = threadIdx.x;
    float* head = values + blockIdx.x * stride;
    const float x = head[i];
    const float scale = rsqrtf(sum_block(x * x, scratch) / 256.f + eps);
    rotated[i] = x * scale * w[i];
    __syncthreads();
    if (i < 32) {
        const float theta = position / powf(base, i / 32.f);
        const float c = cosf(theta), s = sinf(theta);
        head[i] = rotated[i] * c - rotated[i + 32] * s;
        head[i + 32] = rotated[i + 32] * c + rotated[i] * s;
    } else if (i >= 64) head[i] = rotated[i];
}

extern "C" __global__ void cache_kv(const float* k, const float* v, float* keys,
                                      float* values, int position, const int* cursor) {
    if (cursor) position = *cursor;
    position += blockIdx.y;
    k += blockIdx.y * 512;
    v += blockIdx.y * 512;
    int i = blockIdx.x * 256 + threadIdx.x;
    keys[position * 512 + i] = k[i];
    values[position * 512 + i] = v[i];
}

extern "C" __global__ void scores(const float* q, const float* keys, float* score,
                                    int length, int stride, const int* cursor) {
    if (cursor) length = *cursor + 1;
    __shared__ float scratch[256];
    int h = blockIdx.y, t = blockIdx.x, i = threadIdx.x;
    if (t >= length) return;
    float product = q[h * 512 + i] * keys[t * 512 + (h / 4) * 256 + i];
    float result = sum_block(product, scratch) / 16.f;
    if (i == 0) score[h * stride + t] = result;
}

extern "C" __global__ void read_attention(const float* q, const float* values,
                                            const float* score, float* out, int length,
                                            int stride, const int* cursor) {
    if (cursor) length = *cursor + 1;
    __shared__ float scratch[256];
    int h = blockIdx.x, i = threadIdx.x;
    const float* scores = score + h * stride;
    float highest = -3.402823466e+38F;
    for (int t = i; t < length; t += 256) highest = fmaxf(highest, scores[t]);
    scratch[i] = highest;
    __syncthreads();
    for (int half = 128; half; half /= 2) {
        if (i < half) scratch[i] = fmaxf(scratch[i], scratch[i + half]);
        __syncthreads();
    }
    highest = scratch[0];
    __syncthreads();
    float mass = 0;
    for (int t = i; t < length; t += 256) mass += expf(scores[t] - highest);
    mass = sum_block(mass, scratch);
    float total = 0;
    for (int t = 0; t < length; ++t)
        total += expf(scores[t] - highest) * values[t * 512 + (h / 4) * 256 + i];
    out[h * 256 + i] = total / mass * sigmoid(q[h * 512 + 256 + i]);
}

// Prefill grids map y to (prompt token, query head) for score computation
// and to prompt token for readout. Each 256-thread block handles one head
// or one key row. The 256 lanes match the Qwen head width.
extern "C" __global__ void prefill_scores(const float* q, const float* keys, float* score,
                                           int start, int stride) {
    const int token = blockIdx.y / 8, h = blockIdx.y % 8;
    const int t = blockIdx.x, i = threadIdx.x;
    if (t > start + token) return;
    __shared__ float scratch[256];
    float product = q[token * 4096 + h * 512 + i] * keys[t * 512 + (h / 4) * 256 + i];
    float result = sum_block(product, scratch) / 16.f;
    if (i == 0) score[(token * 8 + h) * stride + t] = result;
}

// Eight warps each reduce 32 features; one warp combines the eight
// partial sums. One 256-thread block produces one causal attention score.
extern "C" __global__ void prefill_scores_warp(const float* q, const float* keys, float* score,
                                                int start, int stride) {
    const int token = blockIdx.y / 8, h = blockIdx.y % 8;
    const int t = blockIdx.x, i = threadIdx.x;
    if (t > start + token) return;
    __shared__ float partial[8];
    float value = q[token * 4096 + h * 512 + i] * keys[t * 512 + (h / 4) * 256 + i];
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    if (i % 32 == 0) partial[i / 32] = value;
    __syncthreads();
    if (i < 32) {
        value = i < 8 ? partial[i] : 0.f;
        for (int offset = 16; offset; offset /= 2)
            value += __shfl_down_sync(0xffffffff, value, offset);
        if (i == 0) score[(token * 8 + h) * stride + t] = value / 16.f;
    }
}

extern "C" __global__ void prefill_read(const float* q, const float* values,
                                         const float* score, float* out, int start, int stride) {
    const int token = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const int length = start + token + 1;
    const float* row = score + (token * 8 + h) * stride;
    __shared__ float scratch[256];
    float highest = -3.402823466e+38F;
    for (int t = i; t < length; t += 256) highest = fmaxf(highest, row[t]);
    scratch[i] = highest;
    __syncthreads();
    for (int half = 128; half; half /= 2) {
        if (i < half) scratch[i] = fmaxf(scratch[i], scratch[i + half]);
        __syncthreads();
    }
    highest = scratch[0];
    __syncthreads();
    float mass = 0;
    for (int t = i; t < length; t += 256) mass += expf(row[t] - highest);
    mass = sum_block(mass, scratch);
    float total = 0;
    for (int t = 0; t < length; ++t)
        total += expf(row[t] - highest) * values[t * 512 + (h / 4) * 256 + i];
    out[token * 2048 + h * 256 + i] = total / mass * sigmoid(q[token * 4096 + h * 512 + 256 + i]);
}

// One 256-thread block handles one query/head. Eight warps score eight
// consecutive KV rows per tile; 256 lanes accumulate one output channel each.
// Eight rows balance parallel dot products against shared memory and barriers.
extern "C" __global__ void prefill_attention_tiled(const float* q, const float* keys,
                                                     const float* values, float* out, int start) {
    const int token = blockIdx.y, h = blockIdx.x, lane = threadIdx.x;
    const int warp = lane / 32, sublane = lane % 32;
    const int length = start + token + 1;
    const float* query = q + token * 4096 + h * 512;
    __shared__ float tile_scores[8];
    float maximum = -3.402823466e+38F, mass = 0.f, total = 0.f;
    for (int base = 0; base < length; base += 8) {
        const int position = base + warp;
        float score = 0.f;
        if (position < length) {
            const float* key = keys + position * 512 + (h / 4) * 256;
            for (int d = sublane; d < 256; d += 32) score += query[d] * key[d];
        }
        for (int offset = 16; offset; offset /= 2)
            score += __shfl_down_sync(0xffffffff, score, offset);
        if (sublane == 0) tile_scores[warp] = position < length ? score / 16.f : -3.402823466e+38F;
        __syncthreads();
        for (int j = 0; j < 8 && base + j < length; ++j) {
            const float next_maximum = fmaxf(maximum, tile_scores[j]);
            const float old_scale = expf(maximum - next_maximum);
            const float weight = expf(tile_scores[j] - next_maximum);
            total = total * old_scale + weight * values[(base + j) * 512 + (h / 4) * 256 + lane];
            mass = mass * old_scale + weight;
            maximum = next_maximum;
        }
        __syncthreads();
    }
    out[token * 2048 + h * 256 + lane] = total / mass * sigmoid(query[256 + lane]);
}

// Packed rows follow GGUF blocks. Each warp owns one output row, and four
// independent warps share a block. Thirty-two contiguous input lanes share
// K-quant scale metadata and avoid writing a dequantized matrix.
__device__ float block_half(const unsigned char* p) {
    unsigned short bits = p[0] | (p[1] << 8);
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
    return result;
}

__device__ float packed_value(const unsigned char* row, int pos, int type) {
    if (type == 8) {
        const auto* p = row + (pos / 32) * 34;
        return block_half(p) * (signed char)p[2 + pos % 32];
    }
    int item = pos % 256;
    if (type == 14) {
        const auto* p = row + (pos / 256) * 210;
        int section = item / 128, quarter = item / 32 % 4, lane = item % 32;
        int low = (p[section * 64 + quarter % 2 * 32 + lane] >> (4 * (quarter / 2))) & 15;
        int high = (p[128 + section * 32 + lane] >> (2 * quarter)) & 3;
        return block_half(p + 208) * (signed char)p[192 + item / 16] *
            ((low | (high << 4)) - 32);
    }
    const bool fifth = type == 13;
    const auto* p = row + (pos / 256) * (fifth ? 176 : 144);
    const auto* scale = p + 4;
    int group = item / 32, lane = item % 32;
    int ds = group < 4 ? (scale[group] & 63)
                       : ((scale[group + 4] & 15) | ((scale[group - 4] >> 6) << 4));
    int ms = group < 4 ? (scale[group + 4] & 63)
                       : ((scale[group + 4] >> 4) | ((scale[group] >> 6) << 4));
    const auto* bits = p + (fifth ? 48 : 16);
    int q = (bits[group / 2 * 32 + lane] >> (4 * (group % 2))) & 15;
    if (fifth) q |= ((p[16 + lane] >> group) & 1) << 4;
    return block_half(p) * ds * q - block_half(p + 2) * ms;
}

extern "C" __global__ void packed_matvec(const unsigned char* data, const float* x,
                                         float* y, int cols, int rows, int bytes, int type) {
    int lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= rows) return;
    const auto* row = data + static_cast<unsigned long long>(r) * bytes;
    float sum = 0;
    for (int i = lane; i < cols; i += 32) sum += packed_value(row, i, type) * x[i];
    for (int i = 16; i; i /= 2) sum += __shfl_down_sync(0xffffffff, sum, i);
    if (lane == 0) y[r] = sum;
}

// Four warps compute four Q6_K output rows. Within a 256-weight block,
// one lane owns one byte from each 32-byte low/high stripe. Reuse those
// bytes for four consecutive products while retaining FP32 sum order.
extern "C" __global__ void q6_block_matvec(const unsigned char* data, const float* x,
                                            float* y, int cols, int rows, int bytes) {
    const int lane = threadIdx.x % 32;
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= rows) return;
    const auto* row = data + static_cast<unsigned long long>(r) * bytes;
    float sum = 0;
    for (int block = 0; block < cols / 256; ++block) {
        const auto* p = row + block * 210;
        const float d = block_half(p + 208);
        #pragma unroll
        for (int section = 0; section < 2; ++section) {
            const int high = p[128 + section * 32 + lane];
            const int low[2] = {p[section * 64 + lane], p[section * 64 + 32 + lane]};
            #pragma unroll
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int scale = (signed char)p[192 + section * 8 + quarter * 2 + lane / 16];
                const int ql = (low[quarter % 2] >> (4 * (quarter / 2))) & 15;
                const int qh = (high >> (2 * quarter)) & 3;
                const int q = (ql | (qh << 4)) - 32;
                sum += (d * scale * q) * x[block * 256 + section * 128 + quarter * 32 + lane];
            }
        }
    }
    for (int i = 16; i; i /= 2) sum += __shfl_down_sync(0xffffffff, sum, i);
    if (lane == 0) y[r] = sum;
}

// Four or eight warps compute one Q4_K output row each. A lane reads one packed byte
// for two successive products, reusing the block multiplier and minimum.
extern "C" __global__ void q4_block_matvec(const unsigned char* data, const float* x,
                                            float* y, int cols, int rows, int bytes) {
    const int lane = threadIdx.x % 32;
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= rows) return;
    const auto* row = data + static_cast<unsigned long long>(r) * bytes;
    float sum = 0;
    for (int block = 0; block < cols / 256; ++block) {
        const auto* p = row + block * 144;
        const float d = block_half(p), minimum = block_half(p + 2);
        const auto* scales = p + 4;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int packed = p[16 + pair * 32 + lane];
            #pragma unroll
            for (int nibble = 0; nibble < 2; ++nibble) {
                const int group = pair * 2 + nibble;
                const int ds = group < 4 ? (scales[group] & 63)
                    : ((scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4));
                const int ms = group < 4 ? (scales[group + 4] & 63)
                    : ((scales[group + 4] >> 4) | ((scales[group] >> 6) << 4));
                const int q = (packed >> (4 * nibble)) & 15;
                sum += (d * ds * q - minimum * ms) * x[block * 256 + group * 32 + lane];
            }
        }
    }
    for (int i = 16; i; i /= 2) sum += __shfl_down_sync(0xffffffff, sum, i);
    if (lane == 0) y[r] = sum;
}

// One 256-lane block writes a contiguous stripe of an unpacked matrix row.
extern "C" __global__ void unpack_matrix(const unsigned char* data, float* output,
                                          int cols, int bytes, int type) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) {
        const auto* start = data + static_cast<unsigned long long>(row) * bytes;
        output[row * cols + i] = packed_value(start, i, type);
    }
}

__device__ unsigned short fp16_bits(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

// 256 lanes convert contiguous packed-matrix stripes and activation vectors
// for prompt GEMM. Quantized storage outside this scratch path stays packed.
extern "C" __global__ void unpack_matrix_half(const unsigned char* data, unsigned short* output,
                                               int cols, int bytes, int type) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) {
        const auto* start = data + static_cast<unsigned long long>(row) * bytes;
        output[row * cols + i] = fp16_bits(packed_value(start, i, type));
    }
}

extern "C" __global__ void to_half(const float* in, unsigned short* output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = fp16_bits(in[i]);
}

extern "C" __global__ void packed_embedding(const unsigned char* row, float* x, int type) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = packed_value(row, i, type);
}
)CUDA"
