/*
 * V3: skip-gram with negative sampling on the GPU, one warp per center word,
 * with SHARED NEGATIVES.
 *
 * Like V2 (with atomic updates), but the 5 negative words are drawn only ONCE per
 * center word, and all pairs of this center word use the same 5 negative words.
 * This is the idea of HogBatch. It saves a lot of memory traffic:
 *   - the vectors of the 5 negative words are loaded ONCE per center word, kept in
 *     registers for all its pairs, and written back ONCE (as the sum of all changes),
 *   - the center vector is loaded once and kept in registers as well,
 *   - only the vector of the real context word is loaded and written for every pair.
 * The 32 threads of a warp share the 100 numbers of every vector (4 numbers per
 * thread), and the dot products are added with a warp shuffle, as in V2.
 * Changes are written with atomicAdd, so that no update of another warp is lost.
 *
 * Input  (made by prepare.py):
 *   data/generated/vocab.txt   first line: number of words, then "word count" per line
 *   data/generated/corpus.bin  the training text as int word ids
 * Output:
 *   out/W.bin        the embedding matrix W (vocab_size x DIM floats)
 *   out/results.txt  one block with the settings and the training time is added
 *
 * Compile: nvcc -O3 -arch=sm_75 -o word2vector_v3 word2vector_v3.cu
 *          nvcc -O3 -arch=sm_75 -DNEGATIVE=15 -o word2vector_v3_k15 word2vector_v3.cu
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>

#define DIM        100       // D: length of each word vector
#define WINDOW     5         // m: max distance between center and context
#ifndef NEGATIVE
#define NEGATIVE   5         // K: shared negative words per center word (change with -DNEGATIVE=15)
#endif
#define EPOCHS     5         // how many times to read through the whole text
#define ALPHA      0.025f    // starting learning rate
#define TABLE_SIZE 10000000  // size of the negative-sampling table
#define BLOCK_SIZE 256       // threads per block (8 warps)
#define WARP       32        // threads of a warp
#define PER_LANE   ((DIM + WARP - 1) / WARP)   // numbers of a vector per thread: 4

// ---------------------------------------------------------------- CPU side

int vocab_size;         // number of different words
long long *counts;      // counts[i] = how often word i appears
int *tokens;            // the corpus as word ids
long long n_tokens;     // all words of the corpus, repeats included
float *W;               // center vectors,  vocab_size x DIM  (on the CPU)
float *C;               // context vectors, vocab_size x DIM  (on the CPU)
int *table;             // negative-sampling table            (on the CPU)

// Same random number generator as word2vec.c (used here only to start W)
unsigned long long random_state = 1;

unsigned long long next_random(void) {
    random_state = random_state * 25214903917ULL + 11;
    return random_state;
}

// Every CUDA call is checked, so that an error is shown and not ignored
void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        printf("CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

void load_vocab(const char *path) {
    FILE *f = fopen(path, "r");
    char word[1000];
    int i;

    if (f == NULL) { printf("cannot open %s\n", path); exit(1); }
    if (fscanf(f, "%d", &vocab_size) != 1) { printf("bad vocab file\n"); exit(1); }

    counts = (long long *)malloc(vocab_size * sizeof(long long));
    for (i = 0; i < vocab_size; i++) {
        if (fscanf(f, "%s %lld", word, &counts[i]) != 2) { printf("bad vocab file\n"); exit(1); }
    }
    fclose(f);
}

void load_corpus(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) { printf("cannot open %s\n", path); exit(1); }

    fseek(f, 0, SEEK_END);
    n_tokens = ftell(f) / sizeof(int);
    fseek(f, 0, SEEK_SET);

    tokens = (int *)malloc(n_tokens * sizeof(int));
    if ((long long)fread(tokens, sizeof(int), n_tokens, f) != n_tokens) { printf("bad corpus file\n"); exit(1); }
    fclose(f);
}

// Word i gets a share of the table proportional to counts[i]^0.75,
// so a random slot of the table is a random word for negative sampling.
void build_table(void) {
    double total = 0, cumulative = 0;
    int i, pos = 0, end;

    table = (int *)malloc(TABLE_SIZE * sizeof(int));
    for (i = 0; i < vocab_size; i++) total += pow(counts[i], 0.75);
    for (i = 0; i < vocab_size; i++) {
        cumulative += pow(counts[i], 0.75);
        end = (int)(cumulative / total * TABLE_SIZE);
        while (pos < end && pos < TABLE_SIZE) table[pos++] = i;
    }
    while (pos < TABLE_SIZE) table[pos++] = vocab_size - 1;
}

// ---------------------------------------------------------------- GPU side

// Mixes the bits of a number, so that nearby numbers give very different results.
// It is used to start the random number generator of every warp.
__device__ unsigned long long mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

// Same random number generator as the CPU. All 32 threads of a warp start with the
// same state and ask for numbers in the same order, so they all get the same numbers
// (the same window, the same negative words) without talking to each other.
__device__ unsigned long long gpu_random(unsigned long long *state) {
    *state = *state * 25214903917ULL + 11;
    return *state;
}

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Adds the values of the 32 threads of a warp. Every thread gets the sum.
// In every step a thread adds the value of the thread that is 16, 8, 4, 2, 1 places away.
__device__ float warp_sum(float x) {
    int offset;
    for (offset = WARP / 2; offset > 0; offset /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
}

// One target word (the real context word or a negative word) for the center word.
// wd: my numbers of the center vector, c: my numbers of the target vector (both in registers).
// The numbers beyond DIM are 0, so they change nothing.
// c is changed right away, and the total change of c is collected in dc.
// The change of the center vector is collected in grad.
__device__ __forceinline__ void step(float *wd, float *c, float *dc, float *grad, float label, float alpha) {
    float dot = 0, g;
    int i;

    #pragma unroll
    for (i = 0; i < PER_LANE; i++) dot += wd[i] * c[i];
    dot = warp_sum(dot);

    g = alpha * (label - sigmoid(dot));

    #pragma unroll
    for (i = 0; i < PER_LANE; i++) {
        grad[i] += g * c[i];          // uses the old target vector
        c[i] += g * wd[i];
        dc[i] += g * wd[i];
    }
}

// One warp = one center word. This is the loop body of B0's main(): the warp
// chooses a random window and trains the pair (center, context) for every context word.
__global__ void train_kernel(const int *tokens, long long n_tokens, float *W, float *C,
                             const int *table, int epoch, long long total_steps) {
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long t = id / WARP;          // my center word (the same for the 32 threads of a warp)
    int lane = (int)(id % WARP);      // my place in the warp, 0 .. 31
    long long j;
    int b, i, k, d, center, context;
    int neg[NEGATIVE];                // the negative words of this center word
    unsigned long long state;
    float alpha;
    float wd[PER_LANE], dw[PER_LANE];              // center vector, and its total change
    float grad[PER_LANE];                          // change of the center vector for one pair
    float cn[NEGATIVE][PER_LANE], dn[NEGATIVE][PER_LANE];   // negative vectors, and their total changes
    float cp[PER_LANE], dp[PER_LANE];              // context vector, and its change

    if (t >= n_tokens) return;

    // the same random number generator for all threads of the warp
    state = mix((unsigned long long)(t + 1) * 0x9E3779B97F4A7C15ULL + (unsigned long long)epoch);

    // learning rate falls linearly to (almost) 0, as in B0
    alpha = ALPHA * (1.0f - (float)((long long)epoch * n_tokens + t) / total_steps);
    if (alpha < ALPHA * 0.0001f) alpha = ALPHA * 0.0001f;

    // random window size between 1 and WINDOW, as in B0
    b = WINDOW - (int)((gpu_random(&state) >> 16) % WINDOW);

    // the negative words are drawn ONCE for the whole center word
    center = tokens[t];
    #pragma unroll
    for (k = 0; k < NEGATIVE; k++) neg[k] = table[(gpu_random(&state) >> 16) % TABLE_SIZE];

    // load my numbers of the center vector and of the negative vectors, once
    #pragma unroll
    for (i = 0; i < PER_LANE; i++) {
        d = lane + i * WARP;
        wd[i] = d < DIM ? W[(long long)center * DIM + d] : 0;
        dw[i] = 0;
        #pragma unroll
        for (k = 0; k < NEGATIVE; k++) {
            cn[k][i] = d < DIM ? C[(long long)neg[k] * DIM + d] : 0;
            dn[k][i] = 0;
        }
    }

    for (j = t - b; j <= t + b; j++) {
        if (j < 0 || j >= n_tokens || j == t) continue;
        context = tokens[j];

        // load the vector of the real context word
        #pragma unroll
        for (i = 0; i < PER_LANE; i++) {
            d = lane + i * WARP;
            cp[i] = d < DIM ? C[(long long)context * DIM + d] : 0;
            dp[i] = 0;
            grad[i] = 0;
        }

        step(wd, cp, dp, grad, 1, alpha);                  // the real context word
        #pragma unroll
        for (k = 0; k < NEGATIVE; k++) {
            if (neg[k] == context) continue;
            step(wd, cn[k], dn[k], grad, 0, alpha);        // the negative words
        }

        // write the change of the context vector, and change the center vector (in registers)
        #pragma unroll
        for (i = 0; i < PER_LANE; i++) {
            d = lane + i * WARP;
            if (d < DIM) atomicAdd(&C[(long long)context * DIM + d], dp[i]);
            wd[i] += grad[i];
            dw[i] += grad[i];
        }
    }

    // write the total changes of the center vector and of the negative vectors, once
    #pragma unroll
    for (i = 0; i < PER_LANE; i++) {
        d = lane + i * WARP;
        if (d < DIM) {
            atomicAdd(&W[(long long)center * DIM + d], dw[i]);
            #pragma unroll
            for (k = 0; k < NEGATIVE; k++) atomicAdd(&C[(long long)neg[k] * DIM + d], dn[k][i]);
        }
    }
}

// ---------------------------------------------------------------- main

int main(void) {
    long long i, total_steps;
    int epoch, blocks;
    int *d_tokens, *d_table;
    float *d_W, *d_C;
    cudaEvent_t start, stop;
    cudaDeviceProp prop;
    float ms;
    double seconds;
    char host[256], date[64];
    time_t now;
    FILE *f;

    load_corpus("data/generated/corpus.bin");
    load_vocab("data/generated/vocab.txt");
    build_table();
    printf("vocab %d words, corpus %lld tokens\n", vocab_size, n_tokens);

    // W: small random values, C: zeros (as in B0)
    W = (float *)malloc((long long)vocab_size * DIM * sizeof(float));
    C = (float *)malloc((long long)vocab_size * DIM * sizeof(float));
    for (i = 0; i < (long long)vocab_size * DIM; i++) {
        W[i] = ((next_random() & 0xFFFF) / 65536.0f - 0.5f) / DIM;
        C[i] = 0;
    }

    // Copy everything to the GPU. This is not counted in the training time.
    check(cudaMalloc(&d_tokens, n_tokens * sizeof(int)), "malloc tokens");
    check(cudaMalloc(&d_table, TABLE_SIZE * sizeof(int)), "malloc table");
    check(cudaMalloc(&d_W, (long long)vocab_size * DIM * sizeof(float)), "malloc W");
    check(cudaMalloc(&d_C, (long long)vocab_size * DIM * sizeof(float)), "malloc C");
    check(cudaMemcpy(d_tokens, tokens, n_tokens * sizeof(int), cudaMemcpyHostToDevice), "copy tokens");
    check(cudaMemcpy(d_table, table, TABLE_SIZE * sizeof(int), cudaMemcpyHostToDevice), "copy table");
    check(cudaMemcpy(d_W, W, (long long)vocab_size * DIM * sizeof(float), cudaMemcpyHostToDevice), "copy W");
    check(cudaMemcpy(d_C, C, (long long)vocab_size * DIM * sizeof(float), cudaMemcpyHostToDevice), "copy C");

    total_steps = EPOCHS * n_tokens;
    blocks = (int)((n_tokens * WARP + BLOCK_SIZE - 1) / BLOCK_SIZE);   // 32 threads per center word

    // The training time is measured with CUDA events on the GPU
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    check(cudaEventRecord(start), "event");

    for (epoch = 0; epoch < EPOCHS; epoch++) {
        train_kernel<<<blocks, BLOCK_SIZE>>>(d_tokens, n_tokens, d_W, d_C, d_table, epoch, total_steps);
        check(cudaGetLastError(), "kernel launch");
        check(cudaDeviceSynchronize(), "kernel run");
        printf("epoch %d done\n", epoch + 1);
        fflush(stdout);
    }

    check(cudaEventRecord(stop), "event");
    check(cudaEventSynchronize(stop), "event");
    check(cudaEventElapsedTime(&ms, start, stop), "event");
    seconds = ms / 1000.0;
    printf("training time: %.2f s\n", seconds);
    printf("throughput:    %.3f M words/s\n", total_steps / seconds / 1e6);

    // Copy the result back and save it
    check(cudaMemcpy(W, d_W, (long long)vocab_size * DIM * sizeof(float), cudaMemcpyDeviceToHost), "copy W back");
    f = fopen("out/W.bin", "wb");
    fwrite(W, sizeof(float), (long long)vocab_size * DIM, f);
    fclose(f);
    printf("saved out/W.bin\n");

    // Add this run to the shared results file
    check(cudaGetDeviceProperties(&prop, 0), "device properties");
    gethostname(host, sizeof(host));
    now = time(NULL);
    strftime(date, sizeof(date), "%b %d %H:%M", localtime(&now));

    f = fopen("out/results.txt", "a");
    fprintf(f, "=== word2vector_v3 | %s | host: %s | GPU: %s ===\n", date, host, prop.name);
    fprintf(f, "settings:   DIM=%d  WINDOW=%d  NEGATIVE=%d  EPOCHS=%d  tokens=%lld\n",
            DIM, WINDOW, NEGATIVE, EPOCHS, n_tokens);
    fprintf(f, "training:   %.2f s   (%.3f M words/s)\n", seconds, total_steps / seconds / 1e6);
    fclose(f);

    cudaFree(d_tokens);
    cudaFree(d_table);
    cudaFree(d_W);
    cudaFree(d_C);
    return 0;
}
