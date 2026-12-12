# Accelerating Word2Vec Skip-Gram Training on the GPU

This is my project for Computing for Data Science II (SNU, Fall 2026). I speed up the
training of word2vec (the skip-gram model with negative sampling) on the GPU. I first
wrote a sequential version in C (B0) and then four CUDA versions (V1 to V4), step by step.
Every version is trained on text8 and measured in two ways: by its training time and by
the quality of its word vectors (word analogy and WS-353).

## Results

All times are for 5 epochs of text8. B0 runs on the CPU of the class server, all other
versions on an NVIDIA TITAN RTX (compute node `a00`).

| Version | Idea | Time (s) | Speedup | Analogy | WS-353 |
|---|---|---:|---:|---:|---:|
| B0 | sequential C | 484.5 | 1 | 36.96% | 0.681 |
| V1 | one thread per center word | 22.8 | 21 | 34.3% | 0.611 |
| V2 | one warp per center word | 1.80 | 269 | 30.7% | 0.383 |
| V2 + atomics | V2 with `atomicAdd` for the updates | 2.08 | 233 | 36.8% | 0.689 |
| V3 | 5 shared negatives per center word | 0.69 | 702 | 26.1% | 0.668 |
| V4 | all loads of a pair first | 1.57 | 309 | 37.3% | 0.695 |
| V4, small table | V4 with a table that fits into the L2 cache | 1.42 | 341 | 36.6% | 0.693 |

V4 with the small table is the best version. It is 341 times faster than B0 and keeps the
quality of B0. V3 is even faster, but sharing the negative words costs quality.

## Files

| File | Content |
|---|---|
| `word2vector_seq.c` | B0, the sequential baseline in C |
| `word2vector_v1.cu` | V1, one thread per center word |
| `word2vector_v2.cu` | V2, one warp per center word |
| `word2vector_v2_atomic.cu` | V2 with atomic updates |
| `word2vector_v3.cu` | V3, shared negatives per center word |
| `word2vector_v4.cu` | V4, all loads of a pair first |
| `prepare.py` | turns a text file into the two input files of the trainers |
| `evaluate.py` | measures word analogy and WS-353 of the trained vectors |
| `plot.py` | draws the figures of the report into `figures/` |
| `data/text8` | the training text (the first 10^8 bytes of Wikipedia) |
| `data/questions-words.txt` | the word analogy questions |
| `data/ws353.csv` | the WS-353 word pairs with human scores |
| `data/generated/` | the output of `prepare.py`, already included |

Every trainer reads `data/generated/vocab.txt` and `data/generated/corpus.bin`. It writes
the trained vectors to `out/W.bin` and adds a block with its settings and training time
to `out/results.txt`. `evaluate.py` adds the quality numbers to the same file.

## Requirements

- `gcc` for B0 and `nvcc` (CUDA, I used 13.0) for the GPU versions
- an NVIDIA GPU. I compiled for the TITAN RTX (`-arch=sm_75`).
- Python 3 with numpy for `evaluate.py`, and matplotlib for `plot.py`

## How to Run

I ran everything on the class server. The GPU jobs are started with SLURM.

**1. Prepare the data.** The files in `data/generated/` are already in the repository,
so this step is only needed for another text.

```bash
python3 prepare.py data/text8
```

**2. Train B0.** It takes about 8 minutes on the CPU of the server.

```bash
gcc -O3 -march=native -o word2vector_seq word2vector_seq.c -lm
srun -p class2 -N 1 --gres=gpu:1 ./word2vector_seq
```

**3. Train a GPU version.** For example V4 with the small table:

```bash
nvcc -O3 -arch=sm_75 -DTABLE_SIZE=1000000 -o word2vector_v4_small word2vector_v4.cu
srun -p class2 -N 1 --gres=gpu:1 ./word2vector_v4_small
```

The other versions are compiled and started in the same way, for example
`nvcc -O3 -arch=sm_75 -o word2vector_v1 word2vector_v1.cu`. Two versions have options:

- V3 uses 5 shared negatives. With `-DNEGATIVE=10` or `-DNEGATIVE=15` it uses more.
- V4 uses a table of 10 million entries. With `-DTABLE_SIZE=1000000` it uses the small
  table of 1 million entries, which fits into the L2 cache.

**4. Measure the quality** of the last trained version. The last argument is only a
name for the block in `out/results.txt`.

```bash
python3 evaluate.py data/questions-words.txt data/ws353.csv v4_small
```

A run of V4 with the small table prints a training time of about 1.4 s and saves
`out/W.bin`. `evaluate.py` then prints about 36.6% for the word analogy and about 0.69
for WS-353.

## Profiling

I measured the roofline points with Nsight Compute. The command profiles one launch of
the kernel, which is one epoch:

```bash
srun -p class2 --gres=gpu:1 /usr/local/cuda/bin/ncu -k train_kernel --launch-count 1 \
  --clock-control none --metrics gpu__time_duration.sum,dram__bytes.sum,\
sm__sass_thread_inst_executed_op_fadd_pred_on.sum,\
sm__sass_thread_inst_executed_op_fmul_pred_on.sum,\
sm__sass_thread_inst_executed_op_ffma_pred_on.sum ./word2vector_v4
```

The FLOPs are fadd + fmul + 2 × ffma. Divided by `dram__bytes.sum` they give the
operational intensity, and divided by the time of the kernel they give the performance.

## Figures

```bash
python3 plot.py
```

This draws `figures/blazingtext.svg`, `figures/tradeoff.svg` and `figures/roofline.svg`.
The numbers in `plot.py` are typed in by hand from my measurements and from the
BlazingText paper.
