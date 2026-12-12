[README (1).md](https://github.com/user-attachments/files/36267029/README.1.md)
# GPU-Accelerated Cell Counting for High-Throughput Microscopy Images

This project counts cells in fluorescence microscopy images and speeds up the heaviest data-parallel stage, a **9×9 Gaussian blur**, on an NVIDIA T4 GPU. The same blur is written three ways, in **OpenACC**, **CUDA Python (Numba)** and **CUDA C/C++**, and each version is compared with a single-threaded C baseline.

Course project for **COE 506: GPU Programming and Architecture**, KFUPM (instructor: Dr. Ayaz ul Hassan Khan).

## Key results

| | |
|---|---|
| **342×** | fastest kernel speedup over the CPU (CUDA C naive) |
| **192×** | best end-to-end speedup (CUDA C + pinned memory + 4 streams) |
| **~82%** | share of GPU time spent copying data before the transfer optimizations |
| **0.26 cells** | mean absolute counting error per image |

![Speedup over CPU](figures/fig2_speedup.png)

## Pipeline

![Pipeline](figures/fig1_pipeline.png)

Load → **Gaussian blur (GPU)** → threshold → opening → distance transform → watershed → count.

Profiling the serial pipeline with Nsight Systems showed that loading, blurring and the distance transform take about 81% of the run time. I chose the blur for the GPU because every output pixel can be computed on its own (81 multiply-adds per pixel, about 72 million pixels across 200 images).

## Implementations

| Version | Main idea |
|---|---|
| **Serial C** | Baseline: loops over images, rows and columns. |
| **OpenACC** | The same C loops plus 4 directives: `data` region, `parallel loop collapse(3)`, `loop seq`. The same source also builds for multicore CPU. |
| **Numba naive / tiled** | `@cuda.jit` kernels with one thread per pixel. The tiled version loads a 24×24 tile (16×16 block plus a 4-pixel halo) into shared memory. |
| **CUDA C naive / tiled** | The same kernels in C, with the filter weights in `__constant__` memory. |
| **CUDA C + pinned + streams** | `cudaMallocHost` pinned buffers, with the 200 images split into 4 streams so copying overlaps with computing. |

## Results

200 images of 520×696 pixels on a Google Colab T4. Each time is the average of 5 runs after a warm-up.

| Version | Kernel (ms) | End-to-end (ms) | Kernel speedup | End-to-end speedup |
|---|---:|---:|---:|---:|
| Serial C (CPU) | – | 6,942 | – | 1.0× |
| OpenACC multicore | – | 7,029 | – | 1.0× |
| OpenACC GPU | 31.0 | 159.7 | 224× | 43× |
| Numba naive | 35.4 | 187.6 | 196× | 37× |
| Numba tiled | 42.2 | 198.6 | 164× | 35× |
| **CUDA C naive** | **20.3** | 150.7 | **342×** | 46× |
| CUDA C tiled | 27.7 | 157.9 | 251× | 44× |
| CUDA C tiled + pinned | – | 68.5 | – | 101× |
| **CUDA C tiled + pinned + 4 streams** | – | **36.1** | – | **192×** |

Every GPU output matches the CPU output, with a maximum absolute error below 6×10⁻⁷.

### Data movement is the bottleneck

![Time breakdown](figures/fig3_breakdown.png)

Once the kernel is fast, most of the time goes into copying images between the CPU and the GPU. Pinned memory and 4 streams cut the end-to-end time from 158 ms to 36 ms without changing the kernel:

![Transfer optimizations](figures/fig4_transfers.png)

### Findings

- **OpenACC** gave a 224× kernel speedup with only 4 directives. It took the least effort for a large gain.
- **Numba** was the fastest version to write, but its kernels ran about 1.5–1.75× slower than the same designs in CUDA C.
- **CUDA C** gave the most control and the best result.
- **Shared-memory tiling was slower than the naive kernel on the T4.** The T4's L1 cache already reuses the neighbouring pixels, while tiling adds the cost of loading the halo and waiting at the barrier. Measuring each optimization showed this; assuming tiling helps would have missed it.

## How to run

1. Open `cell_counting_gpu.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. The notebook compiles the C, OpenACC and CUDA versions, runs every benchmark, and writes `results.csv`.

## Dataset

[BBBC005](https://bbbc.broadinstitute.org/BBBC005) from the Broad Bioimage Benchmark Collection: 19,200 synthetic fluorescent cell images, where the true cell count is written in each file name (Ljosa et al., *Nature Methods*, 2012).

## Repository contents

```
cell_counting_gpu.ipynb   # all code: serial C, OpenACC, Numba, CUDA C, benchmarks, cell counting
results.csv               # raw timing results
figures/                  # charts used in this README and the report
report.pdf                # full project report
```

## Future work

- Process the full 19,200-image dataset on multiple GPUs with SLURM.
- Move more pipeline stages to the GPU so the images are copied only once.
- Test on real microscopy images, where cells touch and overlap.
