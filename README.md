# Parallel Music Spectral Decomposition with MPI and CUDA

## 1. Purpose of the Project
The goal of our final project is to create and benchmark a **distributed hybrid MPI & CUDA Non-Negative Matrix Factorization (NMF)** system on the AiMOS supercomputer. The main deliverable is a system that decomposes large audio music datasets into core sound patterns (pitches, chords, and instrument tones) and identifies when each sound bite plays in the timeline. From a High-Performance Computing (HPC) perspective, this project measures and analyzes bottlenecks in a tightly coupled, iterative machine learning workload across AiMOS's IBM POWER9 CPUs, NVIDIA V100 GPUs, the InfiniBand interconnect, and parallel storage tiers, using those findings as performance metrics.


## 2. Implementation Plan

### Step 1: Offline Data Preparation
* Extract magnitude spectrograms from a music dataset (e.g., Free Music Archive) using Python (`librosa`).
* Concatenate or tile the spectrograms along the time axis into a single flat `float32` binary matrix $V \in \mathbb{R}_+^{F \times T}$ (e.g., $F = 2048$ frequency bins, $T = 1{,}048{,}576$ time frames, ~8 GB) and transfer it to AiMOS.

### Step 2: Parallel Data Ingestion & Checkpointing (MPI I/O)
* Partition the matrix $V$ **column-wise** across $P$ MPI ranks so each rank $p$ owns a local time slice $V_p \in \mathbb{R}_+^{F \times T_p}$ and its corresponding local activation matrix $H_p \in \mathbb{R}_+^{K \times T_p}$.
* Read each rank's assigned slice simultaneously at startup using collective `MPI_File_read_at_all`.
* Periodically checkpoint the updated dictionary $W$ and activations $H_p$ using `MPI_File_write_at_all`.

### Step 3: Tightly Coupled NMF Algorithm (MPI + CUDA)
* Replicate the compact shared dictionary $W \in \mathbb{R}_+^{F \times K}$ (e.g., $K = 64$) across all ranks.
* In each iteration of the Multiplicative Update (MU) loop:
  1. **Local $H_p$ update:** Each rank updates its local $H_p$ using $W$ and $V_p$ (no network communication).
  2. **Global $W$ sync:** Each rank computes its partial matrix products $V_p H_p^T$ and $H_p H_p^T$, then executes two `MPI_Allreduce` calls across all ranks to sum them globally before updating $W$.
* Build **two compute backends** sharing the same MPI communication and I/O structure:
  * **MPI-Only (POWER9 CPU):** Dense matrix multiplications (GEMM) via OpenBLAS or tiled C loops, plus C loops for element-wise updates.
  * **Hybrid MPI+CUDA (V100 GPU):** Assign 1 MPI rank per V100 GPU (up to 6 GPUs per AiMOS DCS node). Keep $V_p$, $H_p$, and $W$ resident in the V100's 32 GB HBM, execute GEMMs with `cuBLAS` (`cublasSgemm`), and use custom CUDA kernels for element-wise multiply/divide and epsilon clamping.

### Step 4: Cycle-Accurate Profiling (`clock_now()`)
* Instrument every phase of the loop with the POWER9 512 MHz `clock_now()` cycle counter to record exact timings for:
  * **Compute time:** GEMM and element-wise kernels.
  * **Communication time:** `MPI_Allreduce` and host-device transfers (if not using CUDA-aware MPI).
  * **I/O time:** `MPI_File_read_at_all` and `MPI_File_write_at_all`.

---

## 3. Experimental & Scaling Plan

| Experiment | Configuration | Metrics & Graphs |
| :--- | :--- | :--- |
| **1. Correctness & Convergence** | Serial CPU vs. MPI-Only vs. Hybrid MPI+CUDA on a small matrix (~100 MB) for 50–100 iterations. | Frobenius norm reconstruction error $\|V - WH\|_F$ per iteration to verify identical convergence across all versions. |
| **2. CPU vs. GPU Speedup** | 1 AiMOS node: MPI-only across POWER9 CPU cores (1, 6, 20, 40 ranks) vs. Hybrid MPI+CUDA across V100 GPUs (1 to 6 GPUs). | Runtime per iteration and speedup factor of V100 GPUs over POWER9 CPUs on the same workload. |
| **3. Strong Scaling** | **Fixed total problem size** ($F = 2048$, $T = 1{,}048{,}576$, $K = 64$, ~8 GB). Scale across 1, 2, 4, 6, 12, and 24 GPUs (1 to 4 nodes), plus equivalent CPU node runs. | Speedup ($T_1 / T_P$) and parallel efficiency vs. ideal linear scaling to identify where `MPI_Allreduce` limits scaling. |
| **4. Weak Scaling** | **Fixed work per rank/GPU** ($T_p = 131{,}072$ frames / ~1 GB per GPU). Scale total $T$ proportionally from 1 GPU (1 GB) up to 24 GPUs (24 GB). | Runtime per iteration vs. GPU/node count (ideal = flat horizontal line) to isolate how `MPI_Allreduce` latency grows with node count. |
| **5. Parallel MPI I/O (GPFS vs. NVMe)** | Collective read of $V$ and checkpoint write of $H_p$ across increasing MPI rank counts on shared **GPFS scratch** vs. **node-local 1.6 TB NVMe SSD**. | Aggregate read/write bandwidth (GB/s) vs. rank count, comparing GPFS contention against local NVMe throughput. |
| **6. Overhead Breakdown** | Extracted from `clock_now()` across all strong and weak scaling runs. | Stacked bar chart showing the exact percentage of time spent in **Compute**, **MPI Communication**, and **MPI I/O** as rank count scales. |

## Bibliography

1. M. Defferrard, K. Benzi, P. Vandergheynst, and X. Bresson, “FMA: A Dataset for Music Analysis,” *arXiv:1612.01840 [cs]*, Sep. 2017, Accessed: Nov. 28, 2026. [Online]. Available: https://arxiv.org/abs/1612.01840
2. C. Févotte, N. Bertin, and J.-L. Durrieu, “Nonnegative Matrix Factorization With the Itakura-Saito Divergence: With Application to Music Analysis,” *Neural Computation*, vol. 21, no. 3, pp. 793–830, Mar. 2009, doi: [10.1162/neco.2008.04-08-771](https://doi.org).
3. R. Kannan, G. Ballard, and H. Park, “A High-Performance Parallel Algorithm for Nonnegative Matrix Factorization,” *ACM SIGPLAN Notices*, vol. 51, no. 8, pp. 1–11, Feb. 2016, doi: [10.1145/3016078.2851152](https://doi.org).
4. R. Kannan, G. Ballard, and H. Park, “MPI-FAUN: An MPI-Based Framework for Alternating-Updating Nonnegative Matrix Factorization,” *IEEE Transactions on Knowledge and Data Engineering*, vol. 30, no. 3, pp. 544–558, Mar. 2018, doi: [10.1109/tkde.2017.2767592](https://doi.org).
5. O. Kogiou, H. Devarajan, C. Wang, W. Yu, and K. Mohror, “Understanding Highly Configurable Storage for Diverse Workloads,” in *2024 IEEE International Conference on Cluster Computing Workshops (CLUSTER Workshops)*, IEEE, Sep. 2024, pp. 96–103. Accessed: Nov. 28, 2026. [Online]. Available: https://ieeexplore.ieee.org/document/10740901
6. D. D. Lee and H. S. Seung, “Learning the Parts of Objects by Non-Negative Matrix Factorization,” *Nature*, vol. 401, no. 6755, pp. 788–791, Oct. 1999, doi: [10.1038/44565](https://doi.org).
7. E. Mejía-Roa, D. Tabas-Madrid, J. Setoain, C. García, F. Tirado, and A. Pascual-Montano, “NMF-mGPU: Non-Negative Matrix Factorization on multi-GPU Systems,” *BMC Bioinformatics*, vol. 16, no. 1, Art. no. 43, Feb. 2015, doi: [10.1186/s12859-015-0485-4](https://doi.org).
8. K. Schulze-Forster, G. Richard, L. Kelley, C. S. J. Doire, and R. Badeau, “Unsupervised Music Source Separation Using Differentiable Parametric Source Models,” *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 31, pp. 1276–1289, 2023, doi: [10.1109/taslp.2023.3252272](https://doi.org).
9. Y. Soh, R. Kannan, P. Sao, and J. Choi, “Accelerated Constrained Sparse Tensor Factorization on Massively Parallel Architectures,” *Proceedings of the 53rd International Conference on Parallel Processing*, pp. 107–116, Aug. 2024, doi: [10.1145/3673038.3673128](https://doi.org).
10. R. Thakur, W. Gropp, and E. Lusk, “Data Sieving and Collective I/O in ROMIO,” Aug. 1998. Accessed: Nov. 28, 2026. [Online]. Available: https://digital.library.unt.edu/ark:/67531/metadc722449/m2/1/high_res_d/775250.pdf
