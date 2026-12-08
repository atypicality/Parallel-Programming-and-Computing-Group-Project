#include <mpi.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "clockcycle.h"

#define EPSILON 1.0e-8f

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)st); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

__global__ void mul_div_update_kernel(float *target, const float *num, const float *den, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float d = den[idx];
        target[idx] *= num[idx] / (d > EPSILON ? d : EPSILON);
    }
}

static void partition_columns(int total, int ranks, int rank, int *start, int *count) {
    int base = total / ranks;
    int rem = total % ranks;
    *count = base + (rank < rem ? 1 : 0);
    *start = rank * base + (rank < rem ? rank : rem);
}

static void generate_input(const char *path, int f, int t, int start, int local_t, MPI_Comm comm) {
    MPI_File file;
    MPI_Datatype ftype;
    int sizes[2] = {f, t}, subsizes[2] = {f, local_t}, starts[2] = {0, start};
    if (MPI_File_open(comm, path, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS) {
        fprintf(stderr, "MPI-IO error: could not create input file %s\\n", path);
        MPI_Abort(comm, 1);
    }
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_FLOAT, &ftype);
    MPI_Type_commit(&ftype);
    MPI_File_set_size(file, (MPI_Offset)f * (MPI_Offset)t * (MPI_Offset)sizeof(float));

    float *v = (float *)calloc((size_t)f * (size_t)local_t, sizeof(float));
    for (int i = 0; i < f; ++i)
        for (int j = 0; j < local_t; ++j)
            v[(size_t)i * local_t + j] = 0.05f + (float)((i * 13 + (start + j) * 7) % 100) / 100.0f;

    MPI_File_set_view(file, 0, MPI_FLOAT, ftype, "native", MPI_INFO_NULL);
    MPI_File_write_all(file, v, f * local_t, MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&file);
    MPI_Type_free(&ftype);
    free(v);
}

static void read_input(const char *path, float *v, int f, int t, int start, int local_t, MPI_Comm comm) {
    MPI_File file;
    MPI_Datatype ftype;
    int sizes[2] = {f, t}, subsizes[2] = {f, local_t}, starts[2] = {0, start};
    if (MPI_File_open(comm, path, MPI_MODE_RDONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS) {
        fprintf(stderr, "MPI-IO error: could not open input file %s\\n", path);
        MPI_Abort(comm, 1);
    }
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_FLOAT, &ftype);
    MPI_Type_commit(&ftype);
    MPI_File_set_view(file, 0, MPI_FLOAT, ftype, "native", MPI_INFO_NULL);
    MPI_File_read_all(file, v, f * local_t, MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&file);
    MPI_Type_free(&ftype);
}

static void write_checkpoint_h(const char *prefix, const float *h, int k, int t,
                               int start, int local_t, int iter, MPI_Comm comm) {
    char filename[1024];
    snprintf(filename, sizeof(filename), "%s_H.%04d.bin", prefix, iter);
    MPI_File file;
    MPI_Datatype ftype;
    int sizes[2] = {k, t}, subsizes[2] = {k, local_t}, starts[2] = {0, start};
    if (MPI_File_open(comm, filename, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS) {
        fprintf(stderr, "MPI-IO error: could not create checkpoint %s\\n", filename);
        MPI_Abort(comm, 1);
    }
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_FLOAT, &ftype);
    MPI_Type_commit(&ftype);
    MPI_File_set_size(file, (MPI_Offset)k * (MPI_Offset)t * (MPI_Offset)sizeof(float));
    MPI_File_set_view(file, 0, MPI_FLOAT, ftype, "native", MPI_INFO_NULL);
    MPI_File_write_all(file, h, k * local_t, MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&file);
    MPI_Type_free(&ftype);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, ranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);

    /* Bind each MPI rank to a distinct V100 GPU on the node */
    MPI_Comm local_comm;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local_comm);
    int local_rank;
    MPI_Comm_rank(local_comm, &local_rank);
    int num_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    if (num_gpus < 1) {
        fprintf(stderr, "CUDA error: no visible GPU for MPI rank %d\\n", rank);
        MPI_Abort(comm, 1);
    }
    CUDA_CHECK(cudaSetDevice(local_rank % num_gpus));
    MPI_Comm_free(&local_comm);

    const char *input = NULL, *output = "ckpt";
    int f = 2048, t = 131072, k = 64, iterations = 50, checkpoint = 0, generate = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--input") && i + 1 < argc) input = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
        else if (!strcmp(argv[i], "--f") && i + 1 < argc) f = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--t") && i + 1 < argc) t = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iterations = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--checkpoint") && i + 1 < argc) checkpoint = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--generate")) generate = 1;
    }
    if (!input) {
        if (rank == 0) fprintf(stderr, "error: missing --input <path>\n");
        MPI_Abort(comm, 1);
    }

    int start, local_t;
    partition_columns(t, ranks, rank, &start, &local_t);

    size_t v_elems = (size_t)f * (size_t)local_t;
    size_t h_elems = (size_t)k * (size_t)local_t;
    size_t w_elems = (size_t)f * (size_t)k;
    size_t g_elems = (size_t)k * (size_t)k;

    float *h_v = (float *)calloc(v_elems, sizeof(float));
    float *h_h = (float *)calloc(h_elems, sizeof(float));
    float *h_w = (float *)calloc(w_elems, sizeof(float));
    float *h_wnum_loc = (float *)calloc(w_elems, sizeof(float));
    float *h_wnum_glb = (float *)calloc(w_elems, sizeof(float));
    float *h_gh_loc   = (float *)calloc(g_elems, sizeof(float));
    float *h_gh_glb   = (float *)calloc(g_elems, sizeof(float));

    if (generate) generate_input(input, f, t, start, local_t, comm);

    MPI_Barrier(comm);
    uint64_t t0 = clock_now();
    read_input(input, h_v, f, t, start, local_t, comm);
    uint64_t io_read_ticks = clock_now() - t0;

    for (int i = 0; i < f; ++i)
        for (int j = 0; j < k; ++j)
            h_w[(size_t)i * k + j] = 0.1f + (float)((i + j + 1) % 17) / 17.0f;
    for (size_t i = 0; i < h_elems; ++i) h_h[i] = 0.5f;

    /* Allocate GPU buffers */
    float *d_v, *d_h, *d_w, *d_num_h, *d_den_h, *d_gram_w, *d_w_num, *d_w_den, *d_gram_h;
    CUDA_CHECK(cudaMalloc(&d_v, v_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h, h_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_h, h_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_den_h, h_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gram_w, g_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_num, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_den, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gram_h, g_elems * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_v, h_v, v_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h, h_h, h_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w, w_elems * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const float one = 1.0f, zero = 0.0f;
    const int threads = 256;
    const int blocks_h = (int)((h_elems + threads - 1) / threads);
    const int blocks_w = (int)((w_elems + threads - 1) / threads);

    uint64_t compute_ticks = 0, comm_ticks = 0, io_write_ticks = 0;
    MPI_Barrier(comm);
    uint64_t loop_start = clock_now();

    for (int iter = 1; iter <= iterations; ++iter) {
        uint64_t c0 = clock_now();

        /* 1. num_H = W^T * V_p (row-major -> col-major: V_cm * W_cm^T) */
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                 local_t, k, f, &one,
                                 d_v, local_t, d_w, k, &zero, d_num_h, local_t));

        /* 2. gram_W = W^T * W (K x K) */
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                 k, k, f, &one,
                                 d_w, k, d_w, k, &zero, d_gram_w, k));

        /* 3. den_H = gram_W * H_p */
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 local_t, k, k, &one,
                                 d_h, local_t, d_gram_w, k, &zero, d_den_h, local_t));

        /* 4. Update H_p on GPU */
        mul_div_update_kernel<<<blocks_h, threads>>>(d_h, d_num_h, d_den_h, h_elems);

        /* 5. Local partial products: w_num = V_p * H_p^T and gram_H = H_p * H_p^T */
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 k, f, local_t, &one,
                                 d_h, local_t, d_v, local_t, &zero, d_w_num, k));

        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 k, k, local_t, &one,
                                 d_h, local_t, d_h, local_t, &zero, d_gram_h, k));

        CUDA_CHECK(cudaDeviceSynchronize());
        compute_ticks += clock_now() - c0;

        /* 6. Host staging + MPI_Allreduce */
        uint64_t m0 = clock_now();
        CUDA_CHECK(cudaMemcpy(h_wnum_loc, d_w_num, w_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_gh_loc, d_gram_h, g_elems * sizeof(float), cudaMemcpyDeviceToHost));

        MPI_Allreduce(h_wnum_loc, h_wnum_glb, f * k, MPI_FLOAT, MPI_SUM, comm);
        MPI_Allreduce(h_gh_loc, h_gh_glb, k * k, MPI_FLOAT, MPI_SUM, comm);

        CUDA_CHECK(cudaMemcpy(d_w_num, h_wnum_glb, w_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gram_h, h_gh_glb, g_elems * sizeof(float), cudaMemcpyHostToDevice));
        comm_ticks += clock_now() - m0;

        /* 7. w_den = W * gram_H_global, then update W */
        uint64_t c1 = clock_now();
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 k, f, k, &one,
                                 d_gram_h, k, d_w, k, &zero, d_w_den, k));

        mul_div_update_kernel<<<blocks_w, threads>>>(d_w, d_w_num, d_w_den, w_elems);
        CUDA_CHECK(cudaDeviceSynchronize());
        compute_ticks += clock_now() - c1;

        /* 8. Optional collective checkpoint of H_p */
        if (checkpoint > 0 && (iter % checkpoint == 0 || iter == iterations)) {
            uint64_t w0 = clock_now();
            CUDA_CHECK(cudaMemcpy(h_h, d_h, h_elems * sizeof(float), cudaMemcpyDeviceToHost));
            write_checkpoint_h(output, h_h, k, t, start, local_t, iter, comm);
            io_write_ticks += clock_now() - w0;
        }
    }

    uint64_t total_ticks = clock_now() - loop_start;

    if (rank == 0) {
        /* Save final dictionary matrix W next to the H checkpoints */
        CUDA_CHECK(cudaMemcpy(h_w, d_w, w_elems * sizeof(float), cudaMemcpyDeviceToHost));
        char w_filename[1024];
        snprintf(w_filename, sizeof(w_filename), "%s_W.bin", output);
        FILE *fw = fopen(w_filename, "wb");
        if (fw) {
            fwrite(h_w, sizeof(float), w_elems, fw);
            fclose(fw);
        }

        double v_gb = ((double)f * (double)t * sizeof(float)) / 1e9;
        double rd_s = ticks_to_sec(io_read_ticks);
        printf("CUDA_NMF ranks=%d F=%d T=%d K=%d iters=%d\n", ranks, f, t, k, iterations);
        printf("io_read_s=%.6f read_bw_GBs=%.3f\n", rd_s, rd_s > 0 ? v_gb / rd_s : 0.0);
        printf("compute_s=%.6f comm_s=%.6f io_write_s=%.6f total_loop_s=%.6f\n",
               ticks_to_sec(compute_ticks), ticks_to_sec(comm_ticks),
               ticks_to_sec(io_write_ticks), ticks_to_sec(total_ticks));
    }

    cublasDestroy(handle);
    cudaFree(d_v); cudaFree(d_h); cudaFree(d_w);
    cudaFree(d_num_h); cudaFree(d_den_h); cudaFree(d_gram_w);
    cudaFree(d_w_num); cudaFree(d_w_den); cudaFree(d_gram_h);
    free(h_v); free(h_h); free(h_w);
    free(h_wnum_loc); free(h_wnum_glb); free(h_gh_loc); free(h_gh_glb);
    MPI_Finalize();
    return 0;
}