#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "clockcycle.h"

#define EPSILON 1.0e-8f

static void die(MPI_Comm comm, const char *msg) {
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) fprintf(stderr, "error: %s\n", msg);
    MPI_Abort(comm, 1);
}

static void *xcalloc(size_t count, size_t size, MPI_Comm comm) {
    void *p = calloc(count, size);
    if (!p) die(comm, "out of memory");
    return p;
}

static inline size_t idx(size_t r, size_t c, size_t cols) {
    return r * cols + c;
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
    if (MPI_File_open(comm, path, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS)
        die(comm, "could not create input file");
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_FLOAT, &ftype);
    MPI_Type_commit(&ftype);
    MPI_File_set_size(file, (MPI_Offset)f * (MPI_Offset)t * (MPI_Offset)sizeof(float));

    float *v = xcalloc((size_t)f * (size_t)local_t, sizeof(float), comm);
    for (int i = 0; i < f; ++i)
        for (int j = 0; j < local_t; ++j)
            v[idx(i, j, local_t)] = 0.05f + (float)((i * 13 + (start + j) * 7) % 100) / 100.0f;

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
    if (MPI_File_open(comm, path, MPI_MODE_RDONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS)
        die(comm, "could not open input file");
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_FLOAT, &ftype);
    MPI_Type_commit(&ftype);
    MPI_File_set_view(file, 0, MPI_FLOAT, ftype, "native", MPI_INFO_NULL);
    if (MPI_File_read_all(file, v, f * local_t, MPI_FLOAT, MPI_STATUS_IGNORE) != MPI_SUCCESS)
        die(comm, "could not read input file");
    MPI_File_close(&file);
    MPI_Type_free(&ftype);
}

/* Collectively write distributed H (K x T) so every rank writes non-overlapping slices. */
static void write_checkpoint_h(const char *prefix, const float *h, int k, int t,
                               int start, int local_t, int iter, MPI_Comm comm) {
    char filename[1024];
    snprintf(filename, sizeof(filename), "%s_H.%04d.bin", prefix, iter);
    MPI_File file;
    MPI_Datatype ftype;
    int sizes[2] = {k, t}, subsizes[2] = {k, local_t}, starts[2] = {0, start};
    if (MPI_File_open(comm, filename, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS)
        die(comm, "could not create H checkpoint");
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

    const char *input = NULL, *output = "ckpt";
    int f = 512, t = 8192, k = 32, iterations = 20, checkpoint = 0, generate = 0;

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
    if (!input) die(comm, "missing --input <path>");

    int start, local_t;
    partition_columns(t, ranks, rank, &start, &local_t);

    size_t v_elems = (size_t)f * (size_t)local_t;
    size_t h_elems = (size_t)k * (size_t)local_t;
    size_t w_elems = (size_t)f * (size_t)k;
    size_t g_elems = (size_t)k * (size_t)k;

    float *v = xcalloc(v_elems, sizeof(float), comm);
    float *h = xcalloc(h_elems, sizeof(float), comm);
    float *w = xcalloc(w_elems, sizeof(float), comm);
    float *num_h = xcalloc(h_elems, sizeof(float), comm);
    float *den_h = xcalloc(h_elems, sizeof(float), comm);
    float *gram_w = xcalloc(g_elems, sizeof(float), comm);
    float *w_num_loc = xcalloc(w_elems, sizeof(float), comm);
    float *w_num_glb = xcalloc(w_elems, sizeof(float), comm);
    float *gram_h_loc = xcalloc(g_elems, sizeof(float), comm);
    float *gram_h_glb = xcalloc(g_elems, sizeof(float), comm);

    if (generate) generate_input(input, f, t, start, local_t, comm);

    MPI_Barrier(comm);
    uint64_t t0 = clock_now();
    read_input(input, v, f, t, start, local_t, comm);
    uint64_t io_read_ticks = clock_now() - t0;

    for (int i = 0; i < f; ++i)
        for (int j = 0; j < k; ++j)
            w[idx(i, j, k)] = 0.1f + (float)((i + j + 1) % 17) / 17.0f;
    for (size_t i = 0; i < h_elems; ++i) h[i] = 0.5f;

    uint64_t compute_ticks = 0, comm_ticks = 0, io_write_ticks = 0;
    MPI_Barrier(comm);
    uint64_t loop_start = clock_now();

    for (int iter = 1; iter <= iterations; ++iter) {
        uint64_t c0 = clock_now();

        /* 1. Precompute G_W = W^T * W (K x K) once per iteration */
        memset(gram_w, 0, g_elems * sizeof(float));
        for (int i = 0; i < f; ++i) {
            for (int a = 0; a < k; ++a) {
                float wia = w[idx(i, a, k)];
                for (int c = 0; c < k; ++c)
                    gram_w[idx(a, c, k)] += wia * w[idx(i, c, k)];
            }
        }

        /* 2. num_H = W^T * V_p (K x local_t) */
        memset(num_h, 0, h_elems * sizeof(float));
        for (int i = 0; i < f; ++i) {
            for (int a = 0; a < k; ++a) {
                float wia = w[idx(i, a, k)];
                for (int b = 0; b < local_t; ++b)
                    num_h[idx(a, b, local_t)] += wia * v[idx(i, b, local_t)];
            }
        }

        /* 3. den_H = G_W * H_p (K x local_t) */
        memset(den_h, 0, h_elems * sizeof(float));
        for (int a = 0; a < k; ++a) {
            for (int c = 0; c < k; ++c) {
                float gac = gram_w[idx(a, c, k)];
                for (int b = 0; b < local_t; ++b)
                    den_h[idx(a, b, local_t)] += gac * h[idx(c, b, local_t)];
            }
        }

        /* 4. Update H_p */
        for (size_t i = 0; i < h_elems; ++i)
            h[i] *= num_h[i] / fmaxf(den_h[i], EPSILON);

        /* 5. Local partial products: V_p * H_p^T and H_p * H_p^T */
        memset(w_num_loc, 0, w_elems * sizeof(float));
        for (int i = 0; i < f; ++i) {
            for (int a = 0; a < k; ++a) {
                float sum = 0.0f;
                for (int b = 0; b < local_t; ++b)
                    sum += v[idx(i, b, local_t)] * h[idx(a, b, local_t)];
                w_num_loc[idx(i, a, k)] = sum;
            }
        }

        memset(gram_h_loc, 0, g_elems * sizeof(float));
        for (int a = 0; a < k; ++a) {
            for (int c = 0; c < k; ++c) {
                float sum = 0.0f;
                for (int b = 0; b < local_t; ++b)
                    sum += h[idx(a, b, local_t)] * h[idx(c, b, local_t)];
                gram_h_loc[idx(a, c, k)] = sum;
            }
        }
        compute_ticks += clock_now() - c0;

        /* 6. Global MPI_Allreduce */
        uint64_t m0 = clock_now();
        MPI_Allreduce(w_num_loc, w_num_glb, f * k, MPI_FLOAT, MPI_SUM, comm);
        MPI_Allreduce(gram_h_loc, gram_h_glb, k * k, MPI_FLOAT, MPI_SUM, comm);
        comm_ticks += clock_now() - m0;

        /* 7. Update W */
        uint64_t c1 = clock_now();
        for (int i = 0; i < f; ++i) {
            for (int a = 0; a < k; ++a) {
                float d = 0.0f;
                for (int c = 0; c < k; ++c)
                    d += w[idx(i, c, k)] * gram_h_glb[idx(c, a, k)];
                w[idx(i, a, k)] *= w_num_glb[idx(i, a, k)] / fmaxf(d, EPSILON);
            }
        }
        compute_ticks += clock_now() - c1;

        /* 8. Optional collective checkpoint */
        if (checkpoint > 0 && (iter % checkpoint == 0 || iter == iterations)) {
            uint64_t w0 = clock_now();
            write_checkpoint_h(output, h, k, t, start, local_t, iter, comm);
            io_write_ticks += clock_now() - w0;
        }
    }

    uint64_t total_ticks = clock_now() - loop_start;

    if (rank == 0) {
        double v_gb = ((double)f * (double)t * sizeof(float)) / 1e9;
        double rd_s = ticks_to_sec(io_read_ticks);
        printf("CPU_NMF ranks=%d F=%d T=%d K=%d iters=%d\n", ranks, f, t, k, iterations);
        printf("io_read_s=%.6f read_bw_GBs=%.3f\n", rd_s, rd_s > 0 ? v_gb / rd_s : 0.0);
        printf("compute_s=%.6f comm_s=%.6f io_write_s=%.6f total_loop_s=%.6f\n",
               ticks_to_sec(compute_ticks), ticks_to_sec(comm_ticks),
               ticks_to_sec(io_write_ticks), ticks_to_sec(total_ticks));
    }

    free(v); free(h); free(w); free(num_h); free(den_h);
    free(gram_w); free(w_num_loc); free(w_num_glb);
    free(gram_h_loc); free(gram_h_glb);
    MPI_Finalize();
    return 0;
}