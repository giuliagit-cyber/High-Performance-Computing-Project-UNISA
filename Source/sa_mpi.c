/* 
 * Course: High Performance Computing 2024/2025
 * Project: Final Project (MPI / CUDA)
 *
 * Student: [Minichiello Giulia]   [0622702127]     [g.minichiello9@studenti.unisa.it] 
 * Lecturer: [Moscato Francesco]    [fmoscato@unsa.it]
 * 
 * 
 * Copyright (C) 2025- All Rights Reserved
 *
 * This file is part of FinalProjectHPCGIULIAMINICHIELLO
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of 
 * the GNU General Public License as published by the Free Software Foundation, either version 
 * 3 of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; 
 * without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  
 * See the GNU General Public License for more details.
 *
 * TO see a copy of the GNU General Public License go to <http://www.gnu.org/licenses/>.
 * 
 */

/**
 *                                  REQUIREMENTS OF THE ASSIGNMENT 
 * 
 * Si realizzi una versione parallela in MPI ed una in CUDA dell'algoritmo di Manber-Myers per la soluzione del problema di trovare la massima sottostringa ripetuta in una stringa, utilizzando le tecniche di costruzione dei Suffix-arrays e Suffix-trees
 *
 * In particolare:
 * 1) si scelga in rete una versione sequenziale dell'algoritmo codificata in C o C++
 * 2) si provveda a generare stringhe in maniera opportuna per testare le implementazioni. Le stringhe generate devono occupare: 1Mbyte; 50MByte, 100MByte; 200MByte; 500MByte. Si testino quindi sia le versioni sequenziali che quelle parallelizzate CON LE STESSE STRINGHE (che si possono generare random, ma una volta generate, devono essere fissate su file e date in input alle versioni sequenziali e parallele).
 * 3) Si realizzi una versione parallelizzata con MPI ed una parallelizzata con CUDA
 * 4) Si effettuano i confronti e le valutazioni di performance come illustrato durante il corso e riportato sulla piattaforma di e-learning.
 *
 * @file sa_mpi.c
 *
 * @brief This file contains the C code to build the suffix array with MPI
 * 
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 * 
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sa_mpi.h"

/* util */
static inline int r1_inline(const int *rank, int i, int h, int n) {
    return (i + h < n) ? (rank[i + h] + 1) : 0;  /* sentinella 0 */
}

/* radix sort locale su coppie (r0, r1)
   K_r1 = n+1 (0..n), K_r0 = R (0..R-1) */
static void radix_sort_chunk(int *SA_chunk, int chunk_size,
                             const int *rank_global, int h, int n,
                             int *tmpSA, int *cnt, int K_r1, int K_r0)
{
    /* Pass 1: per seconda componente  */
    memset(cnt, 0, (size_t)K_r1 * sizeof *cnt);
    for (int i = 0; i < chunk_size; ++i) {
        int key = r1_inline(rank_global, SA_chunk[i], h, n);
        ++cnt[key];
    }
    int sum = 0;
    for (int k = 0; k < K_r1; ++k) { int c = cnt[k]; cnt[k] = sum + c; sum += c; }
    for (int i = chunk_size - 1; i >= 0; --i) {
        int idx = SA_chunk[i];
        int key = r1_inline(rank_global, idx, h, n);
        tmpSA[--cnt[key]] = idx;
    }

    /* Pass 2: per prima componente */
    memset(cnt, 0, (size_t)K_r0 * sizeof *cnt);
    for (int i = 0; i < chunk_size; ++i) ++cnt[rank_global[tmpSA[i]]];
    sum = 0;
    for (int k = 0; k < K_r0; ++k) { 
        int c = cnt[k]; 
        cnt[k] = sum + c; 
        sum += c; 
    }
    for (int i = chunk_size - 1; i >= 0; --i) {
        int idx = tmpSA[i];
        int key = rank_global[idx];
        SA_chunk[--cnt[key]] = idx;
    }
}

/* merge k-way con min-heap sul master */
typedef struct { 
    int idx;
    int chunk; 
} HeapNode;

static inline int pair_less(int a, int b, const int *rank, int h, int n) {
    int ra = rank[a], rb = rank[b];
    if (ra != rb) return ra < rb;
    int r1a = r1_inline(rank, a, h, n);
    int r1b = r1_inline(rank, b, h, n);
    return r1a < r1b;
}
static inline void heap_swap(HeapNode *H, int i, int j) {
     HeapNode t=H[i];
     H[i]=H[j]; 
     H[j]=t;
}

static void heap_sift_down(HeapNode *H, int heap_size, const int *rank, int h, int n) {
    int i = 0;
    while (1) {
        int l = 2*i+1, r = 2*i+2, m = i;
        if (l < heap_size && pair_less(H[l].idx, H[m].idx, rank, h, n)) m = l;
        if (r < heap_size && pair_less(H[r].idx, H[m].idx, rank, h, n)) m = r;
        if (m == i) break;
        heap_swap(H, i, m); i = m;
    }
}
static void heap_sift_up(HeapNode *H, int i, const int *rank, int h, int n) {
    while (i > 0) {
        int p = (i-1)/2;
        if (!pair_less(H[i].idx, H[p].idx, rank, h, n)) break;
        heap_swap(H, i, p); i = p;
    }
}

static void merge_sorted_chunks_heap(int **chunks, const int *chunk_sizes, int k,
                                     int *result, int total,
                                     const int *rank, int h, int n)
{
    int *pos = (int*)calloc((size_t)k, sizeof *pos);
    if (!pos) { 
        fprintf(stderr, "OOM merge pos\n"); 
        MPI_Abort(MPI_COMM_WORLD, 1); 
    }

    HeapNode *H = (HeapNode*)malloc((size_t)k * sizeof *H);
    if (!H) { 
        fprintf(stderr, "OOM merge heap\n"); 
        MPI_Abort(MPI_COMM_WORLD, 1); 
    }
    int heap_size = 0;

    for (int c = 0; c < k; ++c) {
        if (chunk_sizes[c] > 0) {
            H[heap_size].idx   = chunks[c][0];
            H[heap_size].chunk = c;
            heap_sift_up(H, heap_size, rank, h, n);
            ++heap_size;
        }
    }

    for (int out = 0; out < total; ++out) {
        result[out] = H[0].idx;
        int c = H[0].chunk;
        if (++pos[c] < chunk_sizes[c]) {
            H[0].idx = chunks[c][pos[c]];
            heap_sift_down(H, heap_size, rank, h, n);
        } else {
            H[0] = H[heap_size - 1];
            --heap_size;
            if (heap_size > 0) heap_sift_down(H, heap_size, rank, h, n);
        }
    }

    free(H);
    free(pos);
}

/* Costruttore SA in MPI */
int *build_suffix_array_mpi(const unsigned char* s, int n,
                            int rank_proc, int size)
{
    if (!s || n <= 0) return NULL;

    /* rank condivisi su tutti i processi */
    int *rank = (int*)malloc((size_t)n * sizeof *rank);
    int *tmp_rank = (int*)malloc((size_t)n * sizeof *tmp_rank);
    if (!rank || !tmp_rank) { free(rank); free(tmp_rank); return NULL; }

    if (rank_proc == 0) {
        for (int i = 0; i < n; ++i) rank[i] = (int)(unsigned char)s[i];
    }
    MPI_Bcast(rank, n, MPI_INT, 0, MPI_COMM_WORLD);

    /* partizione fissa */
    const int chunk_base = n / size;
    const int remainder  = n % size;
    const int my_chunk_size = chunk_base + (rank_proc < remainder ? 1 : 0);
    const int my_start = rank_proc * chunk_base + (rank_proc < remainder ? rank_proc : remainder);

    /* recvcounts/displs su root */
    int *recvcounts = NULL, *displs = NULL;
    if (rank_proc == 0) {
        recvcounts = (int*)malloc((size_t)size * sizeof *recvcounts);
        displs     = (int*)malloc((size_t)size * sizeof *displs);
        if (!recvcounts || !displs) {
            free(recvcounts);
            free(displs);
            free(rank);
            free(tmp_rank);
            return NULL;
        }
        for (int p = 0; p < size; ++p) recvcounts[p] = chunk_base + (p < remainder ? 1 : 0);
        displs[0] = 0;
        for (int p = 1; p < size; ++p) displs[p] = displs[p-1] + recvcounts[p-1];
    }

    /* buffer locali */
    size_t alloc_sz = (size_t)(my_chunk_size > 0 ? my_chunk_size : 1);
    int *my_SA = (int*)malloc(alloc_sz * sizeof *my_SA);
    int *tmpSA = (int*)malloc(alloc_sz * sizeof *tmpSA);
    if (my_chunk_size > 0 && (!my_SA || !tmpSA)) {
        free(my_SA);
        free(tmpSA);
        free(rank);
        free(tmp_rank);
        if (rank_proc == 0) { 
            free(recvcounts); 
            free(displs); 
        }
        return NULL;
    }
    for (int i = 0; i < my_chunk_size; ++i) my_SA[i] = my_start + i;

    int R = 256;                         /* range iniziale rank */
    int cnt_cap = (n + 1 > R) ? (n + 1) : R;
    int *cnt = (int*)malloc((size_t)cnt_cap * sizeof *cnt);
    if (!cnt) {
        free(my_SA); 
        free(tmpSA); 
        free(rank); 
        free(tmp_rank);
        if (rank_proc == 0) { 
            free(recvcounts); 
            free(displs); 
        }
        return NULL;
    }

    int *SA_global = NULL;
    int *gather_buf = NULL;
    if (rank_proc == 0) {
        SA_global  = (int*)malloc((size_t)n * sizeof *SA_global);
        gather_buf = (int*)malloc((size_t)n * sizeof *gather_buf);
        if (!SA_global || !gather_buf) {
            free(SA_global); 
            free(gather_buf);
            free(cnt); 
            free(my_SA); 
            free(tmpSA); 
            free(rank); 
            free(tmp_rank);
            free(recvcounts); 
            free(displs);
            return NULL;
        }
    }

    for (int h = 1; h < n; h <<= 1) {
        /* --- 1) sort locale per coppie --- */
        int need = (n + 1 > R) ? (n + 1) : R;          /* max(n+1, R) */
        if (cnt_cap < need) {
            int *nc = (int*)realloc(cnt, (size_t)need * sizeof *cnt);
            if (!nc) { 
                fprintf(stderr, "OOM cnt\n"); 
                MPI_Abort(MPI_COMM_WORLD, 1); 
            }
            cnt = nc; cnt_cap = need;
        }
        radix_sort_chunk(my_SA, my_chunk_size, rank, h, n, tmpSA, cnt, /*K_r1=*/n+1, /*K_r0=*/R);

        /* --- 2) gather su root --- */
        if (rank_proc == 0) {
            MPI_Gatherv(my_SA, my_chunk_size, MPI_INT,
                        gather_buf, recvcounts, displs, MPI_INT,
                        0, MPI_COMM_WORLD);
        } else {
            MPI_Gatherv(my_SA, my_chunk_size, MPI_INT,
                        NULL, NULL, NULL, MPI_INT,
                        0, MPI_COMM_WORLD);
        }

        /* --- 3) merge k-way (min-heap) su root --- */
        if (rank_proc == 0) {
            int **chunks = (int**)malloc((size_t)size * sizeof *chunks);
            if (!chunks) { 
                fprintf(stderr, "OOM chunks\n"); 
                MPI_Abort(MPI_COMM_WORLD, 1); 
            }
            for (int p = 0; p < size; ++p) chunks[p] = gather_buf + displs[p];

            merge_sorted_chunks_heap(chunks, recvcounts, size, SA_global, n, rank, h, n);
            free(chunks);

            /* --- 4) ricalcolo classi --- */
            int classes = 0;
            tmp_rank[SA_global[0]] = 0;
            for (int k = 1; k < n; ++k) {
                int i = SA_global[k], j = SA_global[k-1];
                if (rank[i] != rank[j] ||
                    r1_inline(rank, i, h, n) != r1_inline(rank, j, h, n)) {
                    ++classes;
                }
                tmp_rank[i] = classes;
            }
            R = classes + 1;
        }

        /* --- 5) broadcast nuovi rank e R --- */
        MPI_Bcast(tmp_rank, n, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&R, 1, MPI_INT, 0, MPI_COMM_WORLD);

        /* swap rank buffers */
        int *sw = rank; rank = tmp_rank; tmp_rank = sw;

        if (R == n) break;  /* ordine finale raggiunto */

        /* --- 6) scatter della nuova SA --- */
        if (rank_proc == 0) {
            MPI_Scatterv(SA_global, recvcounts, displs, MPI_INT,
                         my_SA, my_chunk_size, MPI_INT,
                         0, MPI_COMM_WORLD);
        } else {
            MPI_Scatterv(NULL, NULL, NULL, MPI_INT,
                         my_SA, my_chunk_size, MPI_INT,
                         0, MPI_COMM_WORLD);
        }
    }

    /* cleanup; SA */
    free(cnt);
    free(tmp_rank);
    free(rank);
    free(tmpSA);
    free(my_SA);

    if (rank_proc == 0) {
        free(gather_buf);
        free(recvcounts);
        free(displs);
        return SA_global;
    } else {
        if (recvcounts) free(recvcounts);
        if (displs)     free(displs);
        return NULL;
    }
}
