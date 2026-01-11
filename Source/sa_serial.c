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
 * @file sa_serial.c
 *
 * @brief This file contains the C code to build the suffix array with serial code, the implementation of compare_suffixArrays(for qsort), longest_common_prefix, and longest_repeated_substring functions.
 *
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 * 
 */
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include "sa_serial.h"


// funzione ausiliaria per il confronto degli array dei suffissi
static inline int r1_inline(const int *rank, int i, int h, int n) {
    return (i + h < n) ? (rank[i + h] + 1) : 0; // chiavi in [0..n]
}

static void radix_sort_pairs(int *SA, int *tmpSA,
                             const int *rank, int n, int h,
                             int *cnt, int K_r1, int K_r0)
{
    // ---- pass 1: per secondo componente r1(i) ∈ [0..K_r1-1]
    memset(cnt, 0, (size_t)K_r1 * sizeof *cnt);
    for (int i = 0; i < n; ++i) ++cnt[r1_inline(rank, SA[i], h, n)];
    int sum = 0;
    for (int k = 0; k < K_r1; ++k) { 
        int c = cnt[k]; 
        cnt[k] = sum + c; 
        sum += c; 
    }
    for (int i = n - 1; i >= 0; --i) {
        int idx = SA[i];
        int key = r1_inline(rank, idx, h, n);
        tmpSA[--cnt[key]] = idx;
    }

    // ---- pass 2: per primo componente rank[i] ∈ [0..K_r0-1]
    memset(cnt, 0, (size_t)K_r0 * sizeof *cnt);
    for (int i = 0; i < n; ++i) ++cnt[rank[tmpSA[i]]];
    sum = 0;
    for (int k = 0; k < K_r0; ++k) { 
        int c = cnt[k]; 
        cnt[k] = sum + c; 
        sum += c; 
    }
    for (int i = n - 1; i >= 0; --i) {
        int idx = tmpSA[i];
        int key = rank[idx];
        SA[--cnt[key]] = idx; 
    }
}
int *build_suffix_array_sequential(const unsigned char* s, int n) {
    if (!s || n <= 0) return NULL;

    int *SA       = (int*)malloc((size_t)n * sizeof *SA);
    int *rank     = (int*)malloc((size_t)n * sizeof *rank);
    int *tmp_rank = (int*)malloc((size_t)n * sizeof *tmp_rank);
    int *tmpSA    = (int*)malloc((size_t)n * sizeof *tmpSA);

    int cnt_cap   = (n + 1 > 256) ? (n + 1) : 256;
    int *cnt      = (int*)malloc((size_t)cnt_cap * sizeof *cnt);
    if (!SA || !rank || !tmp_rank || !tmpSA || !cnt) {
        free(SA); free(rank); free(tmp_rank); free(tmpSA); free(cnt);
        errno = ENOMEM; 
        return NULL;
    }

    for (int i = 0; i < n; ++i) {
        SA[i]   = i;
        rank[i] = (int)(unsigned char)s[i]; 
    }

    int R = 256; // range corrente dei rank[i]
    for (int h = 1; h < n; h <<= 1) {
        // K_r1 = n+1 dato che r1 ∈ [0..n]
        // K_r0 = R (range dei rank correnti)
        radix_sort_pairs(SA, tmpSA, rank, n, h, cnt, /*K_r1=*/n+1, /*K_r0=*/R);

        // ricalcolo classi
        tmp_rank[SA[0]] = 0;
        int classes = 0;
        for (int k = 1; k < n; ++k) {
            int i = SA[k], j = SA[k-1];
            if (rank[i] != rank[j] ||
                r1_inline(rank, i, h, n) != r1_inline(rank, j, h, n)) {
                ++classes;
            }
            tmp_rank[i] = classes;
        }

        // swap rank buffers
        int *sw = rank; rank = tmp_rank; tmp_rank = sw;
        R = classes + 1;               // nuovo range 0..R-1

        if (R == n) break;             // tutti distinti
    }

    free(tmp_rank);
    free(tmpSA);
    free(cnt);
    free(rank);
    return SA;
}

void build_lcp(const unsigned char* s, int n, const int* SA, int* LCP) {
    if (!s || n <= 0 || !SA || !LCP) return;
    int* rank = (int*)malloc((size_t)n * sizeof(int));
    if (!rank) return;
    for (int i = 0; i < n; ++i) rank[SA[i]] = i;
    int k = 0;
    for (int i = 0; i < n; ++i) {
        int r = rank[i];
        if (r == 0) {
            LCP[0] = 0;
            k = 0;
            continue;
        }
        int j = SA[r - 1];
        while (i + k < n && j + k < n && s[i + k] == s[j + k]) ++k;
        LCP[r] = k;
        if (k) --k;
    }
    free(rank);
}

int longest_repeated_substring(const unsigned char* s, int n,
                               const int* SA, const int* LCP,
                               int* best_pos, int* best_len)
{
    (void)s;
    if (!SA || !LCP || n <= 0 || !best_pos || !best_len) return 0;

    int maxLen = 0;
    int pos = -1;

    for (int i = 1; i < n; ++i) {
        int l = LCP[i];
        if (l > maxLen) {
            maxLen = l;
            // prende la posizione più piccola tra i due suffissi coinvolti
            pos = (SA[i] < SA[i-1]) ? SA[i] : SA[i-1];
        } else if (l == maxLen && l > 0) {
            // a parità di max, stabilizza scegliendo la posizione minima globale
            int cand = (SA[i] < SA[i-1]) ? SA[i] : SA[i-1];
            if (pos == -1 || cand < pos) pos = cand;
        }
    }

    *best_pos = pos;
    *best_len = maxLen;
    return (maxLen > 0);
}
