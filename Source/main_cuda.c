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
 * @file main_cuda.c
 *
 * @brief Main source file for CUDA-based suffix array construction.
 *
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 *
 */
#define _POSIX_C_SOURCE 200112L  
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include "sa_cuda.h"
#include "sa_serial.h"

// Lettura del file in memoria
static unsigned char* read_all(const char* path, int* n_out) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long L = ftell(f);
    if (L < 0) { fclose(f); return NULL; }
    rewind(f);
    unsigned char* buf = (unsigned char*)malloc((size_t)L);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)L, f);
    fclose(f);
    if (rd != (size_t)L) { free(buf); return NULL; }
    *n_out = (int)L;
    return buf;
}

// Definizione del timer
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Uso: %s <file.txt> [--print]\n", argv[0]);
        return 1;
    }

    bool print_arrays = (argc >= 3 && strcmp(argv[2], "--print") == 0);

    int n = 0;
    unsigned char* S = read_all(argv[1], &n);
    if (!S) {
        fprintf(stderr, "Errore: lettura file '%s'\n", argv[1]);
        return 2;
    }
    printf("Input: %s (%d bytes)\n", argv[1], n);

    // Allocazione di SA e LCP
    int* SA = (int*)malloc((size_t)n * sizeof(int));
    int* LCP = (int*)malloc((size_t)n * sizeof(int));
    if (!SA || !LCP) {
        fprintf(stderr, "malloc fallita\n");
        free(S);
        if (SA) free(SA);
        if (LCP) free(LCP);
        return 3;
    }

    // Costruzione SA su GPU
    float sa_gpu_ms = 0.0f;
    printf("Costruzione SA su GPU...\n");
    double t0 = now_sec();
    int rc = sa_build_cuda(S, n, SA, &sa_gpu_ms);
    double t1 = now_sec();
    if (rc != 0) {
        fprintf(stderr, "sa_build_cuda: errore (rc=%d)\n", rc);
        free(S); free(SA); free(LCP);
        return 4;
    }
    double sa_total_sec = t1 - t0;
    printf("SA costruito in %.6f s (GPU core time: %.6f s)\n",
           sa_total_sec, sa_gpu_ms * 1e-3);

    printf("Build_SA_total_sec=%.6f\n", sa_total_sec);
    printf("Build_SA_GPU_core_sec=%.6f\n", sa_gpu_ms * 1e-3);

    // Uso delle funzioni seriali per LCP e LRS
    build_lcp(S, n, SA, LCP);

    if (print_arrays && n <= 32) { //controllo print_arrays
        printf("SA: ");
        for (int i = 0; i < n; ++i) printf("%d ", SA[i]);
        printf("\n");
        printf("LCP: ");  //  stampa LCP
        for (int i = 0; i < n; ++i) printf("%d ", LCP[i]);
        printf("\n");
    }

    int pos = 0, len = 0;
    longest_repeated_substring(S, n, SA, LCP, &pos, &len);

    // Stampa LRS
    printf("LRS: len=%d, pos=%d\n", len, pos);
    if (len > 0) {
        int show = (len > 200) ? 200 : len;
        printf("LRS_text(max200)=");
        for (int i = 0; i < show; ++i) {
            unsigned char c = S[pos + i];
            if (c == '\n' || c == '\r' || c == '\t') c = ' ';
            if (c < 32 || c > 126) c = '.';
            putchar((int)c);
        }
        putchar('\n');
    }

    // Cleanup
    free(LCP);
    free(S);
    free(SA);
    return 0;
}