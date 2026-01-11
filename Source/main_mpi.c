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
 * @file main_mpi.c
 *
 * @brief Main program for MPI-based suffix array construction.
 *
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 *
 */
#define _FILE_OFFSET_BITS 64
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#include "sa_serial.h"  /* build_lcp, longest_repeated_substring */
#include "sa_mpi.h"     /* int* build_suffix_array_parallel(const unsigned char*, int, int, int); */

/* Lettura file su rank 0 e broadcast a tutti */
static unsigned char* load_and_bcast_text(const char* filename, int* n_out, MPI_Comm comm) {
    int rank; MPI_Comm_rank(comm, &rank);
    unsigned char* buf = NULL; 
    int n = 0;

    if (rank == 0) {
        FILE* f = fopen(filename, "rb");
        if (!f) {
            perror("fopen");
            n = -1;
        } else {
            if (fseek(f, 0, SEEK_END) != 0) {
                n = -1;
            } else {
                long sz = ftell(f);
                if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
                    n = -1;
                } else if (sz > INT_MAX) {
                    fprintf(stderr, "File troppo grande per int: %ld\n", sz);
                    n = -1;
                } else {
                    buf = (unsigned char*)malloc((size_t)sz);
                    if (!buf) {
                        n = -1;
                    } else {
                        size_t want = (size_t)sz;
                        size_t got  = fread(buf, 1, want, f);
                        n = (int)got;
                        if (got != want) {
                            fprintf(stderr, "Attenzione: letti %zu/%zu byte.\n", got, want);
                            /* se vuoi fallire qui: n = -1; */
                        }
                    }
                }
            }
            fclose(f);
        }
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, comm);
    if (n <= 0) {
        if (buf) free(buf);
        *n_out = 0;
        return NULL;
    }

    if (rank != 0) {
        buf = (unsigned char*)malloc((size_t)n);
        if (!buf) { *n_out = 0; return NULL; }
    }
    MPI_Bcast(buf, n, MPI_UNSIGNED_CHAR, 0, comm);
    *n_out = n;
    return buf;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1; 
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); 
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) fprintf(stderr, "Uso: %s <file_input> [--print]\n", argv[0]);
        MPI_Finalize(); 
        return 1;
    }
    const int print_arrays = (argc >= 3 && strcmp(argv[2], "--print") == 0);

    /* I/O condiviso */
    double t_io0 = MPI_Wtime();
    int n = 0;
    unsigned char* text = load_and_bcast_text(argv[1], &n, MPI_COMM_WORLD);

    int ok_local = (text != NULL && n > 0) ? 1 : 0;
    int ok_all = 0;
    MPI_Allreduce(&ok_local, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    double t_io1 = MPI_Wtime();

    if (!ok_all) {
        if (rank == 0) fprintf(stderr, "Errore nella lettura/allocazione del testo.\n");
        if (text) free(text);
        MPI_Finalize(); 
        return 1;
    }

    /* timing pulito della sola fase SA */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    /* CHIAMO DIRETTAMENTE LA VERSIONE MPI */
    int* SA = build_suffix_array_mpi(text, n, rank, size);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    if (rank == 0) {
        if (!SA) {
            fprintf(stderr, "Errore: SA NULL su root\n");
            free(text);
            MPI_Finalize();
            return 1;
        }
        printf("MPI_SA build in %.6f s | P=%d | n=%d\n", t1 - t0, size, n);
        printf("MPI_IO_sec=%.6f\n", t_io1 - t_io0);
        printf("MPI_Build_sec=%.6f\n", t1 - t0);
        printf("MPI_Total_sec=%.6f\n", (t1 - t0) + (t_io1 - t_io0));
        fflush(stdout);

        int* LCP = (int*)malloc((size_t)n * sizeof(int));
        if (!LCP) {
            fprintf(stderr, "Alloc LCP fallita\n");
            free(SA); free(text);
            MPI_Finalize(); 
            return 1;
        }
        build_lcp((const unsigned char*)text, n, SA, LCP);

        if (print_arrays) {
            printf("SA:  "); for (int i = 0; i < n; ++i) printf("%d ", SA[i]);  printf("\n");
            printf("LCP: "); for (int i = 0; i < n; ++i) printf("%d ", LCP[i]); printf("\n");
        }

        int pos, len;
        if (longest_repeated_substring(text, n, SA, LCP, &pos, &len)) {
            printf("LRS: pos=%d len=%d\n", pos, len);
            if (len > 0) {
                printf("Substring: \"");
                for (int i = 0; i < len; ++i) putchar(text[pos + i]);
                printf("\"\n");
            }
        } else {
            printf("Nessuna sottostringa ripetuta.\n");
        }

        free(LCP);
        free(SA);
    }

    free(text);
    MPI_Finalize();
    return 0;
}
