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
 * @file main_sequential.c
 *
 * @brief Main program for sequential suffix array construction.
 *
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <locale.h>
#include "sa_serial.h"   


// funzione di supporto: tempo in secondi 
static inline double now_sec(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
#endif
}

// carico l'intero file in memoria
unsigned char* load_file(const char* filename, int* file_length) {
    FILE* file = fopen(filename, "rb");
    if (!file) return NULL;

    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    rewind(file);

    if (file_size <= 0) { fclose(file); return NULL; }

    unsigned char* buffer = malloc(file_size + 1);
    if (!buffer) { fclose(file); return NULL; }

    *file_length = fread(buffer, 1, file_size, file);
    fclose(file);

    buffer[*file_length] = '\0';
    return buffer;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Uso: %s <file_input> [--print]\n", argv[0]);
        return 1;
    }
    double t_total0 = now_sec();
    int print_arrays = (argc >= 3 && strcmp(argv[2], "--print") == 0);

    int n = 0;
    unsigned char* text = load_file(argv[1], &n);
    if (!text) {
        fprintf(stderr, "Errore: impossibile leggere il file '%s'\n", argv[1]);
        return 1;
    }

    printf("Lunghezza input: %d byte\n", n);
    double t0=0, t1=0;
    // Costruisci SA
    t0 = now_sec();
    int* SA = build_suffix_array_sequential(text, n);
    t1 = now_sec();
    if (!SA) {
        fprintf(stderr, "Errore: costruzione SA fallita\n");
        free(text);
        return 1;
    }
    printf("SA costruito in %.6f s\n", (t1 - t0));

    // Costruisci LCP
    int* LCP = (int*)malloc((size_t)n * sizeof(int));
    if (!LCP) { perror("malloc"); free(SA); free(text); return 1; }
    build_lcp(text, n, SA, LCP);

    if (print_arrays) {
        printf("SA: ");
        for (int i = 0; i < n; ++i) printf("%d ", SA[i]);
        printf("\n");

        printf("LCP: ");
        for (int i = 0; i < n; ++i) printf("%d ", LCP[i]);
        printf("\n");
    }

    // Longest Repeated Substring
    int pos, len;
    if (longest_repeated_substring(text, n, SA, LCP, &pos, &len)) {
        printf("Longest Repeated Substring: posizione=%d, lunghezza=%d\n", pos, len);
        printf("Substring: \"");
        for (int i = 0; i < len; ++i) putchar(text[pos + i]);
        printf("\"\n");
    } else {
        printf("Nessuna sottostringa ripetuta trovata.\n");
    }

    free(SA);
    free(LCP);
    free(text);

    double t_total1 = now_sec();
    printf("Tempo totale esecuzione: %.6f s\n", (t_total1 - t_total0));
    return 0;
}
