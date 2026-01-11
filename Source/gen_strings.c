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
 * @file gen_strings.c
 *
 * @brief Main program that uses the string generator to create test strings of various sizes for suffix array experiments.
 *
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 *
 */
#include "string_generator.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>

static void ensure_dir(const char *path) {
    if (mkdir(path, 0777) == 0) return;
    if (errno != EEXIST) {
        perror("mkdir");
        exit(1);
    }
}

int main(void) {
    const char *OUTDIR = "Data";
    ensure_dir(OUTDIR);

    const size_t mb = 1000000ull;
    size_t sizes_mb[] = {1, 50, 100, 200, 500};
    const unsigned int base_seed = 42;

    for (size_t i = 0; i < sizeof(sizes_mb)/sizeof(sizes_mb[0]); ++i) {
        size_t bytes = sizes_mb[i] * mb;
        char path[256];
        snprintf(path, sizeof(path), "%s/%zuMB.txt", OUTDIR, sizes_mb[i]);

        unsigned int seed = base_seed + (unsigned int)i;

        fprintf(stderr, "Scrivo %s (%zu MB)...\n", path, sizes_mb[i]);
        if (write_random_text_file(path, bytes, seed) != 0) {
            fprintf(stderr, "Errore durante la scrittura di %s\n", path);
            return 1;
        }
    }

    fprintf(stderr, "Done.\n");
    return 0;
}
