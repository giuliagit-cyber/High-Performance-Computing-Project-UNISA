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
 * @file string_generator.c
 *
 * @brief Implementation of functions for generating random strings and writing them to files.
 *
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 *
 */
#include "string_generator.h"
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>

static const char alphabet[] =
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789";
static const size_t A = sizeof(alphabet) - 1;

int write_random_text_file(const char *path, size_t bytes, unsigned int seed) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror("fopen"); return -1; }

    const size_t CHUNK = 1u * 1024u * 1024u; // buffer da 1 MB
    static unsigned char buf[1u * 1024u * 1024u];

    srand(seed);

    size_t produced = 0;

    while (produced < bytes) {
        size_t left = bytes - produced;
        size_t n = (left < CHUNK) ? left : CHUNK;

        for (size_t w = 0; w < n; ++w) {
            buf[w] = (unsigned char)alphabet[rand() % A];
        }

        if (fwrite(buf, 1, n, f) != n) {
            perror("fwrite");
            fclose(f);
            return -1;
        }

        produced += n;
    }

    fclose(f);
    return 0;
}
