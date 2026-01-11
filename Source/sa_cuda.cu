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
 * @file sa_cuda.cu
 *
 * @brief Source file for CUDA suffix array construction..
 *
 * @version 0.1
 * 
 * @copyright Copyright (C) 2025
 *
 */

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "sa_cuda.h"

// Kernel: per ogni i in SA, costruisce la chiave a 64 bit
// r0 = rank[pos], r1 = rank[pos+step]+1 (o 0)
__global__ void build_keys_kernel(const int* __restrict__ d_sa,
                                  const int* __restrict__ d_rank,
                                  unsigned long long* __restrict__ d_keys,
                                  int n, int step)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int pos = d_sa[i];
    // match esatto con la seq:
    unsigned int r0 = (unsigned int)(d_rank[pos]);                 
    unsigned int r1 = (pos + step < n) ? (unsigned int)(d_rank[pos + step] + 1) : 0u;

    d_keys[i] = ( (unsigned long long)r0 << 32 ) | (unsigned long long)r1;
}

// Funzione  per la costruzione di SA con CUDA
extern "C"
int sa_build_cuda(const unsigned char* S_host, int n, int* SA_host, float* build_sa_gpu_ms)
{
    if (!S_host || !SA_host || n <= 0) return 1;

    // configurazione del kernel
    const int block = 256;
    const int grid  = (n + block - 1) / block;

    // Rank iniziali su host
    int* rank = (int*)malloc((size_t)n * sizeof(int));
    if (!rank) return 1;
    for (int i = 0; i < n; ++i) {
        SA_host[i] = i;                  // SA iniziale: 0..n-1
        rank[i]   = (int)S_host[i];      // rank iniziale: byte
    }

    // Allocazione su GPU 
    int *d_sa = nullptr, *d_rank = nullptr;
    unsigned long long* d_keys = nullptr;

    if (cudaMalloc(&d_sa,   (size_t)n * sizeof(int)) != cudaSuccess) { 
        free(rank); 
        return 1; 
    }
    if (cudaMalloc(&d_rank, (size_t)n * sizeof(int)) != cudaSuccess) { 
        cudaFree(d_sa); 
        free(rank); 
        return 1; 
    }
    if (cudaMalloc(&d_keys, (size_t)n * sizeof(unsigned long long)) != cudaSuccess) {
        cudaFree(d_rank); 
        cudaFree(d_sa); 
        free(rank); 
        return 1;
    }

    // copia SA iniziale su GPU
    if (cudaMemcpy(d_sa, SA_host, (size_t)n * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_keys); 
        cudaFree(d_rank); 
        cudaFree(d_sa); 
        free(rank); return 1;
    }

    // Eventi Cuda per il timing
    cudaEvent_t ev_start = 0, ev_stop = 0;
    if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop)  cudaEventDestroy(ev_stop);
        cudaFree(d_keys); 
        cudaFree(d_rank); 
        cudaFree(d_sa); 
        free(rank); 
        return 1;
    }
    float gpu_ms_total = 0.0f;


    int classes = 0; // numero di rank distinti nell'iter corrente
    // Prefix-doubling
    for (int step = 1; ; step <<= 1) {
        // copia rank -> device
        if (cudaMemcpy(d_rank, rank, (size_t)n * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop);
            cudaFree(d_keys);
            cudaFree(d_rank);
            cudaFree(d_sa);
            free(rank);
            return 1;
        }

        // Kernel di costruzione delle chiavi
        // 2) Estrai r0 e r1 da d_keys in due array device e ordina per TRIPLA (r0, r1, i)
        cudaEventRecord(ev_start, 0);
        build_keys_kernel<<<grid, block>>>(d_sa, d_rank, d_keys, n, step);
        // controllo errori
        if (cudaGetLastError() != cudaSuccess) {
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_stop);
            cudaFree(d_keys);
            cudaFree(d_rank);
            cudaFree(d_sa);
            free(rank);
            return 1;
        }
        cudaEventRecord(ev_stop, 0);
        cudaEventSynchronize(ev_stop);
        float ms_kernel = 0.0f;
        cudaEventElapsedTime(&ms_kernel, ev_start, ev_stop);
        gpu_ms_total += ms_kernel;

        cudaEventRecord(ev_start, 0);
        // vettori device per r0 e r1
        thrust::device_vector<unsigned int> d_r0(n), d_r1(n);
        auto d_keys_ptr = thrust::device_pointer_cast(d_keys);

        // Estrae r0 e r1 dalle chiavi a 64 bit
        thrust::transform(d_keys_ptr, d_keys_ptr + n, d_r0.begin(),
            [] __device__ (unsigned long long k){ return (unsigned int)(k >> 32); });
        thrust::transform(d_keys_ptr, d_keys_ptr + n, d_r1.begin(),
            [] __device__ (unsigned long long k){ return (unsigned int)(k & 0xFFFFFFFFu); });

        // Crea una tupla (r0, r1, SA) e ordina per (r0, r1, i)
        auto zip_first = thrust::make_zip_iterator(
            thrust::make_tuple(d_r0.begin(), d_r1.begin(), thrust::device_pointer_cast(d_sa)));
        auto zip_last  = zip_first + n;

        thrust::sort(zip_first, zip_last);

        cudaEventRecord(ev_stop, 0);
        cudaEventSynchronize(ev_stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        gpu_ms_total += ms;

        // controllo errori thrust/cuda
        if (cudaGetLastError() != cudaSuccess) {
            cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop);
            cudaFree(d_keys); cudaFree(d_rank); cudaFree(d_sa); free(rank);
            return 1;
        }

        // Copia SA e (r0,r1) ORDINATI su host
        if (cudaMemcpy(SA_host, d_sa, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop);
            cudaFree(d_keys); cudaFree(d_rank); cudaFree(d_sa); free(rank);
            return 1;
        }

        std::vector<unsigned int> r0_host(n), r1_host(n);
        thrust::copy(d_r0.begin(), d_r0.end(), r0_host.begin());
        thrust::copy(d_r1.begin(), d_r1.end(), r1_host.begin());

        // ricostruzione nuovi rank basata sulle chiavi ordinate
        classes = 1;
        rank[SA_host[0]] = 0;
        unsigned int prev0 = r0_host[0], prev1 = r1_host[0];
        for (int i = 1; i < n; ++i) {
            unsigned int cur0 = r0_host[i], cur1 = r1_host[i];
            if (cur0 != prev0 || cur1 != prev1) ++classes;
            rank[SA_host[i]] = classes - 1;
            prev0 = cur0; prev1 = cur1;
        }

        // stop condition
        if (classes == n) break;

        // altrimenti nuovo step
    }

    if (build_sa_gpu_ms) *build_sa_gpu_ms = gpu_ms_total;

    // Cleanup
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_keys);
    cudaFree(d_rank);
    cudaFree(d_sa);
    free(rank);
    return 0;
}
