# =============================================================================
# Progetto: Final Project (MPI / CUDA)
# Studente: [Minichiello Giulia]   [0622702127]     [g.minichiello9@studenti.unisa.it]
# Makefile - build, dati, test, benchmark
# =============================================================================

# ====== dir ======
SRC_DIR     := Source
INC_DIR     := Headers
BUILD_DIR   := Build
DATA_DIR    := Data
RESULTS_DIR := Results
SCRIPTS_DIR := Scripts
TESTS_DIR   := $(SCRIPTS_DIR)/tests

# ====== toolchain ======
CC    ?= gcc
MPICC ?= mpicc
NVCC  ?= nvcc
NVCCFLAGS ?= --extended-lambda
CUDA_ARCH ?= sm_89

CSTD := -std=c11
WARN := -Wall -Wextra

# ====== C ottimizzazioni ======
CFLAGS_O0 := $(CSTD) $(WARN) -O0 -I$(INC_DIR)
CFLAGS_O2 := $(CSTD) $(WARN) -O2 -I$(INC_DIR)
CFLAGS_O3 := $(CSTD) $(WARN) -O3 -I$(INC_DIR)

# ====== CUDA ottimizzazioni ======
NVFLAGS_COMMON := -I$(INC_DIR) -arch=$(CUDA_ARCH) -Xcompiler -Wall -Xcompiler -Wextra $(NVCCFLAGS)
NVFLAGS_O0 := -O0 -std=c++11 $(NVFLAGS_COMMON)
NVFLAGS_O2 := -O2 -std=c++11 $(NVFLAGS_COMMON)
NVFLAGS_O3 := -O3 -std=c++11 $(NVFLAGS_COMMON)

# ====== sorgenti ======
SEQ_SRC  := $(SRC_DIR)/sa_serial.c
SEQ_HDR  := $(INC_DIR)/sa_serial.h
SEQ_MAIN := $(SRC_DIR)/main_sequential.c

MPI_SRC  := $(SRC_DIR)/sa_mpi.c
MPI_MAIN := $(SRC_DIR)/main_mpi.c
MPI_HDR  := $(INC_DIR)/sa_mpi.h

# ====== generatore ======
GEN_MAIN := $(SRC_DIR)/gen_strings.c
GEN_LIB  := $(SRC_DIR)/string_generator.c
GEN_HDR  := $(INC_DIR)/string_generator.h

CUDA_HDR  := $(INC_DIR)/sa_cuda.h
CUDA_MAIN := $(SRC_DIR)/main_cuda.c
CUDA_SRC  := $(SRC_DIR)/sa_cuda.cu

# ====== bin ======
SEQ_O0 := $(BUILD_DIR)/sa_seq_O0
SEQ_O2 := $(BUILD_DIR)/sa_seq_O2
SEQ_O3 := $(BUILD_DIR)/sa_seq_O3

MPI_O0 := $(BUILD_DIR)/sa_mpi_O0
MPI_O2 := $(BUILD_DIR)/sa_mpi_O2
MPI_O3 := $(BUILD_DIR)/sa_mpi_O3

CUDA_O0 := $(BUILD_DIR)/sa_cuda_O0
CUDA_O2 := $(BUILD_DIR)/sa_cuda_O2
CUDA_O3 := $(BUILD_DIR)/sa_cuda_O3

GEN         := $(BUILD_DIR)/gen_strings
SA_SERIAL_O := $(BUILD_DIR)/sa_serial.o

# ====== dati: sentinella per non rigenerare sempre ======
DATA_SENTINEL := $(DATA_DIR)/.generated

# ====== phony ======
.PHONY: all prep help clean bench test data

# ====== compila TUTTO ======
all: prep $(GEN) \
     $(SEQ_O0) $(SEQ_O2) $(SEQ_O3) \
     $(MPI_O0) $(MPI_O2) $(MPI_O3) \
     $(CUDA_O0) $(CUDA_O2) $(CUDA_O3)

help:
	@echo "== Help progetto ================================"
	@echo "Target principali:"
	@echo "  all         - Compila e linka tutte le varianti (SEQ/MPI/CUDA, O0/O2/O3)"
	@echo "  data        - Genera dataset di esempio in $(DATA_DIR)"
	@echo "  test        - Esegue i test automatici 
	@echo "  bench       - Lancia benchmark (Scripts/bench_all.py) e salva in $(RESULTS_DIR)"
	@echo "  clean       - Rimuove eseguibili/oggetti temporanei"
	@echo "================================================="

prep:
	@mkdir -p $(BUILD_DIR) $(DATA_DIR) $(RESULTS_DIR)

# ====== generatore ======
$(GEN): $(GEN_MAIN) $(GEN_LIB) $(GEN_HDR) | prep
	$(CC) $(CFLAGS_O2) $(GEN_MAIN) $(GEN_LIB) -o $@

data: $(DATA_SENTINEL)

$(DATA_SENTINEL): | $(GEN)  prep
	@echo ">> Genero dataset in $(DATA_DIR)"
	$(GEN) "$(abspath $(DATA_DIR))"
	@touch $@

# ====== sequenziale ======
$(SEQ_O0): $(SEQ_SRC) $(SEQ_HDR) $(SEQ_MAIN) | prep
	$(CC) $(CFLAGS_O0) $(SEQ_SRC) $(SEQ_MAIN) -o $@

$(SEQ_O2): $(SEQ_SRC) $(SEQ_HDR) $(SEQ_MAIN) | prep
	$(CC) $(CFLAGS_O2) $(SEQ_SRC) $(SEQ_MAIN) -o $@

$(SEQ_O3): $(SEQ_SRC) $(SEQ_HDR) $(SEQ_MAIN) | prep
	$(CC) $(CFLAGS_O3) $(SEQ_SRC) $(SEQ_MAIN) -o $@

$(SA_SERIAL_O): $(SRC_DIR)/sa_serial.c $(INC_DIR)/sa_serial.h | prep
	$(CC) $(CFLAGS_O2) -c $< -o $@

# ====== MPI ======
$(MPI_O0): $(MPI_MAIN) $(MPI_SRC) $(SEQ_SRC) $(SEQ_HDR) $(MPI_HDR) | prep
	$(MPICC) $(CFLAGS_O0) $(MPI_MAIN) $(MPI_SRC) $(SEQ_SRC) -o $@

$(MPI_O2): $(MPI_MAIN) $(MPI_SRC) $(SEQ_SRC) $(SEQ_HDR) $(MPI_HDR) | prep
	$(MPICC) $(CFLAGS_O2) $(MPI_MAIN) $(MPI_SRC) $(SEQ_SRC) -o $@

$(MPI_O3): $(MPI_MAIN) $(MPI_SRC) $(SEQ_SRC) $(SEQ_HDR) $(MPI_HDR) | prep
	$(MPICC) $(CFLAGS_O3) $(MPI_MAIN) $(MPI_SRC) $(SEQ_SRC) -o $@

# ====== CUDA ======
$(CUDA_O0): $(CUDA_MAIN) $(CUDA_SRC) $(CUDA_HDR) $(SEQ_HDR) $(SA_SERIAL_O) | prep
	$(NVCC) $(NVFLAGS_O0) $(CUDA_MAIN) $(CUDA_SRC) $(SA_SERIAL_O) -o $@

$(CUDA_O2): $(CUDA_MAIN) $(CUDA_SRC) $(CUDA_HDR) $(SEQ_HDR) $(SA_SERIAL_O) | prep
	$(NVCC) $(NVFLAGS_O2) $(CUDA_MAIN) $(CUDA_SRC) $(SA_SERIAL_O) -o $@

$(CUDA_O3): $(CUDA_MAIN) $(CUDA_SRC) $(CUDA_HDR) $(SEQ_HDR) $(SA_SERIAL_O) | prep
	$(NVCC) $(NVFLAGS_O3) $(CUDA_MAIN) $(CUDA_SRC) $(SA_SERIAL_O) -o $@

# ====== benchmark (usa bench_all.py) ======
bench: all $(DATA_SENTINEL)
	@BUILD_DIR=$(BUILD_DIR) DATA_DIR=$(DATA_DIR) RESULTS_DIR=$(RESULTS_DIR) \
		python3 $(SCRIPTS_DIR)/bench_all.py

# ====== test ======
test: all $(DATA_SENTINEL)
	@mkdir -p $(RESULTS_DIR)/tests
	@echo ">> Avvio test automatici..."
	@BUILD_DIR=$(BUILD_DIR) DATA_DIR=$(DATA_DIR) RESULTS_DIR=$(RESULTS_DIR) \
		$(SCRIPTS_DIR)/run_tests.sh

# ====== pulizia ======
clean:
	@echo ">> Pulizia build"
	@rm -f $(SEQ_O0) $(SEQ_O2) $(SEQ_O3) \
	      $(MPI_O0) $(MPI_O2) $(MPI_O3) \
	      $(CUDA_O0) $(CUDA_O2) $(CUDA_O3) \
	      $(GEN) $(SA_SERIAL_O)
	@find $(BUILD_DIR) -type f -name "*.o" -delete

distclean: clean
	@echo ">> Pulizia risultati (mantengo Data/)"
	@rm -rf $(RESULTS_DIR)/*
	@find $(BUILD_DIR) -mindepth 1 -maxdepth 1 ! -path "$(DATA_DIR)/*" -exec rm -rf {} +
