#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_all.py — runner per benchmark SEQ / MPI / CUDA
- Testa gli eseguibili in Build/
- Salva stdout in Results/logs/
- Calcola speedup/efficienza rispetto alla baseline sequenziale
- Salva 3 CSV (seq/mpi/cuda) in Results/
"""

from pathlib import Path
import os, sys, re, csv, time, subprocess, shlex
from datetime import datetime

# ====== cartelle ======
BUILD_DIR   = Path(os.environ.get("BUILD_DIR", "Build"))
DATA_DIR    = Path(os.environ.get("DATA_DIR", "Data"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "Results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / "logs").mkdir(parents=True, exist_ok=True)

# ====== parametri ======
FILES = [x.strip() for x in os.environ.get("FILES", "1MB.txt,50MB.txt,100MB.txt,200MB.txt,500MB.txt").split(",") if x.strip()]
OPTS  = [x.strip() for x in os.environ.get("OPTS", "O0,O2,O3").split(",") if x.strip()]
MPIS  = [int(x)     for x in os.environ.get("MPIS", "1,2,4,8").split(",") if x.strip()]

RUN_TIMEOUT = int(os.environ.get("RUN_TIMEOUT", "0")) or None
MPIRUN      = os.environ.get("MPIRUN", "mpirun")
MPIRUN_OPTS = shlex.split(os.environ.get("MPIRUN_OPTS", "")) or ["--bind-to","core","--map-by","socket"]

# ====== regex parsing ======
_FLOAT = r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
_INT   = r"(\d+)"

def RX(pat): return re.compile(pat, re.I)

# Compatibile con i messaggi del main_mpi aggiornato
RX_MPI_EXEC = [RX(rf"MPI_SA\s+completato\s+in\s+{_FLOAT}\s*s"),
               RX(rf"MPI_Build_sec\s*=\s*{_FLOAT}")]
RX_MPI_TOT  = [RX(rf"MPI_Total_sec\s*=\s*{_FLOAT}")]
RX_MPI_IO   = [RX(rf"MPI_IO_sec\s*=\s*{_FLOAT}")]
RX_MPI_P    = RX(rf"\bP\s*=\s*{_INT}\b")
RX_MPI_N    = RX(rf"\bn\s*=\s*{_INT}\b")

RX_CUDA_EXEC = [RX(rf"SA\s+costruito\s+in\s+{_FLOAT}\s*s"),
                RX(rf"Build_SA_total_sec\s*=\s*{_FLOAT}")]
RX_CUDA_KER  = [RX(rf"GPU\s+core\s+time:\s+{_FLOAT}\s*s"),
                RX(rf"Build_SA_gpu_sec\s*=\s*{_FLOAT}")]

# ====== utility ======
def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"

def is_exec(p: Path) -> bool:
    return p.is_file() and os.access(p, os.X_OK)

def only_for_parsing(text: str) -> str:
    # evita problemi con locali che usano la virgola decimale
    return (text or "").replace(",", ".")

def find_first_float(text: str, patterns):
    t = only_for_parsing(text or "")
    for pat in patterns:
        m = pat.search(t)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                pass
    return None

def find_first_int(text: str, pat):
    t = only_for_parsing(text or "")
    m = pat.search(t) if pat else None
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None

def run_cmd(cmd, timeout=None):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True, encoding="utf-8",
            errors="replace",
            timeout=timeout
        )
        wall = time.perf_counter() - t0
        note = "" if p.returncode == 0 else f"rc={p.returncode}"
        return p.returncode, (p.stdout or ""), note, wall
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or ""), "timeout", time.perf_counter() - t0
    except FileNotFoundError as e:
        return 127, "", f"not found: {e}", time.perf_counter() - t0
    except Exception as e:
        return 99, "", str(e), time.perf_counter() - t0

def save_log(variant: str, opt: str, npv: int, fname: str, text: str, cmd=None, rc=None):
    safe_name = fname.replace('/', '_').replace('\\', '_')
    log = RESULTS_DIR / "logs" / f"{variant}_{opt}_np{npv}_{safe_name}.log"
    header = f"# {datetime.now().isoformat()}  RC={rc}\n# CMD: {' '.join(cmd) if cmd else '-'}\n\n"
    try:
        log.write_text(header + (text or ""), encoding="utf-8")
    except Exception:
        # non bloccare il benchmark per un errore di I/O dei log
        pass

# ====== main ======
def main():
    print("== Benchmark (SEQ / MPI / CUDA) ==")
    print("BUILD_DIR :", BUILD_DIR.resolve())
    print("DATA_DIR  :", DATA_DIR.resolve())
    print("RESULTS   :", RESULTS_DIR.resolve())
    print("FILES     :", ", ".join(FILES))
    print("OPTS      :", ", ".join(OPTS))
    print("MPIS      :", ", ".join(map(str, MPIS)))
    print()

    # ---------- 1) SEQ baseline ----------
    seq_rows, seq_tot = [], {}
    print("-- SEQ baseline --")
    for opt in OPTS:
        exe = BUILD_DIR / f"sa_seq_{opt}"
        if not is_exec(exe):
            print(f"[skip] manca {exe}")
            continue
        for fname in FILES:
            path = DATA_DIR / fname
            if not path.exists():
                print(f"[skip] manca {path}")
                continue
            cmd = [str(exe), str(path)]
            rc, out_raw, note, wall = run_cmd(cmd, timeout=RUN_TIMEOUT)
            save_log("seq", opt, 1, fname, out_raw, cmd=cmd, rc=rc)
            total = wall if rc == 0 else None
            seq_tot[(opt, fname)] = total
            seq_rows.append({"opt": opt, "file": fname, "total_time_sec": total, "rc": rc})
            print(f"SEQ {opt} {fname:>12} -> {fmt(total)}s {note}")

    # ---------- 2) MPI ----------
    mpi_rows = []
    print("\n-- MPI --")
    for opt in OPTS:
        exe = BUILD_DIR / f"sa_mpi_{opt}"
        if not is_exec(exe):
            print(f"[skip] manca {exe}")
            continue
        for npv in MPIS:
            for fname in FILES:
                path = DATA_DIR / fname
                if not path.exists():
                    print(f"[skip] manca {path}")
                    continue
                cmd = [MPIRUN, "-np", str(npv)] + MPIRUN_OPTS + [str(exe), str(path)]
                rc, out_raw, note, wall = run_cmd(cmd, timeout=RUN_TIMEOUT)
                save_log("mpi", opt, npv, fname, out_raw, cmd=cmd, rc=rc)

                exec_t  = find_first_float(out_raw, RX_MPI_EXEC)  # preferisce Build_sec se presente
                total_t = find_first_float(out_raw, RX_MPI_TOT)
                if total_t is None and rc == 0:
                    # fallback: wall-time se il programma non stampa MPI_Total_sec
                    total_t = wall
                io_t    = find_first_float(out_raw, RX_MPI_IO)

                # se MPI_IO_sec non c'è, stima "comunicazione" come total - exec
                comm_t = io_t
                if comm_t is None and (exec_t is not None) and (total_t is not None):
                    # evita negative per piccoli errori di misurazione
                    comm_t = max(total_t - exec_t, 0.0)

                # estrai P ed n se stampati dal main (opzionale)
                p_report = find_first_int(out_raw, RX_MPI_P)
                n_report = find_first_int(out_raw, RX_MPI_N)

                base  = seq_tot.get((opt, fname))
                speed = (base / total_t) if (base and total_t) else None
                eff   = (speed / npv) if speed else None

                mpi_rows.append({
                    "opt": opt,
                    "np": npv,
                    "np_reported": p_report,  # informativo
                    "file": fname,
                    "n_reported": n_report,   # informativo
                    "execution_time_sec": exec_t,     # "MPI_SA completato in ..." o "MPI_Build_sec"
                    "communication_time_sec": comm_t, # "MPI_IO_sec" o fallback total-exec
                    "total_time_sec": total_t,        # "MPI_Total_sec" o wall
                    "speed_up": speed,
                    "efficiency": eff,
                    "rc": rc
                })
                print(f"MPI {opt} np={npv} {fname:>12} -> total={fmt(total_t)}s speedup={fmt(speed)} eff={fmt(eff)} {note}")

    # ---------- 3) CUDA ----------
    cuda_rows = []
    print("\n-- CUDA --")
    for opt in OPTS:
        exe = BUILD_DIR / f"sa_cuda_{opt}"
        if not is_exec(exe):
            print(f"[skip] manca {exe}")
            continue
        for fname in FILES:
            path = DATA_DIR / fname
            if not path.exists():
                print(f"[skip] manca {path}")
                continue
            cmd = [str(exe), str(path)]
            rc, out_raw, note, wall = run_cmd(cmd, timeout=RUN_TIMEOUT)
            save_log("cuda", opt, 1, fname, out_raw, cmd=cmd, rc=rc)

            exec_t  = find_first_float(out_raw, RX_CUDA_EXEC) # oppure Build_SA_total_sec
            ker_t   = find_first_float(out_raw, RX_CUDA_KER)  # tempo del kernel se stampato
            total_t = wall if rc == 0 else None

            base  = seq_tot.get((opt, fname))
            speed = (base / total_t) if (base and total_t) else None

            cuda_rows.append({
                "opt": opt,
                "file": fname,
                "execution_time_sec": exec_t,
                "kernel_time_sec": ker_t,
                "total_time_sec": total_t,
                "speed_up": speed,
                "rc": rc
            })
            print(f"CUDA {opt} {fname:>12} -> total={fmt(total_t)}s speedup={fmt(speed)} {note}")

    # ---------- 4) CSV ----------
    with open(RESULTS_DIR / "seq_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["opt", "file", "total_time_sec", "rc"])
        w.writeheader(); w.writerows(seq_rows)

    with open(RESULTS_DIR / "mpi_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "opt","np","np_reported","file","n_reported",
                "execution_time_sec","communication_time_sec","total_time_sec",
                "speed_up","efficiency","rc"
            ]
        )
        w.writeheader(); w.writerows(mpi_rows)

    with open(RESULTS_DIR / "cuda_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["opt","file","execution_time_sec","kernel_time_sec","total_time_sec","speed_up","rc"]
        )
        w.writeheader(); w.writerows(cuda_rows)

    print("\nCSV salvati in", RESULTS_DIR)
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
