#!/bin/bash
# One timing pass on the Mac, one heavy job at a time: pass.sh > pass.log
# The last block (DISCO-EB 2.0.1 on modax 0.3) used the scripts of the 2026-11-19
# comparison, which are not in this repository; R is where they were.
B=$(cd "$(dirname "$0")" && pwd); R=${R:-$B/../../../../recovered}
PY=$HOME/Documents/PhD/code/enzyme-toolchain/venv/bin/python
C=$HOME/Documents/PhD/code
D=$C/modax-0.7/cpu_harness/disco
T7=$C/DISCO-EB-2.5/tests; T5=$C/DISCO-EB-2.1/tests
export PYTHONDONTWRITEBYTECODE=1 DISCO_QUIET=1
L(){ echo "LOAD $1 $(date +%H:%M:%S) $(sysctl -n vm.loadavg) top: $(ps -Ao pcpu,comm -r | sed -n 2,3p | awk '{printf "%s %s; ", $1, $NF}')"; }
cut1(){ cut -c1-260; }
cd $B

L "new-disco-128"
for rep in 1 2; do
  $D --modax 0.7 $B/disco_pk.py $T7 d25 128 1e-4 1e-5 1e-6 2>&1 | cut1
  NUMBA_NUM_THREADS=1 $D --modax 0.7 $B/disco_pk.py $T7 d25_t1 128 1e-4 1e-5 2>&1 | cut1
  DISCO_LMAX_NR=50 $D --modax 0.7 $B/disco_pk.py $T7 d25_nr50 128 1e-4 1e-5 2>&1 | cut1
  DISCO_LMAX_NR=50 NUMBA_NUM_THREADS=1 $D --modax 0.7 $B/disco_pk.py $T7 d25_nr50_t1 128 1e-4 1e-5 2>&1 | cut1
  L "new-disco-128 rep$rep"
done
$D --modax 0.7 $B/disco_pk.py $T7 d25 1 1e-4 2>&1 | cut1
for rep in 1 2; do
  $D --modax 0.7 $B/disco_pk.py $T7 d25 1024 1e-4 2>&1 | cut1
  DISCO_LMAX_NR=50 $D --modax 0.7 $B/disco_pk.py $T7 d25_nr50 1024 1e-5 2>&1 | cut1
done
L "new-disco-grad"
$D --modax 0.7 $B/disco_grad.py $T7 2>&1 | cut1
NUMBA_NUM_THREADS=1 $D --modax 0.7 $B/disco_grad.py $T7 2>&1 | cut1

L "class-128"
for rep in 1 2 3; do for c in C1 C2 C3 C5; do
  OMP_NUM_THREADS=1 $PY -B class_bench.py serial pk $c | cut1
  OMP_NUM_THREADS=14 $PY -B class_bench.py serial pk $c | cut1
  $PY -B class_bench.py pool pk $c | cut1
done; L "class-128 rep$rep"; done
$PY -B class_bench.py pool pk R | cut1
for rep in 1 2 3; do OMP_NUM_THREADS=14 $PY -B class_bench.py serial pk C2 1 | cut1; $PY -B class_bench.py pool pk C2 11 | cut1; done
L "class-1024"
for rep in 1 2; do for c in C2 C5; do
  OMP_NUM_THREADS=14 $PY -B class_bench.py serial pk $c 1024 | cut1
  $PY -B class_bench.py pool pk $c 1024 | cut1
done; done

L "cmb"
for rep in 1 2; do
  OMP_NUM_THREADS=14 $PY -B class_bench.py serial cl test | cut1
  $PY -B class_bench.py pool cl test | cut1
  $PY -B class_bench.py pool cl test 4 | cut1
done
(cd $C/DISCO-CMB-0.2 && $D --modax 0.7 $B/disco_cmb.py $T7 c02 4 2>&1 | cut1; $D --modax 0.7 $B/disco_cmb.py $T7 c02 128 2>&1 | cut1; $D --modax 0.7 $B/disco_cmb.py $T7 c02 128 lensed 2>&1 | cut1)

L "old-stack-D (DISCO-EB 2.1 on modax 0.5)"
$C/modax-0.5/cpu_harness/disco --modax 0.5 $B/disco_pk.py $T5 d21 128 1e-4 1e-5 2>&1 | cut1
NUMBA_NUM_THREADS=1 $C/modax-0.5/cpu_harness/disco --modax 0.5 $B/disco_pk.py $T5 d21_t1 128 1e-4 2>&1 | cut1
$C/modax-0.5/cpu_harness/disco --modax 0.5 $B/disco_pk.py $T5 d21 1 1e-4 2>&1 | cut1
$C/modax-0.5/cpu_harness/disco --modax 0.5 $B/disco_pk.py $T5 d21 1024 1e-4 2>&1 | cut1
$C/modax-0.5/cpu_harness/disco --modax 0.5 $B/disco_grad.py $T5 2>&1 | cut1

L "old-stack-C (DISCO-EB 2.0.1 on modax 0.3)"
D3=$C/modax-0.3/cpu_harness/disco; F=$R/class-fair
dsc(){ (cd $C/DISCO-EB-lawrence && "$@" 2>&1 | grep -v "^disco:" | sed 's/"env".*"n": [0-9]*, //' | cut -c1-200); }
dsc $D3 $F/disco_scan.py c_default 128 1e-4 1e-5
dsc env NUMBA_NUM_THREADS=1 $D3 $F/disco_scan.py c_default_t1 128 1e-4
dsc $D3 $F/disco_scan.py c_default 1 1e-4
dsc $D3 $F/disco_scan.py c_default 1024 1e-4
dsc env DISCO_LMAX_NR=50 $D3 $F/disco_scan.py c_nr50 128 1e-5
dsc $D3 $F/disco_grad_fair.py
for v in "n=4" "n=128"; do (cd $C/DISCO-EB-lawrence && $D3 $F/disco_cl_scan.py today_$v $v 2>&1 | grep "^today" | cut -c1-200); done
L "end"
echo "### ALL DONE"
