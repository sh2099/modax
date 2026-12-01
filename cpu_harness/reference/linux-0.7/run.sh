#!/bin/bash
# usage: run.sh NAME DIR cmd...   (host side; runs cmd inside the sandbox, niced, timed by the host's /usr/bin/time)
ROOT=/tmp/sh2099-cpu07
name=$1; dir=$2; shift 2
log=$ROOT/logs/$name.log
{
echo "cmd: $*"; date
/usr/bin/time -v nice -n 10 $ROOT/bin/u2404 env PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=28 CUDA_VISIBLE_DEVICES= MODAX_TARGET=cpu \
   DISCO_PYTHON=$ROOT/venv/bin/python bash -c 'cd "$0" && exec "$@"' "$dir" "$@"
rc=$?
date
echo "exit $rc"
} > $log 2>&1 < /dev/null
