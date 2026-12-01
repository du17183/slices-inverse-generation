#!/usr/bin/env bash
set -eu
pilot_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pilot_usr="$pilot_root/runtime/qe/usr"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export OPAL_PREFIX="$pilot_usr" OPAL_LIBDIR="$pilot_usr/lib/x86_64-linux-gnu"
export PATH="$pilot_usr/bin:$PATH"
export LD_LIBRARY_PATH="$OPAL_LIBDIR:$OPAL_LIBDIR/openmpi/lib"
export OMPI_MCA_mca_base_component_path="$OPAL_LIBDIR/openmpi/lib/openmpi3"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
export HWLOC_COMPONENTS=-cuda,-nvml,-opencl,-gl UCX_TLS=self,sm,tcp
export TMPDIR="$pilot_root/runtime/tmp"
