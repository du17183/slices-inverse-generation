#!/usr/bin/env bash
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$p11_home" || exit 1
{
 date -Iseconds
 hostname
 printf '\nVisible CPU and RAM\n'
 env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc
 grep '^Cpus_allowed_list:' /proc/self/status
 free -h
 df -h "$p11_dxl" /tmp
 "$p11_python" -c 'import platform,importlib.metadata as m;print(platform.python_version());print({x:m.version(x) for x in ("pymatgen","numpy","lmdb","scipy","ase","mp-api")})'
 git -C "$p11_dxl/slices_baseline_diagnostic_20261120/upstream" rev-parse HEAD
 printf '\nPATH inventory (binaries not executed)\n'
 for command in vasp_std vasp_gam vasp_ncl pw.x ph.x cp2k cp2k.psmp cp2k.popt abinit gpaw siesta elk mpirun squeue sbatch qsub qstat module; do
   result="$(command -v "$command" 2>/dev/null || true)"
   printf '%s %s\n' "$command" "${result:-NOT_FOUND}"
 done
 if type module >/dev/null 2>&1; then module avail 2>&1 | grep -Ei 'vasp|quantum|espresso|cp2k|abinit' || true; fi
 printf '\nEnvironment setting presence, values withheld\n'
 for key in VASP_PP_PATH PMG_VASP_PSP_DIR ESPRESSO_PSEUDO QE_PSEUDO_DIR CP2K_DATA_DIR MODULEPATH MP_API_KEY PMG_MAPI_KEY SLURM_JOB_ID PBS_JOBID; do
   if [[ -v "$key" ]]; then printf '%s set\n' "$key"; else printf '%s unset\n' "$key"; fi
 done
 printf '\nSoftware directory file-name probes\n'
 for head in /opt /usr/local /usr/bin /usr/share /apps /software /shared /etc/slurm /etc/pbs; do
   if [[ -d "$head" ]]; then
     find "$head" -maxdepth 5 -type f \( -name 'vasp_std' -o -name 'vasp_gam' -o -name 'pw.x' -o -name 'cp2k*' -o -iname 'POTCAR*' -o -iname '*.UPF' -o -name 'GTH_POTENTIALS' -o -name 'BASIS_MOLOPT' -o -name 'slurm.conf' -o -name 'pbs.conf' \)
   fi
 done
} > dft_protocol/environment_probe.log 2> dft_protocol/environment_probe_stderr.log

roots=()
for rel in experiments slices_baseline_diagnostic_20261120 mattergen_v1/research mateval chargediff_official_repro_20261103_compute-2 crystalrepa_official_repro_20261103_compute-2 alm model_cache; do
 [[ -d "$p11_dxl/$rel" ]] && roots+=("$p11_dxl/$rel")
done
printf '%s\n' "${roots[@]}" > audit/searched_calculation_roots.txt
find "${roots[@]}" \( -name .git -o -name node_modules -o -name site-packages -o -name .venv -o -name __pycache__ -o -path "$p11_home" \) -prune -o -type f \( -iname 'vasprun*.xml*' -o -iname 'OUTCAR*' -o -iname 'OSZICAR*' -o -iname 'INCAR*' -o -iname 'KPOINTS*' -o -iname 'POSCAR*' -o -iname 'CONTCAR*' -o -iname 'POTCAR*' -o -iname '*.UPF' -o -iname 'data-file-schema.xml' -o -iname 'pw*.out' -o -iname 'qe*.out' -o -iname 'cp2k*.out' -o -iname '*gth*potential*' -o -iname '*dft*.zip' -o -iname '*nomad*.json*' -o -iname '*oqmd*.json*' -o -iname '*alexandria*.json*' \) -print > audit/named_calculation_files.txt 2> audit/named_calculation_scan_stderr.log
