"""Run and retain P12 jobs with immutable task IDs."""
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import psutil
from pymatgen.core import Element, Lattice, Structure
from pymatgen.symmetry.bandstructure import HighSymmKpath

from assets import ROOT, digest, write_json

BOHR_A = .529177210903
HA_EV = 27.211386245988
HA_BOHR3_GPA = HA_EV / BOHR_A**3 * 160.2176634
PANELS = ("Si", "NaCl", "BaS", "AgS")
STAGES = {"scf": "SCF", "vc-relax": "Relax", "nscf": "NSCF", "bands": "BandStructure"}


def select_cores():
    allowed = set(os.sched_getaffinity(0))
    physical = {}
    current = psutil.cpu_percent(interval=.35, percpu=True)
    for cpu in sorted(allowed):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = int((topology / "physical_package_id").read_text())
        core = int((topology / "core_id").read_text())
        physical.setdefault(package, {}).setdefault(core, []).append(cpu)
    packages = [
        sorted((min(current[i] for i in siblings), min(siblings, key=current.__getitem__))
               for siblings in cores.values())
        for cores in physical.values()
        if len(cores) >= 8
    ]
    if not packages:
        raise RuntimeError("No socket has eight available physical cores")
    selected = min(packages, key=lambda cores: sum(load for load, _ in cores[:8]))
    write_json(ROOT / "audit/cpu_selection.json", {"selected": selected[:8], "allowed": sorted(allowed)})
    return [cpu for _, cpu in selected[:8]]


def sssp_cutoffs(s, factor):
    data = json.loads((ROOT / "audit/pseudos.json").read_text())
    return tuple(math.ceil(max(data[e.symbol][key] for e in s.composition.elements) * factor)
                 for key in ("cutoff_wfc", "cutoff_rho"))


def grid_at(s, spacing):
    return tuple(math.ceil(x / spacing) for x in s.lattice.reciprocal_lattice.abc)


def si_path(s):
    # The high-symmetry path is tied to its own standard primitive reciprocal basis.
    kpath = HighSymmKpath(s, path_type="setyawan_curtarolo")
    r = kpath.prim_rec
    requested = ["\\Gamma", "X", "W", "K", "\\Gamma", "L"]
    mapping = s.lattice.find_mapping(kpath.prim.lattice, ltol=5e-4, atol=.05)
    if mapping is None or abs(round(np.linalg.det(mapping[2]))) != 1:
        raise ValueError("Could not map the standardized reciprocal path to the input primitive lattice")
    rotation = mapping[1]
    nodes = [r.get_cartesian_coords(kpath.kpath["kpoints"][k]) @ rotation.T for k in requested]
    points = []
    annotations = []
    for name, a, b in zip(requested, nodes, nodes[1:]):
        annotations.append((len(points), name))
        points.extend([(1-t)*a + t*b for t in np.linspace(0, 1, 16, endpoint=False)])
    points.append(nodes[-1])
    annotations.append((len(points)-1, requested[-1]))
    return s.lattice.reciprocal_lattice.get_fractional_coords(points), annotations


def make_input(s, mode, grid, cutoffs, spin, directory, points=None):
    pseudos = json.loads((ROOT / "audit/pseudos.json").read_text())
    labels = [site.specie.symbol for site in s]
    if spin in ("parallel", "staggered"):
        ag = [i for i, symbol in enumerate(labels) if symbol == "Ag"]
        if len(ag) != 2:
            raise ValueError("Expected exactly two Ag sites")
        labels[ag[0]], labels[ag[1]] = "Ag1", "Ag2"
    species = list(dict.fromkeys(labels))
    wfc, rho = cutoffs
    lines = [
        "&CONTROL", f" calculation='{mode}', prefix='pilot', pseudo_dir='{ROOT / 'runtime/pseudos'}',",
        f" outdir='{directory / 'scratch'}', tstress=.true., tprnfor=.true., verbosity='high',",
        " disk_io='low', etot_conv_thr=1.0d-5, forc_conv_thr=7.7787615d-4, nstep=100,", "/",
        "&SYSTEM", f" ibrav=0, nat={len(s)}, ntyp={len(species)}, ecutwfc={wfc}, ecutrho={rho},",
        " input_dft='PBE', occupations='smearing', smearing='mv', degauss=0.01,",
    ]
    if spin in ("parallel", "staggered"):
        lines.append(" nspin=2,")
        for i, label in enumerate(species, 1):
            mag = {"Ag1": .35, "Ag2": (.35 if spin == "parallel" else -.35)}.get(label, 0.)
            lines.append(f" starting_magnetization({i})={mag},")
    lines.extend(["/", "&ELECTRONS", " conv_thr=1.0d-9, electron_maxstep=120, mixing_beta=0.35,"])
    if mode in ("nscf", "bands"):
        lines.append(" startingpot='file', diago_full_acc=.true.,")
    lines.append("/")
    if mode == "vc-relax":
        lines += ["&IONS", " ion_dynamics='bfgs',", "/", "&CELL",
                  " cell_dynamics='bfgs', press=0, press_conv_thr=5, cell_dofree='all',", "/"]
    lines.append("ATOMIC_SPECIES")
    for label in species:
        symbol = label.rstrip("12")
        lines.append(f" {label} {Element(symbol).atomic_mass:.9f} {pseudos[symbol]['filename']}")
    lines.append("CELL_PARAMETERS angstrom")
    lines.extend(" " + " ".join(f"{v:.15f}" for v in row) for row in s.lattice.matrix)
    lines.append("ATOMIC_POSITIONS crystal")
    lines.extend(" " + label + " " + " ".join(f"{v:.15f}" for v in frac)
                 for label, frac in zip(labels, s.frac_coords))
    if points is None:
        lines += ["K_POINTS automatic", " " + " ".join(map(str, grid)) + " 0 0 0"]
    else:
        lines += ["K_POINTS crystal", f" {len(points)}"]
        lines.extend(" " + " ".join(f"{v:.12f}" for v in p) + " 1" for p in points)
    return "\n".join(lines) + "\n"


def numbers(node):
    return np.fromstring(node.text or "", sep=" ")


def spectrum(output, directory):
    bands = output.find("band_structure")
    if bands is None:
        return {}
    points = bands.findall("ks_energies")
    if not points:
        return {}
    eigen = np.stack([numbers(p.find("eigenvalues")) for p in points]) * HA_EV
    occupations = np.stack([numbers(p.find("occupations")) for p in points])
    kpoints = np.stack([numbers(p.find("k_point")) for p in points])
    weights = np.array([float(p.find("k_point").attrib["weight"]) for p in points])
    fermi = bands.findtext("fermi_energy")
    fermi = float(fermi) * HA_EV if fermi else None
    electrons = float(bands.findtext("nelec"))
    spin = bands.findtext("lsda", "false").lower() == "true"
    if spin:
        up = int(bands.findtext("nbnd_up"))
        channels = (eigen[:, :up], eigen[:, up:])
        # A spin-resolved insulator must have a fixed integer band count in each spin channel.
        counts_per_k = [(c < fermi).sum(axis=1) for c in channels] if fermi is not None else []
        if counts_per_k and all(np.ptp(c) == 0 for c in counts_per_k):
            occupied = [int(c[0]) for c in counts_per_k]
        else:
            occupied = []
    else:
        channels = (eigen,)
        occupied = [int(round(electrons / 2))] if electrons % 2 < 1e-7 else []
    np.savez_compressed(directory / "spectrum.npz", eigenvalues_eV=eigen, occupations=occupations,
                        kpoints_qe=kpoints, weights_qe=weights)
    result = {"nk_irreducible": len(points), "nbnd_total": eigen.shape[1], "fermi_eV": fermi,
              "electrons": electrons, "lsda": spin}
    if (occupied and sum(occupied)*(1 if spin else 2) == round(electrons)
            and all(0 < n < c.shape[1] for c, n in zip(channels, occupied))):
        v = max(float(c[:, n-1].max()) for c, n in zip(channels, occupied))
        b = min(float(c[:, n].min()) for c, n in zip(channels, occupied))
        direct = min(float((c[:, n] - c[:, n-1]).min()) for c, n in zip(channels, occupied))
        result.update({"vbm_eV": v, "cbm_eV": b, "band_overlap_eV": b-v,
                       "classification": "metal" if b-v < -1e-5 else
                           ("insulator_or_semiconductor" if b-v > 1e-5 else "unresolved_touching"),
                       "indirect_gap_eV": max(0., b-v), "direct_gap_eV": direct,
                       "filled_bands_per_spin": occupied})
    elif spin and counts_per_k and any(np.ptp(c) for c in counts_per_k):
        result.update({"classification": "metal", "indirect_gap_eV": 0., "direct_gap_eV": None,
                       "metal_evidence": "At least one spin channel changes integer band count at the Fermi level"})
    else:
        result["classification"] = "unresolved"
    return result


def parse(directory, mode):
    out = (directory / "stdout.log").read_text(errors="replace")
    values = {
        "job_done": "JOB DONE." in out, "scf_tracks": len(re.findall(r"iteration #\s+1\s", out)),
        "scf_iterations": len(re.findall(r"iteration #\s+\d+\s", out)),
        "electronic_fail_count": out.count("convergence NOT achieved"),
        "bfgs_converged": "bfgs converged" in out.lower(),
        "relax_steps": len(re.findall(r"^!\s+total energy", out, re.M)) if mode == "vc-relax" else 0,
    }
    scf_log = re.findall(r"convergence has been achieved in\s+(\d+) iterations", out)
    values["scf_final_iterations"] = int(scf_log[-1]) if scf_log else None
    xml = directory / "scratch/pilot.save/data-file-schema.xml"
    if not xml.is_file():
        return values
    data = ET.parse(xml).getroot()
    output = data.find("output")
    energy = output.findtext("total_energy/etot")
    if energy is not None:
        values["total_energy_eV"] = float(energy) * HA_EV
    forces, stress = output.find("forces"), output.find("stress")
    if forces is not None:
        force = numbers(forces).reshape(-1, 3) * HA_EV / BOHR_A
        values["force_eV_A"] = force.tolist()
        values["max_force_eV_A"] = float(np.linalg.norm(force, axis=1).max())
    if stress is not None:
        sigma = numbers(stress).reshape(3, 3) * HA_BOHR3_GPA
        values["stress_GPa"] = sigma.tolist()
        values["max_abs_stress_GPa"] = float(np.abs(sigma).max())
    for name in ("total", "absolute"):
        val = output.findtext(f"magnetization/{name}")
        if val is not None:
            values[f"magnetization_{name}"] = float(val)
    atomic = output.find("atomic_structure")
    if atomic is not None:
        lattice = np.stack([numbers(e) for e in atomic.find("cell")]) * BOHR_A
        positions = list(atomic.find("atomic_positions"))
        s = Structure(Lattice(lattice), [e.attrib["name"].rstrip("12") for e in positions],
                      np.stack([numbers(e) for e in positions]) * BOHR_A, coords_are_cartesian=True,
                      to_unit_cell=True)
        write_json(directory / "endpoint.json", s.as_dict())
        values["volume_A3"] = s.volume
        values["lattice_abc_A"] = s.lattice.abc
        distances = s.distance_matrix
        shortest = np.min(distances[np.triu_indices(len(s), 1)]) if len(s) > 1 else np.inf
        # Include self-images. The structures are small and reduced input cells have short bases.
        reduced = s.lattice.get_lll_reduced_lattice()
        image = min(np.linalg.norm(np.array([i, j, k]) @ reduced.matrix)
                    for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if i or j or k)
        values["min_periodic_distance_A"] = float(min(shortest, image))
        if mode == "vc-relax":
            s.to(filename=str(directory / "endpoint.cif"))
    values.update(spectrum(output, directory))
    return values


def run_job(formula, name, s, mode, grid, cutoffs, spin, cores, parent=None, points=None, timeout=900):
    directory = ROOT / "calculations" / STAGES[mode] / f"{formula}_{name}"
    directory.mkdir(exist_ok=False)
    scratch = directory / "scratch"
    scratch.mkdir()
    if parent:
        import shutil
        src = parent / "scratch/pilot.save"
        dest = scratch / "pilot.save"
        dest.mkdir()
        for filename in ("data-file-schema.xml", "charge-density.dat", "charge-density.hdf5", "paw.txt"):
            if (src / filename).is_file():
                shutil.copy2(src / filename, dest / filename)
        if not any(dest.glob("charge-density.*")):
            raise RuntimeError("Missing final SCF charge density")
        for p in src.glob("*.UPF"):
            shutil.copy2(p, dest / p.name)
    wd = directory / "input.in"
    wd.write_text(make_input(s, mode, grid, cutoffs, spin, directory, points))
    s.to(filename=str(directory / "input.cif"))
    write_json(directory / "input.json", s.as_dict())
    command = [
        "/usr/bin/time", "-o", str(directory / "gnu_time.txt"), "-f", "%U %S %M %e",
        "nice", "-n", "8", "taskset", "-c", ",".join(map(str, cores)),
        "mpirun", "-np", str(len(cores)), "--bind-to", "none",
        "pw.x", "-nk", "1", "-in", str(wd),
    ]
    metadata = {"id": directory.name, "formula": formula, "mode": mode, "grid": grid,
                "input_no_symmetry_nk": int(np.prod(grid)) if grid else len(points),
                "omp": 1, "cpu_ids": cores, "mpi": len(cores), "spin": spin, "cutoff_wfc_Ry": cutoffs[0],
                "cutoff_rho_Ry": cutoffs[1], "command": command, "input_sha256": digest(wd.read_bytes()),
                "pseudopotentials": str(ROOT / "audit/pseudos.json"),
                "parent": parent.name if parent else None, "start_utc_epoch": time.time()}
    write_json(directory / "metadata.json", metadata)
    print(f"START {directory.name} {mode} {grid} {cutoffs} {spin} {len(cores)} ranks", flush=True)
    start = time.monotonic()
    rss_peak = 0
    timed_out = False
    with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
        p = subprocess.Popen(command, cwd=directory, stdout=out, stderr=err, start_new_session=True)
        try:
            while p.poll() is None:
                if time.monotonic() - start > timeout:
                    timed_out = True
                    break
                try:
                    processes = psutil.Process(p.pid).children(recursive=True)
                    rss = 0
                    for proc in processes:
                        try:
                            rss += proc.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    rss_peak = max(rss_peak, rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                time.sleep(.2)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
    status = {**metadata, "returncode": p.returncode, "timed_out": timed_out,
              "wall_s": time.monotonic()-start, "peak_aggregate_rss_MiB_sampled": rss_peak/2**20}
    clock = directory / "gnu_time.txt"
    if clock.is_file():
        last = clock.read_text().splitlines()
        if last and len(last[-1].split()) == 4:
            try:
                u, sy, rss, measured = map(float, last[-1].split())
                status.update(user_s=u, system_s=sy, cpu_core_h=(u+sy)/3600,
                              gnu_single_peak_rss_MiB=rss/1024, gnu_wall_s=measured)
            except ValueError:
                pass
    try:
        status.update(parse(directory, mode))
        status["pass_execution"] = (
            p.returncode == 0 and status["job_done"] and status["electronic_fail_count"] == 0
            and (mode in ("nscf", "bands") or (status["scf_final_iterations"] and "total_energy_eV" in status))
        )
    except Exception as err:
        status.update(pass_execution=False, parse_error=repr(err))
    write_json(directory / "status.json", status)
    print(f"END {directory.name} pass={status['pass_execution']} {status['wall_s']:.2f}s "
          f"coreh={status.get('cpu_core_h')} F={status.get('max_force_eV_A')} "
          f"gap={status.get('indirect_gap_eV')} cls={status.get('classification')}", flush=True)
    return status, directory
