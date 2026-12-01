"""Produce an independent source overlay and combined auditable diff."""
from pathlib import Path
import difflib
import shutil

r = Path(__file__).resolve().parents[1]
u = r.parent / "upstream"
target = r / "runtime/patched"
shutil.copytree(u/"src/slices", target/"src/slices", ignore=shutil.ignore_patterns("__pycache__"))
legacy = "MatterGPT/1_train_generate"
shutil.copytree(u/legacy, target/legacy, ignore=shutil.ignore_patterns("__pycache__"))
add = '''    def require_lattice_basis(self):
        """Reject an unsuccessful native basis before the geometry path."""
        status = self.get_lattice_basis()
        if status != 1 or self.lattice_basis is None:
            raise ValueError(f"lattice_basis failed: return={status!r}")
        basis = np.asarray(self.lattice_basis)
        if basis.shape != (self.ndim, self.voltage.shape[0]) or not np.isfinite(basis).all():
            raise ValueError("lattice_basis has invalid shape or nonfinite values")
        if not np.allclose(basis, np.rint(basis), rtol=0, atol=1e-8):
            raise ValueError("lattice_basis is not integral")
        if not np.allclose(basis @ self.voltage, np.eye(self.ndim), rtol=0, atol=1e-8):
            raise ValueError("lattice_basis does not generate the unit lattice")

'''
parts = []
for name in ("src/slices/tobascco_net.py",f"{legacy}/tobascco_net.py","src/slices/core.py",f"{legacy}/slices.py"):
    native = (u/name).read_text()
    if name.endswith("tobascco_net.py"):
        changed = native.replace("    def check_linear_dependency(self, vect, vset):",add+"    def check_linear_dependency(self, vect, vset):",1)
    else:
        changed = native.replace("net.get_lattice_basis()", "net.require_lattice_basis()")
    assert changed != native
    (target/name).write_text(changed)
    parts.extend(difflib.unified_diff(native.splitlines(True),changed.splitlines(True),fromfile=f"a/{name}",tofile=f"b/{name}"))
(r/"patches/require_native_lattice_basis.patch").write_text("".join(parts))
