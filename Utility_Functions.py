import sys
from pathlib import Path
import shutil

def Check_Imports():
    """Check all required packages are installed and print install instructions if not."""
    required = [
        ("numpy",      "numpy"),
        ("ufl",        "ufl"),
        ("dolfinx",    "dolfinx"),
        ("gmsh",       "gmsh"),
        ("mpi4py",     "mpi4py"),
        ("petsc4py",   "petsc4py"),
        ("basix",      "basix"),
        ("matplotlib", "matplotlib"),
    ]
    
    def _can_import(module_name):
        try:
            __import__(module_name)
            return True
        except ImportError:
            return False
        
    missing = [pkg for pkg, imp in required if not _can_import(imp)]

    if shutil.which("ffmpeg") is None:
        missing.append("ffmpeg")

    if missing:
        print("\n" + "="*60)
        print("ERROR: The following required packages are missing:")
        for pkg in missing:
            print(f"  - {pkg}")
        print()
        print("FEniCSx requires Linux (or WSL on Windows). Install steps:")
        print()
        print("  1. Create a conda environment with FEniCSx:")
        print("       conda env create -f environment.yml")
        print("       conda activate B1_FEM")
        print()
        print("  2. Or install the packages manually:")
        print("       conda create -n B1_FEM -c conda-forge fenics-dolfinx mpich gmsh python-gmsh matplotlib ffmpeg")
        print()
        print("  Windows users: run the above inside WSL (Ubuntu recommended).")
        print("  See: https://learn.microsoft.com/en-us/windows/wsl/install")
        print("  See: https://fenicsproject.org/download/")
        print("="*60 + "\n")
        sys.exit(1)

def Create_Figures_Directory():
    """Create and return the directory used for saved figures and animations."""
    figures_directory = Path("Figures")
    figures_directory.mkdir(exist_ok=True)
    return figures_directory

def Figure_Output_Path(filename):
    """Return a save path inside Figures unless an absolute path is supplied."""
    output_path = Path(filename)

    if output_path.is_absolute():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    if output_path.parts and output_path.parts[0] == "Figures":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    output_path = Create_Figures_Directory() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path

def Add_Watermark(axes, text):
    """Add a faint text watermark to one or more matplotlib axes."""
    if not text:
        return

    if not isinstance(axes, (list, tuple)):
        if hasattr(axes, "flat"):
            axes = list(axes.flat)
        else:
            axes = [axes]

    for ax in axes:
        ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", rotation=25, fontsize=38, color="black", alpha=0.10, zorder=10)

def grad_s(w):
    import ufl
    
    return ufl.sym(ufl.grad(w))

def lame_parameters(young_modulus, poisson_ratio, plane_stress=True):
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))

    if plane_stress:
        lame = young_modulus * poisson_ratio / (1.0 - poisson_ratio**2)
    else:
        lame = young_modulus * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))

    return lame, shear_modulus

def Create_linear_solver(K_matrix, mesh):
    from petsc4py import PETSc
    
    linear_solver = PETSc.KSP().create(mesh.comm)
    linear_solver.setType(PETSc.KSP.Type.PREONLY)
    linear_solver_pc = linear_solver.getPC()
    linear_solver_pc.setType(PETSc.PC.Type.LU)
    linear_solver_pc.setFactorSolverType("mumps")
    linear_solver.setOperators(K_matrix)
    linear_solver.setFromOptions()
    linear_solver.setUp()
    return linear_solver
