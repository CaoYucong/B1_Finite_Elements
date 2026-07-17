## Python code for simulating a 2D linear-elastic cantilever beam,
## used as example for the B1 Finite elements module at Oxford

from Utility_Functions import Check_Imports
Check_Imports()

## python imports
from ufl import Measure, as_vector, dot, dx, inner, Identity, tr
from dolfinx import fem
import time as python_time
Run_Start = python_time.time()

## local imports
from MeshGenerators import generate_mesh_Rectangle, plot_mesh, INLET_TAG, OUTLET_TAG
from DOFspaces import Create_DOFs_Elasticity, apply_solution_bcs
from Utility_Functions import Create_linear_solver, grad_s, lame_parameters
from PlottingHelper import plot_deformed_mesh_edges

# region Parameters
"""
This section defines the physical and numerical input parameters for the simulation.
"""
L_Domain = 10.0    # Length of the beam [m]
H_Domain = 1.0    # Height of the beam [m]
dx_Domain = 0.20  # Mesh resolution [m]

young_modulus = 2.0e9     # Young's modulus [Pa]
poisson_ratio = 0.30      # Poisson's ratio [-]
density = 7800.0          # Density [kg/m^3]
gravity = 9.81            # Gravitational acceleration [m/s^2]
traction_right = 3.0e5    # Upwards traction on the right boundary [Pa]
plane_stress = False       # Use a 2D plane-stress constitutive law (alternative: plane-strain if false)

order_u = 2               # Order of the finite element space for displacement
deformation_scale = 20.0  # Visual scale factor for the plotted deformation
# endregion

# region Model setup
"""
This section creates all the object needed for running the simulation:
- creating the finite element mesh and function space
- defining the weak form force vector F and stiffness matrix K
- setting up boundary conditions
- creating the linear solver for the static problem
"""

## Generate mesh
mesh, facet_tags = generate_mesh_Rectangle(L_Domain, H_Domain, dx_Domain)
plot_mesh(mesh, "ElasticBeam_mesh.png", title="Finite element mesh for a cantilever beam")

## Define function space
u, u_test, u_trial, add_dirichlet_bc_displacement = Create_DOFs_Elasticity(mesh, order_u, facet_tags)

## Define weak form for linear elasticity with gravity and right-boundary traction
ds = Measure("ds", domain=mesh, subdomain_data=facet_tags)
body_force = as_vector((0.0, -density * gravity))
right_boundary_traction = as_vector((0.0, traction_right))

def linear_elastic_stress(strain, young_modulus, poisson_ratio, plane_stress=True):
    lame, shear = lame_parameters(young_modulus, poisson_ratio, plane_stress)
    return (lame * tr(strain) * Identity(2) + 2.0 * shear * strain)

F = (
    inner(grad_s(u_test), linear_elastic_stress(grad_s(u), young_modulus, poisson_ratio, plane_stress)) * dx
    - dot(u_test, body_force) * dx
    - dot(u_test, right_boundary_traction) * ds(OUTLET_TAG)
)

K = inner(grad_s(u_test), linear_elastic_stress(grad_s(u_trial), young_modulus, poisson_ratio, plane_stress)) * dx

## Boundary conditions: fixed displacement at the left side
solution_bcs = [
    add_dirichlet_bc_displacement(INLET_TAG, value=(0.0, 0.0)),
]
apply_solution_bcs(u, solution_bcs)

## other set-up
F_Vec = fem.form(F)
K_Mat = fem.form(K)
K_matrix = fem.petsc.assemble_matrix(K_Mat, bcs=solution_bcs)
K_matrix.assemble()

delta_u = u.copy()         # solution increment for the static solve

linear_solver = Create_linear_solver(K_matrix, mesh)
# endregion

# region Static solve
"""
This section solves the static problem:
- assemble the residual force vector
- solve for the solution increment delta_u
- update and plot the displacement field in the deformed configuration
"""

# Assemble -F(u), and enforce boundary conditions
rhs = fem.petsc.assemble_vector(F_Vec)
rhs.scale(-1.0)
fem.petsc.apply_lifting(rhs, [K_Mat], [solution_bcs], x0=[u.x.petsc_vec])
fem.petsc.set_bc(rhs, solution_bcs, x0=u.x.petsc_vec)

# solve delta_u = K^{-1} * F, and update solution
delta_u.x.array[:] = 0.0
linear_solver.solve(rhs, delta_u.x.petsc_vec)
rhs.destroy()

u.x.array[:] = u.x.array + delta_u.x.array
apply_solution_bcs(u, solution_bcs)

stresses = linear_elastic_stress(grad_s(u), young_modulus, poisson_ratio, plane_stress)

plot_deformed_mesh_edges(u, stresses, mesh, deformation_scale, "ElasticBeam_deformed_mesh.png")

K_matrix.destroy()

print(f"Total run time: {python_time.time() - Run_Start:.2f} s")
# endregion
