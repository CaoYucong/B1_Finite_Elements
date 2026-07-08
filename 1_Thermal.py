## Python code for simulating the temperature distribution in a 1D domain,
## used as example for the B1 Finite elements module at Oxford

from Utility_Functions import Check_Imports
Check_Imports()

## python imports
from ufl import inner, grad, dx
from dolfinx import fem, mesh as dmesh
from mpi4py import MPI
import time as python_time
Run_Start = python_time.time()

## local imports
from DOFspaces import Create_DOFs_Scalar, apply_solution_bcs
from Utility_Functions import Create_linear_solver
from PlottingHelper import plot_shape_functions, plot_temperature_solution

# region Parameters
"""
This section defines the physical and numerical input parameters for the simulation.
"""
L_Domain = 1.0              # Length of the domain [m]
thermal_conductivity = 1.0  # Thermal conductivity [W/(m K)]
heat_source = 1.0           # Uniform volumetric heat source [W/m]
orders_T = [1, 2, 3]        # Orders of the finite element spaces for temperature
# endregion

def run_static_thermal_problem(order_T, n_elems):
    # region Model setup
    """
    This section creates all the object needed for running the simulation:
    - creating the finite element mesh and function space
    - plotting the finite element shape functions
    - defining the weak form force vector F and stiffness matrix K
    - setting up boundary conditions
    - creating the linear solver for the static problem
    """

    ## Generate 1D mesh
    mesh = dmesh.create_interval(MPI.COMM_WORLD, n_elems, [0.0, L_Domain])

    ## Define function space
    T, _, T_test, T_trial, add_dirichlet_bc_scalar = Create_DOFs_Scalar(mesh, order_T, facet_tags=None)
    plot_shape_functions(T.function_space, order_T, f"Order{order_T}_elements_{n_elems}_ThermalDiffusion_shape_functions.png")

    ## Define weak form for static energy conservation with diffusion and uniform heat source
    F = (
        inner(grad(T_test), thermal_conductivity * grad(T)) * dx
        - T_test * heat_source * dx
    )

    K = (
        inner(grad(T_test), thermal_conductivity * grad(T_trial)) * dx
    )

    ## Boundary conditions: prescribed zero temperature at both ends
    solution_bcs = [
        add_dirichlet_bc_scalar([0.0], value=0.0),
        add_dirichlet_bc_scalar([L_Domain], value=0.0),
    ]
    apply_solution_bcs(T, solution_bcs)

    ## other set-up
    F_Vec = fem.form(F)
    K_Mat = fem.form(K)
    K_matrix = fem.petsc.assemble_matrix(K_Mat, bcs=solution_bcs)
    K_matrix.assemble()

    delta_T = T.copy()         # solution increment for the static solve

    linear_solver = Create_linear_solver(K_matrix, mesh)
    # endregion

    # region Static solve
    """
    This section solves the static problem:
    - assemble the residual force vector
    - solve for the solution increment delta_T
    - update and plot the temperature field
    """

    # Assemble -F(T), and enforce boundary conditions
    rhs = fem.petsc.assemble_vector(F_Vec)
    rhs.scale(-1.0)
    fem.petsc.apply_lifting(rhs, [K_Mat], [solution_bcs], x0=[T.x.petsc_vec])
    fem.petsc.set_bc(rhs, solution_bcs, x0=T.x.petsc_vec)

    # solve delta_T = K^{-1} * F, and update solution
    delta_T.x.array[:] = 0.0
    linear_solver.solve(rhs, delta_T.x.petsc_vec)
    rhs.destroy()

    T.x.array[:] = T.x.array + delta_T.x.array # only needed in case T is not set to zero at the beginning
    apply_solution_bcs(T, solution_bcs)

    plot_temperature_solution(T, order_T, thermal_conductivity, heat_source, L_Domain, f"Order{order_T}_elements_{n_elems}_ThermalDiffusion_solution.png")

    K_matrix.destroy()
    linear_solver.destroy()
    # endregion

for n_elems in [5, 10]:
    for order_T in orders_T:
        run_static_thermal_problem(order_T, n_elems)

print(f"Total run time: {python_time.time() - Run_Start:.2f} s")
