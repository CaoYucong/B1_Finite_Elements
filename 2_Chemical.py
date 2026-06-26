## Python code for simulating the spread of pollutants from a set source 
## used as example for the B1 Finite elements module at Oxford

from Utility_Functions import Check_Imports
Check_Imports()

## python imports
from ufl import inner, grad, dx, as_vector
from dolfinx import fem
import time as python_time
Run_Start = python_time.time()

## local imports
from MeshGenerators import generate_mesh_Rectangle, plot_mesh
from DOFspaces import Create_DOFs_Scalar, apply_solution_bcs
from Utility_Functions import Create_linear_solver
from PlottingHelper import ScalarPlotter

# region Parameters
"""
This section defines the physical and numerical input parameters for the simulation.
"""
L_Domain = 10.0    # Length of the domain [m]
H_Domain = 10.0    # Height of the domain [m]
dx_Domain = 0.1   # Mesh resolution [m]

velocity = [2e-2, 0.0]  # Background flow in the x-direction [m/s]
D = 1.0e-3        # Diffusion coefficient [m²/s]
C0 = 1.0          # Initial concentration of pollutant [mol/m³]
order_c = 1       # Order of the finite element space for concentration

t_end = 600      # Total simulation time [s]
dt = 5           # Time step size [s]

animation_fps = 10
nPlot = 1

# endregion

# region Model setup
"""
This section creates all the object needed for running the simulation:
- creating the finite element mesh and function spaces
- defining the weak form force vector F and stiffness matrix K
- setting up boundary conditions
- creating the linear solver for use in time-stepping loop
"""

## Generate mesh
mesh, facet_tags = generate_mesh_Rectangle(L_Domain, H_Domain, dx_Domain)
plot_mesh(mesh, "Concentration_mesh.png")

## Define function space
c, c_n, c_test, c_trial, add_dirichlet_bc_scalar = Create_DOFs_Scalar(mesh, order_c, facet_tags)

## Define weak form for the advection-diffusion equation
F = (
    c_test * (c - c_n) / dt * dx
     + c_test * inner(as_vector(velocity), grad(c)) * dx
     + inner(grad(c_test), D * grad(c)) * dx
)

K = (
    c_test * c_trial / dt * dx
     + c_test * inner(as_vector(velocity), grad(c_trial)) * dx
     + inner(grad(c_test), D * grad(c_trial)) * dx
)

## Boundary conditions: prescribed concentration at sources, outflow at outlet, and zero flux at walls
## Outflow (outlet) and zero-flux (walls) are natural Neumann BCs, satisfied automatically by the weak form.
solution_bcs = [
    add_dirichlet_bc_scalar([L_Domain/4, H_Domain / 3], value=C0),  # point source
    add_dirichlet_bc_scalar([L_Domain/4, H_Domain * 2/ 3], value=C0),  # point source
    add_dirichlet_bc_scalar([L_Domain/6, H_Domain / 2], value=C0),  # point source
]

## other set-up
c_n.x.array[:] = 0.0  # Initial concentration is zero everywhere
c.x.array[:] = 0.0

F_Vec = fem.form(F)
K_Mat = fem.form(K)
K_matrix = fem.petsc.assemble_matrix(K_Mat, bcs=solution_bcs)
K_matrix.assemble()

delta_c = c.copy()         # solution increment for each time step

linear_solver = Create_linear_solver(K_matrix, mesh)
# endregion

# region Time-stepping loop
"""
This section performs the time-stepping loop:
- solve for the solution increment delta_c at each time step
- update the solution c and the previous solution c_n
- plot the concentration field at specified intervals
"""

## Set up animated concentration plots
plotter = ScalarPlotter(c, mesh, C0, L_Domain, H_Domain, animation_fps, "Concentration [mol/m³]")

with plotter.saving("Concentration_field.mp4"):
    plotter.update(time=0.0)

    number_of_steps = int((t_end // dt)+1)
    for time_step in range(1, number_of_steps + 1):
        time = time_step * dt

        # Assemble −F(c_n), and enforce boundary conditions
        rhs = fem.petsc.assemble_vector(F_Vec)
        rhs.scale(-1.0)
        fem.petsc.apply_lifting(rhs, [K_Mat], [solution_bcs], x0=[c_n.x.petsc_vec])
        fem.petsc.set_bc(rhs, solution_bcs, x0=c_n.x.petsc_vec)

        # solve delta_c = K^{-1} * F, and update solution
        delta_c.x.array[:] = 0.0
        linear_solver.solve(rhs, delta_c.x.petsc_vec)
        rhs.destroy()

        c.x.array[:] = c_n.x.array + delta_c.x.array
        apply_solution_bcs(c, solution_bcs)

        # Update old values to new for next time step
        c_n.x.array[:] = c.x.array

        # plotting results
        if time_step % nPlot == 0 or time_step == number_of_steps:
            plotter.update(time)

        print(f"Step {time_step:04d}/{number_of_steps:04d}, t = {time:.3f} s")
        
K_matrix.destroy()
plotter.save_final("Concentration_final_fields.png")

print(f"Total run time: {python_time.time() - Run_Start:.2f} s")
# endregion