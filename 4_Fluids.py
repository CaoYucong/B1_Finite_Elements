## Python code for simulating fluid flow around a cylinder, 
## used as example for the B1 Finite elements module at Oxford

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

from Utility_Functions import Check_Imports
Check_Imports()

## python imports
from ufl import inner, grad, dot, div, dx
from dolfinx import fem
import time as python_time
Run_Start = python_time.time()

## local imports
from MeshGenerators import generate_mesh_Cylinder, plot_mesh, INLET_TAG, WALLS_TAG, CYLINDER_TAG
from DOFspaces import Create_DOFs_FluidFlow, apply_solution_bcs
from Utility_Functions import Create_linear_solver, grad_s
from PlottingHelper import FlowPlotter

# region Parameters
"""
This section defines the physical and numerical input parameters for the simulation.
"""
L_Domain = 6.0    # Length of the domain [m]
H_Domain = 2.0    # Height of the domain [m]
R_Cylinder = 0.2  # Radius of the cylinder [m]
dx_coarse = R_Cylinder  # Far-field mesh resolution [m]
dx_cylinder = R_Cylinder / 10  # Fine mesh resolution near the cylinder [m]
dx_wake = R_Cylinder / 10      # Intermediate mesh resolution in the wake [m]

x_Cylinder = 1.5
y_Cylinder = H_Domain / 2 + 0.01 # slight offset to introduce asymmetry

Reynolds = 150  # Reynolds number [-]
viscosity = 1.0e-3     # Viscosity of the fluid [Pa·s]
density = 1000        # Density of the fluid [kg/m³]
velocity_inlet = Reynolds * viscosity / (density * 2.0 * R_Cylinder) # Inlet velocity [m/s]

print(f"Reynolds number: {Reynolds:.2f}")

order_v = 2
order_p = 1
t_end = 12*3600 # Total simulation time
velocity_cylinder_estimate = 10.0 * velocity_inlet
dt = dx_cylinder / velocity_cylinder_estimate # Time step size from CFL estimate [s]
print(f"Time step size from CFL estimate: dt = {dt:.3e} s")

animation_fps = 10
nPlot = 20          # Plot and save animation frame every nPlot time steps
# endregion

# region Model setup
"""
This section creates all the object needed for running the simulation:
- creating the finite element mesh and function spaces
- defining the weak form force vector F and stiffness matrix K
- setting up boundary conditions
- creating the linear solver for the time-stepping loop
"""

## Generate mesh
mesh, facet_tags = generate_mesh_Cylinder(L_Domain, H_Domain, x_Cylinder, y_Cylinder, R_Cylinder, dx_cylinder, dx_wake, dx_coarse)
plot_mesh(mesh, "FluidFlow_mesh.png")

## Define mixed function space
up, up_n, u, p, u_n, p_n, u_test, p_test, u_trial, p_trial, add_dirichlet_bc_fluid = Create_DOFs_FluidFlow(mesh, order_v, order_p, facet_tags)

## Define FEM definitions of force vector, and K matrix
F = (
    density / dt * inner(u_test, u - u_n) * dx                  # Inertia
    + density * inner(u_test, dot(grad(u_n), u_n)) * dx         # Advection
    + 2.0 * viscosity * inner(grad_s(u_test), grad_s(u)) * dx   # Viscous stress
    - inner(div(u_test), p) * dx                                # Pressure-driven flow
    + inner(p_test, div(u)) * dx                                # Mass conservation
)

K = (
    density / dt * inner(u_test, u_trial) * dx                  # Inertia
    + 2.0 * viscosity * inner(grad_s(u_test), grad_s(u_trial)) * dx # Viscous stress
    - inner(div(u_test), p_trial) * dx                      # Pressure-driven flow
    + inner(p_test, div(u_trial)) * dx                      # Mass conservation
) # Note: Omitting the advection term, as this term is handled as a time-explicit term (dF/du=0 for this term, hence no contribution to the Jacobian K).

## Define boundary conditions
solution_bcs = [
    add_dirichlet_bc_fluid("v",  INLET_TAG,    value=(velocity_inlet, 0.0)),  # inlet flow, v_x = velocity_inlet, v_y = 0.0
    add_dirichlet_bc_fluid("v",  CYLINDER_TAG),                               # no-slip cylinder, v_x = v_y = 0.0
    add_dirichlet_bc_fluid("vy", WALLS_TAG),                                  # free-slip walls, v_y = 0.0
    add_dirichlet_bc_fluid("p",  [L_Domain, H_Domain / 2]),                   # pressure reference at the outlet, p = 0.0
]
apply_solution_bcs(up, solution_bcs)

## other set-up for time-stepping
up_n.x.array[:] = up.x.array

F_Vec = fem.form(F)
K_Mat = fem.form(K)
K_matrix = fem.petsc.assemble_matrix(K_Mat, bcs=solution_bcs)
K_matrix.assemble()

delta_up = up.copy()         # solution increment for each time step

linear_solver = Create_linear_solver(K_matrix, mesh)
# endregion

# region Time-stepping loop
"""
This section performs the time-stepping loop:
- solve for the solution increment delta_up at each time step
- update the solution up and the previous solution up_n
- plot the pressure, velocity, and vorticity fields at specified intervals
"""

## Set up animated pressure, velocity, and vorticity plots
plotter = FlowPlotter(up, mesh, velocity_inlet, L_Domain, H_Domain, animation_fps)

with plotter.saving("FluidFlow_flow_fields.mp4"):
    plotter.update(time=0.0)

    number_of_steps = int((t_end // dt)+1)
    for time_step in range(1, number_of_steps + 1):
        time = time_step * dt

        # Assemble −F(up_n), and enforce boundary conditions
        rhs = fem.petsc.assemble_vector(F_Vec)
        rhs.scale(-1.0)
        fem.petsc.apply_lifting(rhs, [K_Mat], [solution_bcs], x0=[up_n.x.petsc_vec])
        fem.petsc.set_bc(rhs, solution_bcs, x0=up_n.x.petsc_vec)

        # solve delta_up = K^{-1} * F, and update solution
        delta_up.x.array[:] = 0.0
        linear_solver.solve(rhs, delta_up.x.petsc_vec)
        rhs.destroy()

        up.x.array[:] = up_n.x.array + delta_up.x.array
        apply_solution_bcs(up, solution_bcs)

        # Update old values to new for next time step
        up_n.x.array[:] = up.x.array

        # plotting results
        if time_step % nPlot == 0 or time_step == number_of_steps:
            plotter.update(time)

        print(f"Step {time_step:04d}/{number_of_steps:04d}, t = {time:.3f} s")
        
K_matrix.destroy()
plotter.save_final("FluidFlow_final_fields.png")

print(f"Total run time: {python_time.time() - Run_Start:.2f} s")
# endregion
