## Python code for simulating coupled electrical conduction and Joule heating,
## used as case for students to complete as part of the B1 Finite elements module at Oxford


YourName = "Yucong Cao"

from Utility_Functions import Check_Imports
Check_Imports()

## python imports
from ufl import Measure, inner, grad, dx
from dolfinx import fem
import time as python_time
Run_Start = python_time.time()

## local imports
from MeshGenerators import generate_mesh_ZigZagConductor, plot_mesh, INLET_TAG, OUTLET_TAG
from DOFspaces import Create_DOFs_Scalar, apply_solution_bcs
from Utility_Functions import Create_linear_solver
from PlottingHelper import plot_electric_field, plot_electric_thermal_fields

# region Parameters
"""
This section defines the physical and numerical input parameters for the simulation.
"""
L_Domain   = 60.0e-3        # Length of the device [m]
H_Domain   = 15.0e-3        # Height of the end pads [m]
pad_length = 10.0e-3        # Length of each wide end pad [m]
path_width = 1.0e-3         # Width of the PCB trace [m]

# Select appropriate mesh resolution here
# raise NotImplementedError("Set appropriate mesh resolution and finite element orders (delete this line when done)")

dx_pad     = 1.0e-3          # Mesh resolution in the wide pads [m]
dx_path    = 0.25e-3          # Mesh resolution in the thin conductor [m]

order_V = 1          # Order of the finite element space for electric potential
order_T = 2          # Order of the finite element space for temperature

# Parameter label for plots
config_letter = {(2.0, 0.5, 1, 1): "A", (1.0, 0.25, 1, 1): "B", (0.5, 0.125, 1, 1): "C", (1.0, 0.25, 2, 1): "D",
                 (1.0, 0.25, 1, 2): "E", (1.0, 0.25, 2, 2): "F", (0.5, 0.125, 2, 2): "G"}.get(
    (round(dx_pad * 1e3, 3), round(dx_path * 1e3, 3), order_V, order_T), "?")
param_label = (
    f"Config {config_letter}: "
    f"dx_pad = {dx_pad * 1e3:g} mm, "
    f"dx_path = {dx_path * 1e3:g} mm\n"
    f"order_V = {order_V}, order_T = {order_T}"
)

# Parameter suffix for filenames
param_suffix = (
    f"pad{dx_pad * 1e3:g}mm_"
    f"path{dx_path * 1e3:g}mm_"
    f"V{order_V}_T{order_T}"
)

resistivity = 1.0e-6               # Electrical resistivity [ohm m]
conductivity = 1.0 / resistivity   # Electrical conductivity [S/m]
applied_current = 1.0e3            # Total applied current (per out-of-plane m) [A]
current_density = applied_current / H_Domain # Current density at the left boundary [A/m²]
thermal_conductivity = 1.0         # Thermal conductivity  [W/(m K)]

# endregion

# region Electric Model setup
"""
This section creates all the object needed for running the simulation:
- creating the finite element mesh and function spaces
- defining the weak forms for the electrical and thermal problems
- setting up boundary conditions
- creating the linear solvers for the static problems
"""

## Generate mesh
mesh, facet_tags = generate_mesh_ZigZagConductor(L_Domain, H_Domain, pad_length, path_width, dx_pad, dx_path)
plot_mesh(
    mesh,
    f"Electric_mesh_{param_suffix}.png",
    title=f"Mesh used by {YourName}\n{param_label}",
    StudentName=YourName
)
## Define function spaces
voltage, _, voltage_test, voltage_trial, add_dirichlet_bc_voltage = Create_DOFs_Scalar(mesh, order_V, facet_tags)

ds = Measure("ds", domain=mesh, subdomain_data=facet_tags)

## Define weak form for steady electrical conduction
# raise NotImplementedError("Complete the electrical weak form")

F_electric = (
  conductivity * inner(grad(voltage_test), grad(voltage)) * dx
  - current_density * voltage_test * ds(INLET_TAG)
)
K_electric = (
  conductivity * inner(grad(voltage_test), grad(voltage_trial)) * dx
)

## Electrical boundary conditions: current input at left, grounded at right
electric_bcs = [
    add_dirichlet_bc_voltage(OUTLET_TAG, value=0.0),
]
apply_solution_bcs(voltage, electric_bcs)

## Set up electrical solver
F_electric_Vec = fem.form(F_electric)
K_electric_Mat = fem.form(K_electric)
K_electric_matrix = fem.petsc.assemble_matrix(K_electric_Mat, bcs=electric_bcs)
K_electric_matrix.assemble()

delta_voltage = voltage.copy()
electric_solver = Create_linear_solver(K_electric_matrix, mesh)
# endregion

# region Electrical solve
"""
This section solves the static electrical conduction problem:
- assemble the residual force vector
- solve for the voltage increment
- update the voltage field
"""

rhs = fem.petsc.assemble_vector(F_electric_Vec)
rhs.scale(-1.0)
fem.petsc.apply_lifting(rhs, [K_electric_Mat], [electric_bcs], x0=[voltage.x.petsc_vec])
fem.petsc.set_bc(rhs, electric_bcs, x0=voltage.x.petsc_vec)

delta_voltage.x.array[:] = 0.0
electric_solver.solve(rhs, delta_voltage.x.petsc_vec)

voltage.x.array[:] = voltage.x.array + delta_voltage.x.array
apply_solution_bcs(voltage, electric_bcs)

plot_electric_field(
    voltage,
    mesh,
    f"Electric_voltage_{param_suffix}.png",
    param_label=param_label
)
# endregion

# region Thermal problem
"""
This section solves the static thermal problem:
- calculate the Joule heating induced by the electrical field
- use this heating as the source term in the thermal weak form
- solve and plot the resulting temperature field
"""

temperature, _, temperature_test, temperature_trial, add_dirichlet_bc_temperature = Create_DOFs_Scalar(mesh, order_T, facet_tags)

# Complete the implementation of the the thermal problem:
# - define the weak forms for F and K, including the Joule heating term as a source
# - assemble the force vector and stiffness matrix
# - create and apply the boundary conditions
# - solve for the temperature
# Hint: The above electric problem also solves a static problem, you can use a similar approach here.

# raise NotImplementedError("Complete the thermal solve")

Q = conductivity * inner(grad(voltage), grad(voltage))  # Joule heating term
F_thermal = (
  thermal_conductivity * inner(grad(temperature_test), grad(temperature)) * dx
  - Q * temperature_test * dx
)
K_thermal = (
  thermal_conductivity * inner(grad(temperature_test), grad(temperature_trial)) * dx
)

thermal_bcs = [
    add_dirichlet_bc_temperature(INLET_TAG, value=0.0),  # Example: fixed temperature at inlet
    add_dirichlet_bc_temperature(OUTLET_TAG, value=0.0)  # Example: fixed temperature at outlet
]

apply_solution_bcs(temperature, thermal_bcs)

F_thermal_Vec = fem.form(F_thermal)
K_thermal_Mat = fem.form(K_thermal)
K_thermal_matrix = fem.petsc.assemble_matrix(K_thermal_Mat, bcs=thermal_bcs)
K_thermal_matrix.assemble()

delta_temperature = temperature.copy()
thermal_solver = Create_linear_solver(K_thermal_matrix, mesh)

rhs_thermal = fem.petsc.assemble_vector(F_thermal_Vec)
rhs_thermal.scale(-1.0)
fem.petsc.apply_lifting(rhs_thermal, [K_thermal_Mat], [thermal_bcs], x0=[temperature.x.petsc_vec])
fem.petsc.set_bc(rhs_thermal, thermal_bcs, x0=temperature.x.petsc_vec)

delta_temperature.x.array[:] = 0.0
thermal_solver.solve(rhs_thermal, delta_temperature.x.petsc_vec)
temperature.x.array[:] = (
    temperature.x.array + delta_temperature.x.array
)

apply_solution_bcs(temperature, thermal_bcs)

info_lines = [
    f"Maximum voltage: {voltage.x.array.max()}",
    f"Maximum temperature: {temperature.x.array.max()}",
    *([f"DOFs (voltage = temperature): {voltage.x.array.size}"]
      if voltage.x.array.size == temperature.x.array.size else
      [f"Voltage DOFs: {voltage.x.array.size}", f"Temperature DOFs: {temperature.x.array.size}"]),
    f"Total run time: {python_time.time() - Run_Start:.2f} s",
]
print("\n".join(info_lines))

plot_electric_thermal_fields(
    voltage,
    temperature,
    mesh,
    f"Include_In_Report_{param_suffix}.png",
    StudentName=YourName,
    param_label=param_label,
    info_text="   |   ".join(info_lines[:2]) + "\n" + "   |   ".join(info_lines[2:])
)
# endregion
