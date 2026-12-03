import os

if not os.environ.get("DISPLAY"): # just used by me to allow quickly creating all figures on a computing server
    import matplotlib
    matplotlib.use("Agg")

import numpy as np
import matplotlib.tri as mtri
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
import ufl
from basix.ufl import element
from dolfinx import fem, plot
from Utility_Functions import Figure_Output_Path, Add_Watermark

# region 1D Functions
def lagrange_basis_values(x_eval, x_nodes):
    """Evaluate all local 1D Lagrange basis polynomials at x_eval."""
    basis_values = np.ones((len(x_nodes), len(x_eval)))
    for i, x_i in enumerate(x_nodes):
        for j, x_j in enumerate(x_nodes):
            if i != j:
                basis_values[i] *= (x_eval - x_j) / (x_i - x_j)
    return basis_values

def sample_function_space_1d(W, dof_values, points_per_cell=40):
    """Sample a 1D Lagrange finite element function over every mesh cell."""
    dof_x = W.tabulate_dof_coordinates()[:, 0]
    num_cells = W.mesh.topology.index_map(W.mesh.topology.dim).size_local

    cell_samples = []
    for cell in range(num_cells):
        cell_dofs = W.dofmap.cell_dofs(cell)
        cell_x = dof_x[cell_dofs]
        x_eval = np.linspace(cell_x.min(), cell_x.max(), points_per_cell)
        local_basis = lagrange_basis_values(x_eval, cell_x)
        y_eval = np.dot(dof_values[cell_dofs], local_basis)
        cell_samples.append((cell_x.min(), x_eval, y_eval))

    cell_samples.sort(key=lambda item: item[0])
    x_plot = np.concatenate([item[1] for item in cell_samples])
    y_plot = np.concatenate([item[2] for item in cell_samples])
    return x_plot, y_plot

def element_boundary_coordinates(W):
    """Return sorted coordinates of the 1D element boundaries."""
    dof_x = W.tabulate_dof_coordinates()[:, 0]
    num_cells = W.mesh.topology.index_map(W.mesh.topology.dim).size_local

    boundaries = []
    for cell in range(num_cells):
        cell_x = dof_x[W.dofmap.cell_dofs(cell)]
        boundaries.extend([cell_x.min(), cell_x.max()])

    return np.unique(np.round(boundaries, decimals=14))

def plot_shape_functions(W, order_T, filename):
    """Plot the global shape functions associated with the 1D mesh."""
    dof_x = W.tabulate_dof_coordinates()[:, 0]
    order = np.argsort(dof_x)
    x_nodes = dof_x[order]

    fig, ax = plt.subplots(figsize=(9, 4))
    for x_boundary in element_boundary_coordinates(W):
        ax.axvline(x_boundary, color="black", linewidth=0.8, zorder=0)

    for local_i, dof_i in enumerate(order):
        nodal_values = np.zeros_like(dof_x)
        nodal_values[dof_i] = 1.0
        x_plot, basis_plot = sample_function_space_1d(W, nodal_values)
        ax.plot(x_plot, basis_plot, linewidth=1.5)
        ax.plot(dof_x[dof_i], 1.0, marker="o", color=ax.lines[-1].get_color())

    ax.plot(x_nodes, np.zeros_like(x_nodes), "k|", markersize=14)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("shape function value [-]")
    ax.set_ylim(-0.20, 1.10)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    output_path = Figure_Output_Path(filename)
    fig.savefig(output_path, dpi=1200)
    print(f"Shape function plot saved to {output_path.resolve()}")
    plt.show(block=False)
    plt.pause(0.1)

def plot_temperature_solution(T, order_T, thermal_conductivity, heat_source, L_Domain, filename):
    """Plot the numerical FEM solution and the analytical quadratic solution."""
    dof_x = T.function_space.tabulate_dof_coordinates()[:, 0]
    x_plot, T_plot = sample_function_space_1d(T.function_space, T.x.array)

    x_exact = np.linspace(0.0, L_Domain, 300)
    T_exact = heat_source * x_exact * (L_Domain - x_exact) / (2.0 * thermal_conductivity)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x_exact, T_exact, "k--", linewidth=1.0, label="analytical solution")
    ax.plot(x_plot, T_plot, linewidth=1.8, label="FEM solution")
    ax.plot(dof_x, T.x.array, "o", markersize=4, label="temperature DOFs")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Temperature [C]")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output_path = Figure_Output_Path(filename)
    fig.savefig(output_path, dpi=1200)
    print(f"Temperature solution saved to {output_path.resolve()}")
    plt.show(block=False)
    plt.pause(0.1)
# endregion 1D Functions

# region Solid mechanics
def _unique_triangle_edges(cells):
    edge_counts = {}
    for cell in cells:
        for edge in ((cell[0], cell[1]), (cell[1], cell[2]), (cell[2], cell[0])):
            edge = tuple(sorted(edge))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    all_edges = list(edge_counts.keys())
    boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
    return all_edges, boundary_edges

def _edge_average_values(nodal_values, edges):
    return np.asarray([0.5 * (nodal_values[i] + nodal_values[j]) for i, j in edges])

def _scalar_limits(values, symmetric=False):
    value_min = float(np.min(values))
    value_max = float(np.max(values))

    if symmetric:
        value_abs = max(abs(value_min), abs(value_max), 1.0e-12)
        return -value_abs, value_abs

    if np.isclose(value_min, value_max):
        padding = max(abs(value_min), 1.0) * 1.0e-12
        return value_min - padding, value_max + padding

    return value_min, value_max

def _add_deformed_edge_field(ax, original_boundary_segments, deformed_segments, edge_values, title, colorbar_label, cmap, symmetric=False):
    value_min, value_max = _scalar_limits(edge_values, symmetric=symmetric)

    ax.add_collection(LineCollection(original_boundary_segments, colors="lightgrey", linewidths=1.4, zorder=0))

    deformed_edges = LineCollection(deformed_segments, array=edge_values, cmap=cmap, linewidths=0.7, zorder=1)
    deformed_edges.set_clim(value_min, value_max)
    ax.add_collection(deformed_edges)

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.grid(False)

    return deformed_edges, colorbar_label

def _add_deformed_surface_field(ax, original_boundary_segments, triangulation, nodal_values, title, colorbar_label, cmap, symmetric=False):
    value_min, value_max = _scalar_limits(nodal_values, symmetric=symmetric)

    #ax.add_collection(LineCollection(original_boundary_segments, colors="lightgrey", linewidths=1.4, zorder=1))

    surface = ax.tripcolor(
        triangulation,
        nodal_values,
        shading="gouraud",
        cmap=cmap,
        vmin=value_min,
        vmax=value_max,
        zorder=0,
    )
    ax.triplot(
        triangulation,
        color="black",
        linewidth=0.15,
        alpha=0.25,
        zorder=2,
    )

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.grid(False)

    return surface, colorbar_label

def plot_deformed_mesh_edges(displacement, stresses, mesh, deformation_scale, filename):
    """Plot deformed displacement edges and stress surfaces."""
    Q_plot = fem.functionspace(mesh, element("DG", mesh.basix_cell(), 1))
    V_plot = fem.functionspace(mesh, element("DG", mesh.basix_cell(), 1, shape=(mesh.geometry.dim,)))

    displacement_plot = fem.Function(V_plot)
    displacement_plot.interpolate(displacement)

    sigma_xx = fem.Function(Q_plot)
    sigma_yy = fem.Function(Q_plot)
    sigma_xy = fem.Function(Q_plot)
    sigma_xx.interpolate(fem.Expression(stresses[0, 0], Q_plot.element.interpolation_points))
    sigma_yy.interpolate(fem.Expression(stresses[1, 1], Q_plot.element.interpolation_points))
    sigma_xy.interpolate(fem.Expression(stresses[0, 1], Q_plot.element.interpolation_points))

    vtk_topology, _, geometry = plot.vtk_mesh(Q_plot)
    cells = vtk_topology.reshape((-1, 4))[:, 1:]

    displacement_values = displacement_plot.x.array.reshape((-1, mesh.geometry.dim))
    displacement_magnitude = np.linalg.norm(displacement_values, axis=1)

    original_points = geometry[:, :2]
    deformed_points = original_points + deformation_scale * displacement_values[:, :2]

    all_edges, boundary_edges = _unique_triangle_edges(cells)

    original_boundary_segments = [[original_points[i], original_points[j]] for i, j in boundary_edges]
    deformed_segments = [[deformed_points[i], deformed_points[j]] for i, j in all_edges]
    deformed_triangulation = mtri.Triangulation(deformed_points[:, 0], deformed_points[:, 1], cells)

    all_x = np.concatenate([original_points[:, 0], deformed_points[:, 0]])
    all_y = np.concatenate([original_points[:, 1], deformed_points[:, 1]])
    x_margin = 0.05 * max(float(np.ptp(all_x)), 1.0e-12)
    y_margin = 0.15 * max(float(np.ptp(all_y)), 1.0e-12)
    x_limits = (float(all_x.min() - x_margin), float(all_x.max() + x_margin))
    y_limits = (float(all_y.min() - y_margin), float(all_y.max() + y_margin))

    fields = [
        (
            _edge_average_values(displacement_magnitude, all_edges),
            "Displacement magnitude",
            "Displacement magnitude [m]",
            "viridis",
            False,
            "edges",
        ),
        (
            sigma_xx.x.array*1e-6,
            r"$\sigma_{xx}$",
            r"$\sigma_{xx}$ [MPa]",
            "coolwarm",
            True,
            "surface",
        ),
        (
            sigma_yy.x.array*1e-6,
            r"$\sigma_{yy}$",
            r"$\sigma_{yy}$ [MPa]",
            "coolwarm",
            True,
            "surface",
        ),
        (
            sigma_xy.x.array*1e-6,
            r"$\sigma_{xy}$",
            r"$\sigma_{xy}$ [MPa]",
            "coolwarm",
            True,
            "surface",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for ax, (values, title, colorbar_label, cmap, symmetric, plot_type) in zip(axes.flat, fields):
        if plot_type == "edges":
            plot_object, colorbar_label = _add_deformed_edge_field(
                ax,
                original_boundary_segments,
                deformed_segments,
                values,
                title,
                colorbar_label,
                cmap,
                symmetric=symmetric,
            )
        else:
            plot_object, colorbar_label = _add_deformed_surface_field(
                ax,
                original_boundary_segments,
                deformed_triangulation,
                values,
                title,
                colorbar_label,
                cmap,
                symmetric=symmetric,
            )
        ax.set_xlim(*x_limits)
        ax.set_ylim(*y_limits)
        fig.colorbar(plot_object, ax=ax, label=colorbar_label)

    fig.suptitle(f"Deformed configuration, deformation scale = {deformation_scale:g}")

    output_path = Figure_Output_Path(filename)
    fig.savefig(output_path, dpi=1200)
    print(f"Deformed mesh and stress plot saved to {output_path.resolve()}")
    plt.show(block=False)
    plt.pause(1.0)
    plt.close(fig)
# endregion Solid mechanics

# region Electrical-thermal plotting
def plot_electric_field(voltage, mesh, filename, param_label=""):
    """Plot the electric potential field."""
    Q_plot = fem.functionspace(mesh, element("Lagrange", mesh.basix_cell(), 1))

    voltage_plot = fem.Function(Q_plot)
    voltage_plot.interpolate(voltage)

    vtk_topology, _, geometry = plot.vtk_mesh(Q_plot)
    cells = vtk_topology.reshape((-1, 4))[:, 1:]
    triangulation = mtri.Triangulation(geometry[:, 0], geometry[:, 1], cells)

    fig, ax = plt.subplots(figsize=(10, 3), constrained_layout=True)
    image = ax.tripcolor(triangulation, voltage_plot.x.array, shading="gouraud", cmap="viridis")
    ax.triplot(triangulation, color="black", linewidth=0.12, alpha=0.20)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Electric potential")
    fig.colorbar(image, ax=ax, label="Voltage [V]")
    if param_label:
      fig.suptitle(param_label, fontsize=11)

    output_path = Figure_Output_Path(filename)
    fig.savefig(output_path, dpi=1200)
    print(f"Electric potential field saved to {output_path.resolve()}")
    plt.show(block=False)
    plt.pause(0.1)
    plt.close(fig)


def plot_electric_thermal_fields(voltage, temperature, mesh, filename, StudentName="", param_label="", info_text=""):
    """Plot electric potential and temperature fields on the same mesh."""
    Q_plot = fem.functionspace(mesh, element("Lagrange", mesh.basix_cell(), 1))

    voltage_plot = fem.Function(Q_plot)
    temperature_plot = fem.Function(Q_plot)
    voltage_plot.interpolate(voltage)
    temperature_plot.interpolate(temperature)

    vtk_topology, _, geometry = plot.vtk_mesh(Q_plot)
    cells = vtk_topology.reshape((-1, 4))[:, 1:]
    triangulation = mtri.Triangulation(geometry[:, 0], geometry[:, 1], cells)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    fields = [
        (voltage_plot.x.array, StudentName+", Electric potential", "Voltage [V]", "viridis"),
        (temperature_plot.x.array, StudentName+", Temperature", "Temperature [C]", "inferno"),
    ]

    for ax, (values, title, label, cmap) in zip(axes, fields):
        image = ax.tripcolor(triangulation, values, shading="gouraud", cmap=cmap)
        ax.triplot(triangulation, color="black", linewidth=0.12, alpha=0.20)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title)
        fig.colorbar(image, ax=ax, label=label)

    Add_Watermark(axes, StudentName)
    fig.get_layout_engine().set(hspace=0.08)

    if param_label:
        fig.suptitle(param_label, fontsize=11)

    if info_text:
        fig.supxlabel(info_text, fontsize=8)

    output_path = Figure_Output_Path(filename)
    fig.savefig(output_path, dpi=1200)
    print(f"Electric-thermal fields saved to {output_path.resolve()}")
    plt.show(block=False)
    plt.pause(0.1)
    plt.close(fig)

# endregion Electrical-thermal plotting

# region Fluid flow
class FlowPlotter:
    """Manages live display and MP4 animation of pressure, speed, and vorticity fields."""

    def __init__(self, up, mesh, velocity_inlet, L_Domain, H_Domain, animation_fps, bitrate=1200):
        self._up             = up
        self._mesh           = mesh
        self._velocity_inlet = velocity_inlet
        self._animation_writer = animation.FFMpegWriter(fps=animation_fps, bitrate=bitrate)
        self._animation_output = None

        # Linear P1 spaces for visualisation
        Q_plot = fem.functionspace(mesh, element("Lagrange", mesh.basix_cell(), 1))
        V_plot = fem.functionspace(mesh, element("Lagrange", mesh.basix_cell(), 1, shape=(mesh.geometry.dim,)))

        plot_topology, _, plot_geometry = plot.vtk_mesh(Q_plot)
        plot_cells = plot_topology.reshape((-1, 4))[:, 1:]
        self._triangulation = mtri.Triangulation(plot_geometry[:, 0], plot_geometry[:, 1], plot_cells)

        self._pressure_fn  = fem.Function(Q_plot)
        self._velocity_fn  = fem.Function(V_plot)
        self._vorticity_fn = fem.Function(Q_plot)
        self._vorticity_expr = fem.Expression(ufl.curl(up.sub(0)), Q_plot.element.interpolation_points)

        # Build figure with three subplots
        self._fig, self._axes = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True)
        for ax in self._axes:
            ax.set_aspect("equal")
            ax.set_xlim(0.0, L_Domain)
            ax.set_ylim(0.0, H_Domain)
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        pressure, speed, vorticity = self._compute_fields()
        p_min, p_max = self._scalar_limits(pressure)
        s_max        = max(velocity_inlet, float(speed.max()), 1.0e-12)
        v_min, v_max = self._scalar_limits(vorticity, symmetric=True)

        self._pressure_img  = self._axes[0].tripcolor(
            self._triangulation, pressure,  shading="gouraud", cmap="coolwarm", vmin=p_min, vmax=p_max)
        self._speed_img     = self._axes[1].tripcolor(
            self._triangulation, speed,     shading="gouraud", cmap="viridis",  vmin=0.0,   vmax=s_max)
        self._vorticity_img = self._axes[2].tripcolor(
            self._triangulation, vorticity, shading="gouraud", cmap="RdBu_r",   vmin=v_min, vmax=v_max)

        self._fig.colorbar(self._pressure_img,  ax=self._axes[0], label="Pressure")
        self._fig.colorbar(self._speed_img,     ax=self._axes[1], label="Velocity magnitude")
        self._fig.colorbar(self._vorticity_img, ax=self._axes[2], label="Vorticity")

    def _compute_fields(self):
        self._pressure_fn.interpolate(self._up.sub(1))
        self._velocity_fn.interpolate(self._up.sub(0))
        self._vorticity_fn.interpolate(self._vorticity_expr)
        velocity_values = self._velocity_fn.x.array.reshape((-1, self._mesh.geometry.dim))
        speed = np.linalg.norm(velocity_values, axis=1)
        return self._pressure_fn.x.array.copy(), speed, self._vorticity_fn.x.array.copy()

    @staticmethod
    def _scalar_limits(values, symmetric=False):
        v_min, v_max = float(np.min(values)), float(np.max(values))
        if symmetric:
            v_abs = max(abs(v_min), abs(v_max), 1.0e-12)
            return -v_abs, v_abs
        if np.isclose(v_min, v_max):
            pad = max(abs(v_min), 1.0) * 1.0e-12
            return v_min - pad, v_max + pad
        return v_min, v_max

    def saving(self, filename, dpi=100):
        """Context manager that opens the MP4 file and closes it on exit."""
        self._animation_output = Figure_Output_Path(filename)
        return self._animation_writer.saving(self._fig, str(self._animation_output), dpi)

    def update(self, time):
        """Redraw the figure, grab an animation frame, and return max speed."""
        pressure, speed, vorticity = self._compute_fields()
        
        self._pressure_img.set_array(pressure)
        self._pressure_img.set_clim(-1e-4, 1e-4)
        self._speed_img.set_array(speed)
        self._speed_img.set_clim(0.0, 2.0 * self._velocity_inlet)
        self._vorticity_img.set_array(vorticity)
        self._vorticity_img.set_clim(-0.005, 0.005)

        self._axes[0].set_title(f"Pressure, t = {time:.2f} s")
        self._axes[1].set_title("Velocity magnitude")
        self._axes[2].set_title("Signed vorticity")
        self._animation_writer.grab_frame()
        plt.pause(0.001)

    def save_final(self, filename="FluidFlow_final_fields.png", dpi=1200):
        """Save the current figure as a static image and close the window."""
        if self._animation_output is not None:
            print(f"Flow-field animation saved to {self._animation_output.resolve()}")
        output_path = Figure_Output_Path(filename)
        self._fig.savefig(output_path, dpi=dpi)
        print(f"Final fields saved to {output_path.resolve()}")
        plt.close(self._fig)

# endregion Fluid flow

# region Scalar field plotting
class ScalarPlotter:
    """Manages live display and MP4 animation of a single scalar field."""

    def __init__(self, c, mesh, c_max, L_Domain, H_Domain, animation_fps, label="Value", bitrate=1200):
        self._c                = c
        self._c_max            = max(abs(c_max), 1.0e-12)
        self._label            = label
        self._animation_writer = animation.FFMpegWriter(fps=animation_fps, bitrate=bitrate)
        self._animation_output = None

        # Linear P1 space for visualisation
        Q_plot = fem.functionspace(mesh, element("Lagrange", mesh.basix_cell(), 1))
        plot_topology, _, plot_geometry = plot.vtk_mesh(Q_plot)
        plot_cells = plot_topology.reshape((-1, 4))[:, 1:]
        self._triangulation = mtri.Triangulation(plot_geometry[:, 0], plot_geometry[:, 1], plot_cells)
        self._scalar_fn = fem.Function(Q_plot)

        # Build figure with one subplot
        self._fig, self._ax = plt.subplots(1, 1, figsize=(9, 9), constrained_layout=True)
        self._ax.set_aspect("equal")
        self._ax.set_xlim(0.0, L_Domain)
        self._ax.set_ylim(0.0, H_Domain)
        self._ax.set_xlabel("x")
        self._ax.set_ylabel("y")

        values = self._compute_field()
        self._img = self._ax.tripcolor(
            self._triangulation, values, shading="gouraud", cmap="viridis",
            vmin=0.0, vmax=self._c_max
        )
        self._fig.colorbar(self._img, ax=self._ax, label=label)

    def _compute_field(self):
        self._scalar_fn.interpolate(self._c)
        return self._scalar_fn.x.array.copy()

    def saving(self, filename, dpi=100):
        """Context manager that opens the MP4 file and closes it on exit."""
        self._animation_output = Figure_Output_Path(filename)
        return self._animation_writer.saving(self._fig, str(self._animation_output), dpi)

    def update(self, time):
        """Redraw the figure, grab an animation frame."""
        values = self._compute_field()
        self._img.set_array(values)
        self._img.set_clim(0.0, self._c_max)
        self._ax.set_title(f"{self._label}, t = {time:.2f} s")
        self._animation_writer.grab_frame()
        plt.pause(0.001)

    def save_final(self, filename="Concentration_final_fields.png", dpi=1200):
        """Save the current figure as a static image and close the window."""
        if self._animation_output is not None:
            print(f"Concentration animation saved to {self._animation_output.resolve()}")
        output_path = Figure_Output_Path(filename)
        self._fig.savefig(output_path, dpi=dpi)
        print(f"Final fields saved to {output_path.resolve()}")
        plt.close(self._fig)
# endregion