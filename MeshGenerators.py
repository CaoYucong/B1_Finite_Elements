
from dolfinx.io import gmsh as dolfinx_gmsh
import gmsh
from mpi4py import MPI
import matplotlib.pyplot as plt
from matplotlib import animation
from dolfinx import fem, mesh as dmesh, plot
import numpy as np
from Utility_Functions import Figure_Output_Path, Add_Watermark

## Boundary tags — used to label mesh regions in gmsh and look them up in dolfinx
INLET_TAG    = 1
OUTLET_TAG   = 2
WALLS_TAG    = 3
CYLINDER_TAG = 4

def plot_mesh(mesh, filename=None, title="Finite element mesh", StudentName=""):
    """Plot the FEniCSx mesh and save a PNG copy."""
    vtk_topology, _, geometry = plot.vtk_mesh(mesh, mesh.topology.dim)
    cells = vtk_topology.reshape((-1, 4))[:, 1:]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.triplot(geometry[:, 0], geometry[:, 1], np.asarray(cells), color="black", linewidth=0.25)

    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    Add_Watermark(ax, StudentName)
    fig.tight_layout()

    if filename:
        output_path = Figure_Output_Path(filename)
        fig.savefig(output_path, dpi=1200)
        print(f"Mesh plot saved to {output_path.resolve()}")

    plt.show(block=False)
    plt.pause(0.1)

def generate_mesh_Rectangle(L_Domain, H_Domain, dx):
    """Create a triangular FEniCSx mesh for a rectangular domain."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    gmsh.model.add("rectangular_domain")
    rectangle = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, L_Domain, H_Domain)
    gmsh.model.occ.synchronize()

    mesh_surfaces = [tag for dim, tag in [(2, rectangle)] if dim == 2]
    gmsh.model.addPhysicalGroup(2, mesh_surfaces, tag=1)
    gmsh.model.setPhysicalName(2, 1, "Interior")

    boundary_curves = gmsh.model.getBoundary(
        [(2, tag) for tag in mesh_surfaces], oriented=False
    )
    inlet_curves, outlet_curves, wall_curves = [], [], []
    for dim, tag in boundary_curves:
        if dim != 1:
            continue
        x_min, y_min, _, x_max, y_max, _ = gmsh.model.getBoundingBox(dim, tag)
        if x_max < 1.0e-6:
            inlet_curves.append(tag)
        elif x_min > L_Domain - 1.0e-6:
            outlet_curves.append(tag)
        else:
            wall_curves.append(tag)

    gmsh.model.addPhysicalGroup(1, inlet_curves, INLET_TAG)
    gmsh.model.setPhysicalName(1, INLET_TAG, "Inlet")
    gmsh.model.addPhysicalGroup(1, outlet_curves, OUTLET_TAG)
    gmsh.model.setPhysicalName(1, OUTLET_TAG, "Outlet")
    gmsh.model.addPhysicalGroup(1, wall_curves, WALLS_TAG)
    gmsh.model.setPhysicalName(1, WALLS_TAG, "Walls")

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", dx)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", dx)
    gmsh.model.mesh.generate(2)

    mesh_data = dolfinx_gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2)
    gmsh.finalize()

    return mesh_data.mesh, mesh_data.facet_tags

def _line_intersection(point_a, direction_a, point_b, direction_b):
    matrix = np.column_stack((direction_a, -direction_b))
    rhs = point_b - point_a

    if abs(np.linalg.det(matrix)) < 1.0e-12:
        return 0.5 * (point_a + point_b)

    scales = np.linalg.solve(matrix, rhs)
    return point_a + scales[0] * direction_a

def _add_polyline_strip(points, width, mesh_size):
    """Create one mitered strip around a polyline and return its surface tag."""
    centerline = [np.asarray(point, dtype=float) for point in points]
    segment_directions = []
    segment_normals = []

    for point_a, point_b in zip(centerline[:-1], centerline[1:]):
        direction = point_b - point_a
        direction /= np.linalg.norm(direction)
        segment_directions.append(direction)
        segment_normals.append(np.asarray([-direction[1], direction[0]]))

    left_points = [centerline[0] + 0.5 * width * segment_normals[0]]
    right_points = [centerline[0] - 0.5 * width * segment_normals[0]]

    for i in range(1, len(centerline) - 1):
        point = centerline[i]
        left_points.append(
            _line_intersection(
                point + 0.5 * width * segment_normals[i - 1],
                segment_directions[i - 1],
                point + 0.5 * width * segment_normals[i],
                segment_directions[i],
            )
        )
        right_points.append(
            _line_intersection(
                point - 0.5 * width * segment_normals[i - 1],
                segment_directions[i - 1],
                point - 0.5 * width * segment_normals[i],
                segment_directions[i],
            )
        )

    left_points.append(centerline[-1] + 0.5 * width * segment_normals[-1])
    right_points.append(centerline[-1] - 0.5 * width * segment_normals[-1])

    corners = left_points + right_points[::-1]
    gmsh_points = [gmsh.model.occ.addPoint(float(x), float(y), 0.0, mesh_size) for x, y in corners]
    lines = [gmsh.model.occ.addLine(gmsh_points[i], gmsh_points[(i + 1) % len(gmsh_points)]) for i in range(len(gmsh_points))]
    curve_loop = gmsh.model.occ.addCurveLoop(lines)
    return gmsh.model.occ.addPlaneSurface([curve_loop])

def generate_mesh_ZigZagConductor(L_Domain, H_Domain, pad_length, path_width, dx_pad, dx_path):
    """Create a mesh for two wide pads joined by a thin smooth PCB-style trace."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    gmsh.model.add("smooth_pcb_trace")

    left_pad = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, pad_length, H_Domain)
    right_pad = gmsh.model.occ.addRectangle(L_Domain - pad_length, 0.0, 0.0, pad_length, H_Domain)

    x_start = pad_length * 0.75
    x_end = L_Domain - pad_length * 0.75
    trace_length = x_end - x_start
    wave_amplitude = 0.30 * H_Domain
    wave_periods = 3.0
    number_of_points = 80

    centerline = []
    for t in np.linspace(0.0, 1.0, number_of_points):
        x = x_start + trace_length * t
        y = H_Domain / 2 + wave_amplitude * np.sin(2.0 * np.pi * wave_periods * t)
        centerline.append((x, y))

    pcb_trace = _add_polyline_strip(centerline, path_width, dx_path)

    gmsh.model.occ.synchronize()

    conductor, _ = gmsh.model.occ.fuse(
        [(2, left_pad), (2, right_pad)],
        [(2, pcb_trace)],
        removeObject=True,
        removeTool=True,
    )
    gmsh.model.occ.synchronize()

    conductor_surfaces = [tag for dim, tag in conductor if dim == 2]
    if not conductor_surfaces:
        conductor_surfaces = [tag for dim, tag in gmsh.model.getEntities(dim=2)]

    gmsh.model.addPhysicalGroup(2, conductor_surfaces, tag=1)
    gmsh.model.setPhysicalName(2, 1, "Conductor")

    boundary_curves = gmsh.model.getBoundary([(2, tag) for tag in conductor_surfaces], oriented=False)
    inlet_curves, outlet_curves, wall_curves = [], [], []
    trace_curves = []
    for dim, tag in boundary_curves:
        if dim != 1:
            continue
        x_min, y_min, _, x_max, y_max, _ = gmsh.model.getBoundingBox(dim, tag)
        if x_max < 1.0e-6:
            inlet_curves.append(tag)
        elif x_min > L_Domain - 1.0e-6:
            outlet_curves.append(tag)
        else:
            wall_curves.append(tag)
            is_horizontal_pad_edge = (abs(y_min) < 1.0e-6 and abs(y_max) < 1.0e-6) or (abs(y_min - H_Domain) < 1.0e-6 and abs(y_max - H_Domain) < 1.0e-6)
            if not is_horizontal_pad_edge:
                trace_curves.append(tag)

    gmsh.model.addPhysicalGroup(1, inlet_curves, INLET_TAG)
    gmsh.model.setPhysicalName(1, INLET_TAG, "Current input")
    gmsh.model.addPhysicalGroup(1, outlet_curves, OUTLET_TAG)
    gmsh.model.setPhysicalName(1, OUTLET_TAG, "Ground")
    gmsh.model.addPhysicalGroup(1, wall_curves, WALLS_TAG)
    gmsh.model.setPhysicalName(1, WALLS_TAG, "Insulated walls")

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", dx_path)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", dx_pad)

    if trace_curves:
        distance_field = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance_field, "CurvesList", trace_curves)
        gmsh.model.mesh.field.setNumber(distance_field, "Sampling", 120)

        grading_field = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(grading_field, "InField", distance_field)
        gmsh.model.mesh.field.setNumber(grading_field, "SizeMin", dx_path)
        gmsh.model.mesh.field.setNumber(grading_field, "SizeMax", dx_pad)
        gmsh.model.mesh.field.setNumber(grading_field, "DistMin", 0.5 * path_width)
        gmsh.model.mesh.field.setNumber(grading_field, "DistMax", 0.85 * H_Domain)
        gmsh.model.mesh.field.setAsBackgroundMesh(grading_field)

    gmsh.model.mesh.generate(2)

    mesh_data = dolfinx_gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2)
    gmsh.finalize()

    return mesh_data.mesh, mesh_data.facet_tags

def generate_mesh_Cylinder(L_Domain, H_Domain, x_Cylinder, y_Cylinder, R_Cylinder, dx_cylinder, dx_wake, dx):
    """Create a triangular FEniCSx mesh for a 2D channel with a circular cylinder."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    gmsh.model.add("flow_around_cylinder")

    channel = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, L_Domain, H_Domain)
    cylinder = gmsh.model.occ.addDisk(x_Cylinder, y_Cylinder, 0.0, R_Cylinder* (1.0 + 2e-2), R_Cylinder )
    gmsh.model.occ.rotate([(2, cylinder)], x_Cylinder, y_Cylinder, 0.0, 0.0, 0.0, 1.0, np.pi / 4)
    
    fluid_domain, _ = gmsh.model.occ.cut([(2, channel)], [(2, cylinder)])
    gmsh.model.occ.synchronize()

    fluid_surfaces = [tag for dim, tag in fluid_domain if dim == 2]
    gmsh.model.addPhysicalGroup(2, fluid_surfaces, tag=1)
    gmsh.model.setPhysicalName(2, 1, "Fluid")

    boundary_curves = gmsh.model.getBoundary([(2, tag) for tag in fluid_surfaces], oriented=False)
    cylinder_curves, inlet_curves, outlet_curves, wall_curves = [], [], [], []
    cyl_tolerance = 0.1 * R_Cylinder
    for dim, tag in boundary_curves:
        if dim != 1:
            continue
        x_min, y_min, _, x_max, y_max, _ = gmsh.model.getBoundingBox(dim, tag)
        if (
            x_min >= x_Cylinder - R_Cylinder - cyl_tolerance
            and x_max <= x_Cylinder + R_Cylinder + cyl_tolerance
            and y_min >= y_Cylinder - R_Cylinder - cyl_tolerance
            and y_max <= y_Cylinder + R_Cylinder + cyl_tolerance
        ):
            cylinder_curves.append(tag)
        elif x_max < 1.0e-6:
            inlet_curves.append(tag)
        elif x_min > L_Domain - 1.0e-6:
            outlet_curves.append(tag)
        else:
            wall_curves.append(tag)

    if not cylinder_curves:
        raise RuntimeError("Could not identify the cylinder boundary curves.")

    gmsh.model.addPhysicalGroup(1, inlet_curves,    INLET_TAG)
    gmsh.model.setPhysicalName(1, INLET_TAG,    "Inlet")
    gmsh.model.addPhysicalGroup(1, outlet_curves,   OUTLET_TAG)
    gmsh.model.setPhysicalName(1, OUTLET_TAG,   "Outlet")
    gmsh.model.addPhysicalGroup(1, wall_curves,     WALLS_TAG)
    gmsh.model.setPhysicalName(1, WALLS_TAG,    "Walls")
    gmsh.model.addPhysicalGroup(1, cylinder_curves, CYLINDER_TAG)
    gmsh.model.setPhysicalName(1, CYLINDER_TAG, "Cylinder")

    distance_from_cylinder = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance_from_cylinder, "CurvesList", sorted(set(cylinder_curves)))
    gmsh.model.mesh.field.setNumber(distance_from_cylinder, "Sampling", 100)

    cylinder_refinement = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(cylinder_refinement, "InField", distance_from_cylinder)
    gmsh.model.mesh.field.setNumber(cylinder_refinement, "SizeMin", dx_cylinder)
    gmsh.model.mesh.field.setNumber(cylinder_refinement, "SizeMax", dx)
    gmsh.model.mesh.field.setNumber(cylinder_refinement, "DistMin", 0.5 * R_Cylinder)
    gmsh.model.mesh.field.setNumber(cylinder_refinement, "DistMax", 2.0 * R_Cylinder)

    wake_refinement = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(wake_refinement, "VIn", dx_wake)
    gmsh.model.mesh.field.setNumber(wake_refinement, "VOut", dx)
    gmsh.model.mesh.field.setNumber(wake_refinement, "XMin", x_Cylinder + R_Cylinder)
    gmsh.model.mesh.field.setNumber(wake_refinement, "XMax", L_Domain)
    gmsh.model.mesh.field.setNumber(wake_refinement, "YMin", max(0.0, y_Cylinder - 3.0 * R_Cylinder))
    gmsh.model.mesh.field.setNumber(wake_refinement, "YMax", min(H_Domain, y_Cylinder + 3.0 * R_Cylinder))
    gmsh.model.mesh.field.setNumber(wake_refinement, "Thickness", R_Cylinder)

    refinement = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(refinement, "FieldsList", [cylinder_refinement, wake_refinement])
    gmsh.model.mesh.field.setAsBackgroundMesh(refinement)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", dx_cylinder)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", dx)
    gmsh.model.mesh.generate(2)

    mesh_data = dolfinx_gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2)
    gmsh.finalize()

    return mesh_data.mesh, mesh_data.facet_tags
