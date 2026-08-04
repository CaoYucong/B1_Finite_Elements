from basix.ufl import element, mixed_element
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from petsc4py import PETSc
import numpy as np
import ufl

def apply_solution_bcs(solution, solution_bcs):
    for bc in solution_bcs:
        bc.set(solution.x.array)
    solution.x.scatter_forward()

def Create_DOFs_Scalar(mesh, p_Scalar, facet_tags):
    """Create a scalar function space and return the function, test/trial functions, and a BC adder."""
    scalar_element = element("Lagrange", mesh.basix_cell(), p_Scalar)
    W = fem.functionspace(mesh, scalar_element)
    num_dofs = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
    print(f"Number of degrees of freedom: {num_dofs}")

    scalar_fn = fem.Function(W)
    scalar_fn2 = fem.Function(W)
    scalar_fn.x.array[:] = 0.0
    scalar_fn2.x.array[:] = 0.0

    scalar_test, scalar_trial = ufl.TestFunction(W), ufl.TrialFunction(W)

    facet_dim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
    add_dirichlet_bc_scalar = make_scalar_bc_adder(W, facet_tags, facet_dim)

    return scalar_fn, scalar_fn2, scalar_test, scalar_trial, add_dirichlet_bc_scalar


def make_scalar_bc_adder(W, facet_tags, facet_dim):
    """Return add_dirichlet_bc_scalar(tag_or_point, value=0.0) bound to this problem.

    tag_or_point:
        int        - apply Dirichlet BC on all DOFs of the tagged facets
        [x, y]     - pin the nearest DOF to the given coordinate point
    """
    def add_dirichlet_bc_scalar(tag_or_point, value=0.0):
        if isinstance(tag_or_point, int):
            dofs = fem.locate_dofs_topological(W, facet_dim, facet_tags.find(tag_or_point))
            return fem.dirichletbc(PETSc.ScalarType(value), dofs, W)
        else:
            coords = W.tabulate_dof_coordinates()[:, : W.mesh.geometry.dim]
            idx = int(np.argmin(np.linalg.norm(coords - np.asarray(tag_or_point), axis=1)))
            dof = np.asarray([idx], dtype=np.int32)
            return fem.dirichletbc(PETSc.ScalarType(value), dof, W)

    return add_dirichlet_bc_scalar

def Create_DOFs_Elasticity(mesh, p_Displacement, facet_tags):
    """Create a vector displacement space and return the solution, tests, trials, and a BC adder."""
    displacement_element = element("Lagrange", mesh.basix_cell(), p_Displacement, shape=(mesh.geometry.dim,))
    W = fem.functionspace(mesh, displacement_element)
    num_dofs = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
    print(f"Number of degrees of freedom: {num_dofs}")

    displacement = fem.Function(W)
    displacement.x.array[:] = 0.0

    displacement_test = ufl.TestFunction(W)
    displacement_trial = ufl.TrialFunction(W)

    facet_dim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
    add_dirichlet_bc_displacement = make_displacement_bc_adder(W, facet_tags, facet_dim)

    return displacement, displacement_test, displacement_trial, add_dirichlet_bc_displacement

def make_displacement_bc_adder(W, facet_tags, facet_dim):
    """Return add_dirichlet_bc_displacement(tag, value=(ux, uy)) for vector fields."""
    def add_dirichlet_bc_displacement(tag, value=None):
        if value is None:
            value = np.zeros(W.mesh.geometry.dim, dtype=PETSc.ScalarType)
        else:
            value = np.asarray(value, dtype=PETSc.ScalarType)

        dofs = fem.locate_dofs_topological(W, facet_dim, facet_tags.find(tag))
        return fem.dirichletbc(value, dofs, W)

    return add_dirichlet_bc_displacement

def Create_DOFs_FluidFlow(mesh, p_Flow, p_Pres, facet_tags):
    velocity_element = element("Lagrange", mesh.basix_cell(), p_Flow, shape=(mesh.geometry.dim,))
    pressure_element = element("Lagrange", mesh.basix_cell(), p_Pres)
    velocity_pressure_element = mixed_element([velocity_element, pressure_element])

    W = fem.functionspace(mesh, velocity_pressure_element)
    num_dofs = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
    print(f"Number of degrees of freedom: {num_dofs}")

    ## Create solution vector, test and trial functions, and set to zero
    up = fem.Function(W)
    up_n = fem.Function(W)
    up.x.array[:] = 0.0
    up_n.x.array[:] = 0.0

    u, p = ufl.split(up)
    u_n, p_n = ufl.split(up_n)
    u_test,  p_test  = ufl.TestFunctions(W)
    u_trial, p_trial = ufl.TrialFunctions(W)

    V,   _       = W.sub(0).collapse()
    Q,   Q_to_W  = W.sub(1).collapse()
    Q_to_W       = np.asarray(Q_to_W).reshape(-1)
    V_y, _       = W.sub(0).sub(1).collapse()

    facet_dim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
    add_dirichlet_bc_fluid = make_fluid_bc_adder(W, V, V_y, Q, Q_to_W, facet_tags, facet_dim)

    return up, up_n, u, p, u_n, p_n, u_test, p_test, u_trial, p_trial, add_dirichlet_bc_fluid


def make_fluid_bc_adder(W, V, V_y, Q, Q_to_W, facet_tags, facet_dim):
    """Return add_dirichlet_bc_fluid(field, tag_or_point, value=...) bound to this problem.

    field:
        "v"   - full velocity vector on tagged facets  (value: (vx, vy) tuple, default zero)
        "vy"  - y-velocity component on tagged facets  (value: scalar, default 0.0)
        "p"   - pin nearest pressure DOF to a point    (tag_or_point: [x, y] coordinate)
    """
    def add_dirichlet_bc_fluid(field, tag_or_point, value=0.0):
        if field == "v":
            dofs = fem.locate_dofs_topological((W.sub(0), V), facet_dim, facet_tags.find(tag_or_point))
            func = fem.Function(V)
            if hasattr(value, "__len__"):
                vx, vy = value
                func.interpolate(lambda x: np.vstack((vx * np.ones(x.shape[1]), vy * np.ones(x.shape[1]))))
            return fem.dirichletbc(func, dofs, W.sub(0))

        elif field == "vy":
            dofs = fem.locate_dofs_topological((W.sub(0).sub(1), V_y), facet_dim, facet_tags.find(tag_or_point))
            dofs = np.asarray(dofs[0], dtype=np.int32)
            return fem.dirichletbc(PETSc.ScalarType(value), dofs, W.sub(0).sub(1))

        elif field == "p":
            p_coords = Q.tabulate_dof_coordinates()[:, : Q.mesh.geometry.dim]
            idx = int(np.argmin(np.linalg.norm(p_coords - np.asarray(tag_or_point), axis=1)))
            dof = np.asarray([Q_to_W[idx]], dtype=np.int32)
            return fem.dirichletbc(PETSc.ScalarType(value), dof, W.sub(1))

        else:
            raise ValueError(f"Unknown BC field '{field}': use 'v', 'vy', or 'p'.")

    return add_dirichlet_bc_fluid
