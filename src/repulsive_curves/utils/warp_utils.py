from typing import Union
import torch
import numpy as np
import warp as wp
import mujoco as mj
from repulsive_curves.utils.mj_utils import MJ_GEOM_TYPES, mj_model_geom_mesh_data, mj_data_geom_pose


def wp_pose_to_mj(wp_pose: np.ndarray) -> np.ndarray:
    # NOTE: warp quaternion quat is XYZW
    return np.concat([wp_pose[:3], np.array([wp_pose[6], wp_pose[3],
                                             wp_pose[4], wp_pose[5]])])


def wp_transform_from_mj(mj_transform: Union[np.ndarray, torch.Tensor]) -> wp.transform:
    return wp.transform(wp.vec3(mj_transform[:3]), wp.quat(mj_transform[4],
                                                           mj_transform[5],
                                                           mj_transform[6],
                                                           mj_transform[3]))


def mj_transform_from_wp(wp_transform: wp.transform) -> np.ndarray:
    wp_quat = np.array(wp_transform.q)
    return np.concat([np.array(wp_transform.p), np.array([wp_quat[3], wp_quat[0],
                                                          wp_quat[1], wp_quat[2]])])


def wp_create_kernel_tile_array(array_size: int):
    ARRAY_SIZE_C = wp.constant(array_size)

    @wp.kernel
    def wp_kernel_tile_array(a: wp.array(dtype=Any),
                             # output
                             b: wp.array(dtype=Any)):
        i = wp.tid()
        b_offset = i * array_size
        a_tiled = wp.tile_load(a, shape=(ARRAY_SIZE_C,), offset=(0,), storage="shared")
        wp.tile_store(b, a_tiled, offset=(b_offset,))

    return wp_kernel_tile_array


@wp.kernel
def wp_kernel_set_body_pose(body_id: int,
                            body_pos: wp.array2d(dtype=wp.vec3),
                            body_quat: wp.array2d(dtype=wp.quat),
                            pos: wp.vec3, quat: wp.quat):
    worldid = wp.tid()
    body_pos[worldid, body_id] = pos
    body_quat[worldid, body_id] = quat


@wp.kernel
def wp_kernel_default_set_joint_targets(
        controls: wp.array(dtype=wp.float32, ndim=2),
        joint_ids: wp.array(dtype=wp.int32, ndim=2),
        joint_qd_starts: wp.array(dtype=wp.int32),
        joint_limit_lowers: wp.array(dtype=wp.float32),
        joint_limit_uppers: wp.array(dtype=wp.float32),
        world_time: wp.array(dtype=wp.float32),
        sim_dt: float,
        kinematic_mode: bool,
        # outputs
        joint_targets: wp.array(dtype=wp.float32),
        joint_parent_xform: wp.array(dtype=wp.transform)
):
    world_id = wp.tid()
    # t = world_time[world_id]
    ctrl = controls[world_id]
    joint_id = joint_ids[world_id]

    # Move joints
    for i in range(len(joint_id)):
        jid = joint_id[i]
        if kinematic_mode:
            joint_targets[jid] = ctrl[i]
        else:
            joint_dof_id = joint_qd_starts[jid]
            joint_targets[joint_dof_id] = wp.clamp(ctrl[i],
                                                   joint_limit_lowers[joint_dof_id], joint_limit_uppers[joint_dof_id])
            # wp.printf("%d %d %f\n", i, joint_dof_id, joint_targets[joint_dof_id])


@wp.kernel
def wp_kernel_transform_mesh_points(
        # inputs
        mesh_points: wp.array(dtype=wp.vec3),
        transform: wp.transform,
        scaling: wp.vec3,
        # outputs
        transformed_mesh_points: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    # First scale the body points expressed in body-centric coordinate system
    transformed_mesh_points[tid] = wp.cw_mul(scaling, mesh_points[tid])

    # Now transform the scaled points
    transformed_mesh_points[tid] = \
        wp.transform_point(transform, transformed_mesh_points[tid])


@wp.kernel
def wp_kernel_compute_vertex_normals(
        # inputs
        vertices: wp.array(dtype=wp.vec3),
        indices: wp.array(dtype=int),
        # outputs
        vertex_normals: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()

    i0 = indices[tid * 3 + 0]
    i1 = indices[tid * 3 + 1]
    i2 = indices[tid * 3 + 2]

    p0 = vertices[i0]
    p1 = vertices[i1]
    p2 = vertices[i2]

    # face normal
    n = wp.cross(p1 - p0, p2 - p0)
    l = wp.length(n)
    if l > 0.0:
        n = n / l

    # accumulate
    wp.atomic_add(vertex_normals, i0, n)
    wp.atomic_add(vertex_normals, i1, n)
    wp.atomic_add(vertex_normals, i2, n)


@wp.kernel
def wp_kernel_get_closest_points_to_mesh(points: wp.array(dtype=wp.vec3, ndim=1), wp_mesh_id: wp.uint64,
                                         out_points: wp.array(dtype=wp.vec3, ndim=1),
                                         out_distances: wp.array(dtype=float, ndim=1),
                                         out_gradients: wp.array(dtype=wp.vec3, ndim=1)):
    tid = wp.tid()
    max_dist = 1e8
    point = points[tid]
    res = wp.mesh_query_point_sign_parity(wp_mesh_id, point, max_dist)

    # If a positive return on distance check, then calculate response
    # Refer to [MeshQueryPoint]
    if res.result:
        sign = res.sign
        face_idx = res.face
        bary_u = res.u  # Barycentric u coordinate of the closest point
        bary_v = res.v  # Barycentric u coordinate of the closest point

        # First get the closest point on the mesh to the body point
        closest_point = wp.mesh_eval_position(wp_mesh_id, face_idx, bary_u, bary_v)
        out_points[tid] = closest_point

        # Create signed distance. Positive is outside or 0, negative is inside.
        delta = point - closest_point
        dist = wp.length(delta)
        out_distances[tid] = sign * dist

        if dist > 1e-5:
            # Gradient points from surface toward query point, scaled by sign
            # When outside (sign > 0): gradient points away from surface (correct for SDF)
            # When inside (sign < 0): gradient points toward surface (correct for SDF)
            out_gradients[tid] = sign * (delta / dist)
        else:
            # Point is exactly on surface - use face normal
            # Get the face normal from the mesh
            mesh = wp.mesh_get(wp_mesh_id)
            i0 = mesh.indices[face_idx * 3 + 0]
            i1 = mesh.indices[face_idx * 3 + 1]
            i2 = mesh.indices[face_idx * 3 + 2]
            v0 = mesh.points[i0]
            v1 = mesh.points[i1]
            v2 = mesh.points[i2]
            face_normal = wp.normalize(wp.cross(v1 - v0, v2 - v0))
            out_gradients[tid] = sign * face_normal


def wp_get_closest_points_to_mesh(points: Union[np.ndarray, torch.Tensor], wp_mesh: wp.Mesh, device: str) \
        -> tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    points_are_numpy = isinstance(points, np.ndarray)
    if points.ndim == 1:
        points = points[None, :]
    elif points.ndim != 2:
        assert f"points' ndim must be either 1 or 2: {points.ndim}"
    points_num = len(points)
    closest_points = wp.zeros(points_num, dtype=wp.vec3, device=device)
    closest_distances = wp.zeros(points_num, dtype=float, device=device)
    closest_gradients = wp.zeros(points_num, dtype=wp.vec3, device=device)
    wp.launch(kernel=wp_kernel_get_closest_points_to_mesh,
              dim=points_num,
              inputs=[wp.from_numpy(points, dtype=wp.vec3, device=device) if points_are_numpy else
                      wp.from_torch(points, dtype=wp.vec3, device=device), wp_mesh.id],
              outputs=[closest_points, closest_distances, closest_gradients])
    if points_are_numpy:
        return closest_points.numpy().squeeze(), closest_distances.numpy().squeeze(), closest_gradients.numpy().squeeze()
    else:
        return (wp.to_torch(closest_points, device=device),
                wp.to_torch(closest_distances, device=device),
                wp.to_torch(closest_gradients, device=device))


def wp_get_closest_points_to_mesh_extra(points: Union[np.ndarray, torch.Tensor], wp_mesh: wp.Mesh,
                                        closest_points: wp.array(dtype=wp.vec3, ndim=1),
                                        closest_distances: wp.array(dtype=float, ndim=1),
                                        closest_gradients: wp.array(dtype=wp.vec3, ndim=1),
                                        device: str):
    points_are_numpy = isinstance(points, np.ndarray)
    wp.launch(kernel=wp_kernel_get_closest_points_to_mesh,
              dim=len(points),
              inputs=[wp.from_numpy(points, dtype=wp.vec3, device=device) if points_are_numpy else
                      wp.from_torch(points, dtype=wp.vec3), wp_mesh.id],
              outputs=[closest_points, closest_distances, closest_gradients])


def wp_geom_verts_indices_from_mj(mj_model: mj.MjModel, geom_name_id: Union[int, str], device: str,
                                  requires_grad: bool = False) -> tuple[wp.array, wp.array]:
    geom = mj_model.geom(geom_name_id)
    geom_name = geom.name
    geom_id = geom.id
    geom_type = mj.mjtGeom(geom.type[0])
    geom_type_name = MJ_GEOM_TYPES[geom_type]
    geom_size = 2 * mj_model.geom_size[geom_id]

    assert geom_type == mj.mjtGeom.mjGEOM_MESH, f"geom type {geom_type.name} is not supported"
    geom_vertices, geom_faces, geom_vertex_normals = mj_model_geom_mesh_data(mj_model, geom_name_id)
    geom_wp_verts = wp.array(data=geom_vertices, dtype=wp.vec3, device=device, requires_grad=requires_grad)
    geom_wp_indices = wp.array(data=geom_faces, dtype=int, device=device, requires_grad=requires_grad)
    return geom_wp_verts, geom_wp_indices


def wp_geom_mesh_from_mj(mj_model: mj.MjModel, mj_data: mj.MjData, geom_name_id: Union[int, str], device: str,
                         requires_grad: bool = False) -> wp.Mesh:
    geom_pose = mj_data_geom_pose(mj_data, geom_name_id)
    # NOTE: This verts/indices extraction should have already account for geom's size or mesh scale!
    geom_wp_verts, geom_wp_indices = wp_geom_verts_indices_from_mj(mj_model, geom_name_id, device, requires_grad)
    geom_scale = wp.vec3(1, 1, 1)

    # Transform points from [object_model]'s mesh frame to world frame using [object_transform]
    wp.launch(kernel=wp_kernel_transform_mesh_points,
              dim=len(geom_wp_verts),
              inputs=[geom_wp_verts, wp_transform_from_mj(geom_pose),
                      geom_scale],
              outputs=[geom_wp_verts],
              device=device)

    geom_wp_mesh = wp.Mesh(points=geom_wp_verts, indices=geom_wp_indices.flatten())
    geom_wp_mesh.refit()
    return geom_wp_mesh
