from typing import Union, Optional
import numpy as np
import mujoco as mj

MJ_GEOM_TYPES: dict[mj.mjtGeom, str] = {
    mj.mjtGeom.mjGEOM_MESH: 'mesh',
    mj.mjtGeom.mjGEOM_BOX: 'box',
    mj.mjtGeom.mjGEOM_SPHERE: 'sphere',
    mj.mjtGeom.mjGEOM_CYLINDER: 'cylinder',
    mj.mjtGeom.mjGEOM_CAPSULE: 'capsule',
    mj.mjtGeom.mjGEOM_ELLIPSOID: 'ellipsoid'
}


def mj_data_geom_pose(data: mj.MjData, geom_name_id: Union[int, str]) -> np.ndarray:
    geom = data.geom(geom_name_id)
    geom_xquat = np.zeros(4)
    mj.mju_mat2Quat(geom_xquat, geom.xmat)
    return np.concat([geom.xpos, geom_xquat])


def mj_model_mesh_data(model: mj.MjModel, meshid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retrieve the vertices, faces & vertex normals of a specified mesh from a MuJoCo model.

    Args:
        model :mj.MjModel The MuJoCo model
        meshid :int The index of the mesh to retrieve.

    Result:
        tuple[np.ndarray, np.ndarray]
        Vertices (N, 3) and faces (M, 3), Vert-normals(N,3) of the mesh.
    """
    vertadr = model.mesh_vertadr[meshid]
    vertnum = model.mesh_vertnum[meshid]
    vertices = model.mesh_vert[vertadr: vertadr + vertnum, :]

    faceadr = model.mesh_faceadr[meshid]
    facenum = model.mesh_facenum[meshid]
    faces = model.mesh_face[faceadr: faceadr + facenum]

    normaladr = model.mesh_normaladr[meshid]
    normalnum = model.mesh_normalnum[meshid]
    normals = model.mesh_normal[normaladr: normaladr + normalnum]

    return vertices, faces, normals


def mj_model_geom_mesh_data(model: mj.MjModel, geom_name_id: Union[int, str]) \
        -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    geom = model.geom(geom_name_id)
    if geom.type != mj.mjtGeom.mjGEOM_MESH:
        return None
    geom_id = geom.id
    mesh_id = model.geom_dataid[geom_id]
    assert mesh_id < model.nmesh
    return mj_model_mesh_data(model, mesh_id)
