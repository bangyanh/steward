"""MuJoCo assets and live scene instances used by the inventory worker."""

import hashlib

import mujoco
import numpy as np


def meshes(model):
    """Send compiled local vertices and local face indices once per model."""
    assets = {}
    for i in np.unique(
        model.geom_dataid[model.geom_type == mujoco.mjtGeom.mjGEOM_MESH]
    ):
        first_v, first_f = model.mesh_vertadr[i], model.mesh_faceadr[i]
        assets[i] = (
            model.mesh_vert[first_v : first_v + model.mesh_vertnum[i]],
            model.mesh_face[first_f : first_f + model.mesh_facenum[i]],
        )
    return assets


def frame(renderer, model):
    """Snapshot the active mjvScene instances and the centre-eye projection."""
    scene = renderer.scene
    geoms = scene.geoms[: scene.ngeom]
    if any(
        g.objtype != mujoco.mjtObj.mjOBJ_GEOM
        or g.type not in (5, 6, 7)
        or g.rgba[3] < 1
        for g in geoms
    ):
        raise ValueError(
            "inventory renderer requires opaque box, cylinder and mesh geometry"
        )
    ids = np.array([g.objid for g in geoms], np.int32)
    types = model.geom_type[ids]
    cam = mujoco.mjv_averageCamera(*scene.camera)
    if not scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE]:
        raise ValueError("inventory renderer requires back-face culling")
    if cam.orthographic:
        raise ValueError("inventory renderer requires a perspective camera")
    forward, up = cam.forward, cam.up
    right = np.cross(forward, up)
    return {
        "width": renderer.width,
        "height": renderer.height,
        "eye": cam.pos.copy(),
        "basis": np.column_stack((right / np.linalg.norm(right), up, forward)),
        "near": cam.frustum_near,
        "far": cam.frustum_far,
        "top": cam.frustum_top,
        "bottom": cam.frustum_bottom,
        "center": cam.frustum_center,
        "id": ids,
        "type": types,
        "mesh": np.where(types == 7, model.geom_dataid[ids], -1),
        "pos": np.array([g.pos for g in geoms]),
        "size": np.array([g.size for g in geoms]),
        "rotation": np.array([g.mat for g in geoms]).reshape(-1, 3, 3),
    }


def model_key(model):
    """Identify immutable render assets shared by the world view and sensor model copies."""
    digest = hashlib.sha256()
    for name in (
        "mesh_vert",
        "mesh_face",
        "mesh_facenormal",
        "mesh_normal",
        "mesh_facetexcoord",
        "mesh_texcoord",
        "mesh_vertadr",
        "mesh_faceadr",
        "mesh_normaladr",
        "mesh_texcoordadr",
        "mesh_vertnum",
        "mesh_facenum",
        "mesh_normalnum",
        "mesh_texcoordnum",
        "geom_dataid",
        "geom_type",
        "tex_data",
        "tex_adr",
        "tex_width",
        "tex_height",
        "tex_nchannel",
        "tex_type",
        "tex_colorspace",
    ):
        digest.update(getattr(model, name).tobytes())
    digest.update(
        np.asarray(
            [model.vis.quality.numquads, model.vis.quality.numslices], dtype=np.int32
        ).tobytes()
    )
    return digest.digest()


def appearance(model, mesh_assets):
    """Keep independent normal and UV indices at seams in the compiled mesh."""
    corners = {}
    for i in mesh_assets:
        faces = slice(
            model.mesh_faceadr[i], model.mesh_faceadr[i] + model.mesh_facenum[i]
        )
        normal = model.mesh_facenormal[faces]
        normals = model.mesh_normal[model.mesh_normaladr[i] + normal]
        uv = np.zeros((*normal.shape, 2), np.float32)
        if model.mesh_texcoordnum[i]:
            indices = model.mesh_facetexcoord[faces]
            valid = indices >= 0
            uv[valid] = model.mesh_texcoord[model.mesh_texcoordadr[i] + indices[valid]]
        corners[i] = normals, uv
    textures = []
    for i, start in enumerate(model.tex_adr):
        w, h, n = model.tex_width[i], model.tex_height[i], model.tex_nchannel[i]
        if model.tex_type[i] != mujoco.mjtTexture.mjTEXTURE_2D or n != 3:
            raise ValueError("inventory requires two-dimensional RGB textures")
        pixels = model.tex_data[start : start + w * h * n].reshape(h, w, n)
        textures.append(
            (pixels, model.tex_colorspace[i] == mujoco.mjtColorSpace.mjCOLORSPACE_SRGB)
        )
    return {"corners": corners, "textures": textures}


def color_frame(renderer, model):
    result = frame(renderer, model)
    scene = renderer.scene
    geoms = scene.geoms[: scene.ngeom]
    lights = scene.lights[: scene.nlight]
    if any(
        l.type != mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        or (l.castshadow and scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW])
        for l in lights
    ):
        raise ValueError(
            "inventory shading requires directional lights without cast shadows"
        )
    for name in ("rgba", "specular", "shininess", "emission"):
        result[name] = np.asarray([getattr(g, name) for g in geoms], dtype=np.float32)
    material = np.array([g.matid for g in geoms])
    texture = np.full(len(geoms), -1, np.int32)
    repeat = np.ones((len(geoms), 2), np.float32)
    valid = material >= 0
    texture[valid] = model.mat_texid[
        material[valid], mujoco.mjtTextureRole.mjTEXROLE_RGB
    ]
    repeat[valid] = model.mat_texrepeat[material[valid]]
    if any(t >= 0 and not g.texcoord for g, t in zip(geoms, texture)):
        raise ValueError("textured inventory geometry requires explicit mesh UVs")
    result.update(
        numquads=max(1, int(model.vis.quality.numquads)),
        texture=texture,
        repeat=repeat,
        samples=int(model.vis.quality.offsamples),
        lights=[
            {k: getattr(l, k).copy() for k in ("dir", "ambient", "diffuse", "specular")}
            for l in lights
        ],
    )
    return result
