"""
Fast Multi-View Photo Projection + 3D Gaussian kNN Texture Baker (Zero-Compile, Windows GPU/CPU).

Used when `optimizeTexture=False` (Fast Mode) in Plan A, and also reusable by Plan B (`GenSfM-Lite`).
Projects colors directly from the 2-4 input photos using solved cameras with normal-weighted
visibility, and fills occluded/back-side UV texels smoothly from 3D Gaussian SH0 colors via
kNN interpolation (`scipy.spatial.cKDTree`) + seam dilation (`cv2.inpaint`).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree


_SH_C0 = 0.28209479177387814


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(norms, 1e-8)).astype(np.float32)


def _rasterize_uv_barycentric_cpu(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rasterize mesh triangles into UV atlas space `(texture_size, texture_size)` on CPU.
    Returns:
      - pos_map:    (T, T, 3) float32 3D position per UV texel
      - norm_map:   (T, T, 3) float32 3D unit normal per UV texel
      - valid_mask: (T, T) bool mask of covered UV texels
    """
    t = int(texture_size)
    pos_map = np.zeros((t, t, 3), dtype=np.float32)
    norm_map = np.zeros((t, t, 3), dtype=np.float32)
    valid_mask = np.zeros((t, t), dtype=bool)

    # Convert UV (u in [0,1] left->right, v in [0,1] bottom->top) to image (x, y top->bottom)
    uv_px = np.empty((uvs.shape[0], 2), dtype=np.float32)
    uv_px[:, 0] = np.clip(uvs[:, 0], 0.0, 1.0) * (t - 1)
    uv_px[:, 1] = (1.0 - np.clip(uvs[:, 1], 0.0, 1.0)) * (t - 1)

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = uv_px[i0], uv_px[i1], uv_px[i2]
        min_x = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        max_x = min(t - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        min_y = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        max_y = min(t - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if min_x > max_x or min_y > max_y:
            continue

        v0 = p1 - p0
        v1 = p2 - p0
        denom = float(v0[0] * v1[1] - v1[0] * v0[1])
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        xs = np.arange(min_x, max_x + 1, dtype=np.float32)
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        dx = gx - p0[0]
        dy = gy - p0[1]

        w1 = (dx * v1[1] - dy * v1[0]) * inv_denom
        w2 = (v0[0] * dy - v0[1] * dx) * inv_denom
        w0 = 1.0 - w1 - w2

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        iy, ix = np.nonzero(inside)
        py = min_y + iy
        px = min_x + ix
        a0 = w0[iy, ix, None]
        a1 = w1[iy, ix, None]
        a2 = w2[iy, ix, None]

        pos_map[py, px] = a0 * vertices[i0] + a1 * vertices[i1] + a2 * vertices[i2]
        n_interp = a0 * normals[i0] + a1 * normals[i1] + a2 * normals[i2]
        n_len = np.linalg.norm(n_interp, axis=-1, keepdims=True)
        norm_map[py, px] = n_interp / np.maximum(n_len, 1e-8)
        valid_mask[py, px] = True

    return pos_map, norm_map, valid_mask


def bake_texture_fast_projection_knn(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    input_images_rgb: Sequence[np.ndarray],
    input_masks: Optional[Sequence[np.ndarray]],
    extrinsics: Sequence[np.ndarray],
    intrinsics: Sequence[np.ndarray],
    gaussian_xyz: Optional[np.ndarray] = None,
    gaussian_rgb01: Optional[np.ndarray] = None,
    texture_size: int = 1024,
    knn_k: int = 8,
) -> np.ndarray:
    """
    Fast texture baking combining:
      1) Normal-weighted multi-view photo projection from the 2-4 input views (with soft occlusion check)
      2) Smooth kNN color transfer from 3D Gaussian positions/colors for occluded back-side texels
      3) OpenCV Telea inpainting for UV chart borders / seams

    All geometry & extrinsics are in GenSfM's Z-up data coordinate frame.
    Returns `(texture_size, texture_size, 3)` uint8 RGB texture (row 0 = TOP).
    """
    verts = np.asarray(vertices, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    normals = _compute_vertex_normals(verts, f_arr)

    pos_map, norm_map, valid_mask = _rasterize_uv_barycentric_cpu(verts, normals, f_arr, uv_arr, texture_size)
    vy, vx = np.nonzero(valid_mask)
    if vy.size == 0:
        return np.full((texture_size, texture_size, 3), 180, dtype=np.uint8)

    pts_3d = pos_map[vy, vx]   # (M, 3)
    nrm_3d = norm_map[vy, vx]  # (M, 3)

    accum_rgb = np.zeros((pts_3d.shape[0], 3), dtype=np.float64)
    accum_w = np.zeros((pts_3d.shape[0],), dtype=np.float64)

    # 1. Project visible texels into each input view (with coarse Z-buffer check)
    for idx, (img, ext, intr) in enumerate(zip(input_images_rgb, extrinsics, intrinsics)):
        img_f = np.asarray(img, dtype=np.float32)
        if img_f.max() > 1.5:
            img_f = img_f / 255.0
        h_img, w_img = img_f.shape[:2]

        ext_arr = np.asarray(ext, dtype=np.float64)
        intr_arr = np.asarray(intr, dtype=np.float64)
        r_mat = ext_arr[:3, :3]
        t_vec = ext_arr[:3, 3]
        cam_center = -(r_mat.T @ t_vec)

        p_cam = pts_3d @ r_mat.T + t_vec[None, :]
        z = p_cam[:, 2]
        in_front = z > 1e-4

        proj = p_cam @ intr_arr.T
        u_norm = proj[:, 0] / np.maximum(proj[:, 2], 1e-8)
        v_norm = proj[:, 1] / np.maximum(proj[:, 2], 1e-8)

        px = u_norm * (w_img - 1)
        py = v_norm * (h_img - 1)
        in_bounds = in_front & (px >= 1.0) & (px <= w_img - 2.0) & (py >= 1.0) & (py <= h_img - 2.0)

        view_dir = cam_center[None, :] - pts_3d
        view_dir = view_dir / np.maximum(np.linalg.norm(view_dir, axis=-1, keepdims=True), 1e-8)
        ndotv = np.sum(nrm_3d * view_dir, axis=-1)
        front_facing = in_bounds & (ndotv > 0.15)
        if not np.any(front_facing):
            continue

        # Coarse depth-buffer visibility test (at 256x256 resolution) to avoid bleeding onto back-facing surfaces
        zb_res = 256
        ix_z = np.clip((u_norm[front_facing] * (zb_res - 1)).astype(np.int32), 0, zb_res - 1)
        iy_z = np.clip((v_norm[front_facing] * (zb_res - 1)).astype(np.int32), 0, zb_res - 1)
        z_vals = z[front_facing]
        zbuf = np.full((zb_res, zb_res), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (iy_z, ix_z), z_vals)
        vis_ok = z_vals <= (zbuf[iy_z, ix_z] + 0.04)

        sel_indices = np.nonzero(front_facing)[0][vis_ok]
        if sel_indices.size == 0:
            continue

        sx = px[sel_indices]
        sy = py[sel_indices]
        x0 = np.floor(sx).astype(np.int32)
        y0 = np.floor(sy).astype(np.int32)
        fx = (sx - x0)[:, None]
        fy = (sy - y0)[:, None]

        # Optional foreground alpha mask check
        if input_masks is not None and idx < len(input_masks) and input_masks[idx] is not None:
            msk = np.asarray(input_masks[idx])
            if msk.ndim == 3:
                msk = msk[..., 0]
            msk_hit = msk[y0, x0] > 0.5
            sel_indices = sel_indices[msk_hit]
            x0, y0, fx, fy = x0[msk_hit], y0[msk_hit], fx[msk_hit], fy[msk_hit]
            if sel_indices.size == 0:
                continue

        c00 = img_f[y0, x0, :3]
        c10 = img_f[y0, x0 + 1, :3]
        c01 = img_f[y0 + 1, x0, :3]
        c11 = img_f[y0 + 1, x0 + 1, :3]
        sampled = (
            c00 * (1.0 - fx) * (1.0 - fy)
            + c10 * fx * (1.0 - fy)
            + c01 * (1.0 - fx) * fy
            + c11 * fx * fy
        )
        w_view = np.power(np.clip(ndotv[sel_indices], 0.0, 1.0), 3.0)
        accum_rgb[sel_indices] += sampled * w_view[:, None]
        accum_w[sel_indices] += w_view

    # 2. Fill occluded / low-weight texels from 3D Gaussians via kNN (or smooth fallback)
    tex_colors = np.zeros((pts_3d.shape[0], 3), dtype=np.float32)
    has_photo = accum_w > 1e-4
    tex_colors[has_photo] = (accum_rgb[has_photo] / accum_w[has_photo, None]).astype(np.float32)

    if gaussian_xyz is not None and gaussian_rgb01 is not None and len(gaussian_xyz) > 0:
        g_xyz = np.asarray(gaussian_xyz, dtype=np.float32)
        g_rgb = np.clip(np.asarray(gaussian_rgb01, dtype=np.float32), 0.0, 1.0)
        tree = cKDTree(g_xyz)
        k_use = min(max(1, int(knn_k)), len(g_xyz))
        # Blend Gaussian kNN into occluded & low-confidence grazing texels
        need_fill = ~has_photo | (accum_w < 0.25)
        if np.any(need_fill):
            dists, idxs = tree.query(pts_3d[need_fill], k=k_use, workers=-1)
            if k_use == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]
            inv_d = 1.0 / np.maximum(dists, 1e-4)
            inv_d /= np.sum(inv_d, axis=-1, keepdims=True)
            knn_rgb = np.sum(g_rgb[idxs] * inv_d[..., None], axis=1).astype(np.float32)

            alpha_photo = np.clip(accum_w[need_fill] / 0.25, 0.0, 1.0)[:, None].astype(np.float32)
            tex_colors[need_fill] = alpha_photo * tex_colors[need_fill] + (1.0 - alpha_photo) * knn_rgb
    elif np.any(~has_photo) and np.any(has_photo):
        # Fallback: nearest-neighbor color propagation from visible texels
        tree_vis = cKDTree(pts_3d[has_photo])
        _, nn_idx = tree_vis.query(pts_3d[~has_photo], k=1, workers=-1)
        tex_colors[~has_photo] = tex_colors[has_photo][nn_idx]

    texture = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)
    texture[vy, vx] = np.clip(tex_colors * 255.0, 0.0, 255.0).round().astype(np.uint8)

    # 3. Dilate / inpaint uncovered UV gutter pixels to prevent black mipmap seams
    inpaint_mask = (~valid_mask).astype(np.uint8)
    if np.any(inpaint_mask):
        texture = cv2.inpaint(texture, inpaint_mask, 3, cv2.INPAINT_TELEA)

    return texture
