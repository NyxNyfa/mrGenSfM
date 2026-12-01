"""
Zero-Compile ModernGL GPU Renderer for Native Windows mrGenSfM (Plan A).

Replaces both `nvdiffrast` (triangle UV/face_id/reprojection rasterization) and
`diff-gaussian-rasterization` (100-view 3D Gaussian Splatting rendering) using
pure headless OpenGL via `moderngl` (prebuilt binary wheel on Windows, ZERO `nvcc` / MSVC).
"""
from __future__ import annotations

import math
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

try:
    import moderngl
except ImportError:  # pragma: no cover - handled gracefully at runtime
    moderngl = None  # type: ignore[assignment]


_VERT_MESH_RAST = """
#version 330 core
in vec4 in_clip;
in vec2 in_uv;
out vec2 v_uv;
out float v_z_ndc;
void main() {
    gl_Position = in_clip;
    v_uv = in_uv;
    v_z_ndc = in_clip.z / max(abs(in_clip.w), 1e-8) * sign(in_clip.w);
}
"""

_FRAG_MESH_RAST = """
#version 330 core
in vec2 v_uv;
in float v_z_ndc;
out vec4 out_buf;
void main() {
    // Store (u, v, z_ndc, face_id_1based) identically to nvdiffrast conventions
    out_buf = vec4(v_uv.x, v_uv.y, v_z_ndc, float(gl_PrimitiveID + 1));
}
"""

_VERT_MESH_TEX = """
#version 330 core
in vec4 in_clip;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = in_clip;
    v_uv = in_uv;
}
"""

_FRAG_MESH_TEX = """
#version 330 core
uniform sampler2D u_tex;
uniform vec4 u_factor;
in vec2 v_uv;
out vec4 out_color;
void main() {
    vec4 c = texture(u_tex, v_uv) * u_factor;
    out_color = vec4(c.rgb * c.a, c.a);
}
"""

_VERT_3DGS = """
#version 330 core
// Quad corner in [-1, +1]
in vec2 in_quad;
// Per-instance attributes (screen-space pixel center, radius, inverse 2D cov, color, opacity)
in vec4 in_center_rad_op;   // (cx_px, cy_px, radius_px, opacity)
in vec3 in_conic;           // (cxx, cxy, cyy) in pixel^-2
in vec3 in_color;           // (r, g, b)

uniform vec2 u_resolution;  // (W, H)

out vec2 v_delta_px;
out vec3 v_conic;
out vec3 v_color;
out float v_opacity;

void main() {
    vec2 delta = in_quad * in_center_rad_op.z;
    vec2 px = in_center_rad_op.xy + delta;
    // OpenCV pixel (0,0)=top-left -> OpenGL NDC (-1,+1)=top-left
    float ndc_x = (2.0 * px.x / u_resolution.x) - 1.0;
    float ndc_y = 1.0 - (2.0 * px.y / u_resolution.y);
    gl_Position = vec4(ndc_x, ndc_y, 0.0, 1.0);
    v_delta_px = delta;
    v_conic = in_conic;
    v_color = in_color;
    v_opacity = in_center_rad_op.w;
}
"""

_FRAG_3DGS = """
#version 330 core
in vec2 v_delta_px;
in vec3 v_conic;
in vec3 v_color;
in float v_opacity;
out vec4 out_rgba;

void main() {
    float dx = v_delta_px.x;
    float dy = v_delta_px.y;
    float power = -0.5 * (v_conic.x * dx * dx + 2.0 * v_conic.y * dx * dy + v_conic.z * dy * dy);
    if (power > 0.0 || power < -4.5) {
        discard;
    }
    float alpha = min(0.99, v_opacity * exp(power));
    if (alpha < (1.0 / 255.0)) {
        discard;
    }
    out_rgba = vec4(v_color, alpha);
}
"""


class ModernGLContextManager:
    """Thread-local headless ModernGL context with cached shader programs & FBOs."""

    _tls = threading.local()

    def __init__(self) -> None:
        if moderngl is None:
            raise ImportError(
                "moderngl is required for Native Windows GPU rendering without nvcc. "
                "Install it with: pip install moderngl"
            )
        if sys.platform.startswith("linux"):
            try:
                self.ctx = moderngl.create_standalone_context(backend="egl")
            except Exception:
                self.ctx = moderngl.create_standalone_context()
        else:
            self.ctx = moderngl.create_standalone_context()
        self.prog_rast = self.ctx.program(vertex_shader=_VERT_MESH_RAST, fragment_shader=_FRAG_MESH_RAST)
        self.prog_tex = self.ctx.program(vertex_shader=_VERT_MESH_TEX, fragment_shader=_FRAG_MESH_TEX)
        self.prog_gs = self.ctx.program(vertex_shader=_VERT_3DGS, fragment_shader=_FRAG_3DGS)
        self._quad_vbo = self.ctx.buffer(
            np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], dtype=np.float32).tobytes()
        )
        self._fbos: Dict[Tuple[int, int, str], Any] = {}

    @classmethod
    def get(cls) -> "ModernGLContextManager":
        inst = getattr(cls._tls, "instance", None)
        if inst is None:
            inst = cls()
            cls._tls.instance = inst
        return inst

    def get_fbo(self, width: int, height: int, dtype: str = "f4") -> Any:
        key = (int(width), int(height), dtype)
        fbo = self._fbos.get(key)
        if fbo is None:
            color_tex = self.ctx.texture((int(width), int(height)), 4, dtype=dtype)
            depth_rb = self.ctx.depth_renderbuffer((int(width), int(height)))
            fbo = self.ctx.framebuffer(color_attachments=[color_tex], depth_attachment=depth_rb)
            self._fbos[key] = fbo
        return fbo


def rasterize_triangles_moderngl(
    pos_clip: torch.Tensor,
    faces: torch.Tensor,
    width: int,
    height: int,
    uv: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Rasterize triangles in OpenGL clip-space `(B, V, 4)` using headless ModernGL.

    Returns tensors matching `trellis.utils.postprocessing_utils.rasterize_triangle_faces`:
      - `depth`:   (B, H, W) float32 in [0, 1], row 0 = TOP
      - `mask`:    (B, H, W) float32 (0 or 1), row 0 = TOP
      - `face_id`: (B, H, W) float32 (1-based face ID, 0 = bg), row 0 = TOP
      - `uv`:      (B, H, W, 2) float32 in bottom-up OpenGL row order (matching nvdiffrast `uv_map`)
      - `uv_dr`:   (B, H, W, 4) float32 zeros placeholder (unused by F.grid_sample)
    """
    device = pos_clip.device
    batch_size = pos_clip.shape[0]
    faces_np = faces.detach().cpu().numpy().astype(np.int32).reshape(-1)
    n_verts = pos_clip.shape[1]

    mgr = ModernGLContextManager.get()
    ctx = mgr.ctx
    fbo = mgr.get_fbo(width, height, dtype="f4")

    depth_list: List[torch.Tensor] = []
    mask_list: List[torch.Tensor] = []
    face_id_list: List[torch.Tensor] = []
    uv_list: List[torch.Tensor] = []

    ibo = ctx.buffer(faces_np.tobytes())
    try:
        for b in range(batch_size):
            clip_np = pos_clip[b].detach().cpu().numpy().astype(np.float32)
            if uv is not None:
                uv_np = uv[b].detach().cpu().numpy().astype(np.float32)
            else:
                uv_np = np.zeros((n_verts, 2), dtype=np.float32)

            interleaved = np.concatenate([clip_np, uv_np], axis=-1).astype(np.float32, copy=False)
            vbo = ctx.buffer(interleaved.tobytes())
            vao = ctx.vertex_array(
                mgr.prog_rast,
                [(vbo, "4f 2f", "in_clip", "in_uv")],
                index_buffer=ibo,
            )
            try:
                fbo.use()
                ctx.viewport = (0, 0, int(width), int(height))
                ctx.enable(moderngl.DEPTH_TEST)
                ctx.disable(moderngl.CULL_FACE)
                ctx.disable(moderngl.BLEND)
                ctx.depth_func = "<="
                fbo.clear(0.0, 0.0, 1.0, 0.0, depth=1.0)
                vao.render(moderngl.TRIANGLES)

                raw = fbo.read(components=4, dtype="f4")
                arr = np.frombuffer(raw, dtype=np.float32).reshape(int(height), int(width), 4).copy()
            finally:
                vao.release()
                vbo.release()

            # arr is bottom-up OpenGL order (matching nvdiffrast rast_out)
            buf_t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            face_id = buf_t[..., 3].flip(0)
            z_ndc = buf_t[..., 2].flip(0)
            mask = (face_id > 0.5).float()
            depth = (z_ndc * 0.5 + 0.5).clamp(0.0, 1.0) * mask + (1.0 - mask)

            depth_list.append(depth)
            mask_list.append(mask)
            face_id_list.append(face_id)
            if uv is not None:
                uv_list.append(buf_t[..., :2])
    finally:
        ibo.release()

    ret: Dict[str, torch.Tensor] = {
        "depth": torch.stack(depth_list, dim=0),
        "mask": torch.stack(mask_list, dim=0),
        "face_id": torch.stack(face_id_list, dim=0),
    }
    if uv is not None:
        uv_t = torch.stack(uv_list, dim=0)
        ret["uv"] = uv_t
        ret["uv_dr"] = torch.zeros((*uv_t.shape[:-1], 4), dtype=torch.float32, device=device)
    return ret


def sample_texture_pytorch(texture: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """
    Differentiable drop-in replacement for `nvdiffrast.torch.texture(texture, uv, uv_dr)`.

    Args:
        texture: (B, H_t, W_t, C) float32 tensor in bottom-up UV orientation (matching nvdiffrast).
        uv:      (B, H, W, 2) float32 UV coordinates in [0, 1].
    Returns:
        (B, H, W, C) bilinearly sampled texture.
    """
    tex_nchw = texture.permute(0, 3, 1, 2).contiguous()
    grid = (uv * 2.0 - 1.0).contiguous()
    sampled = F.grid_sample(
        tex_nchw,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled.permute(0, 2, 3, 1).contiguous()


def render_mesh_reprojections_moderngl(
    mesh: Any,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    data_to_mesh: List[List[float]],
    resolution: int = 518,
) -> List[np.ndarray]:
    """
    Render textured mesh reprojections using ModernGL (exact replacement for `example_multi_image.mesh_reprojections`).
    """
    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    verts_h = np.concatenate([verts_np, np.ones((verts_np.shape[0], 1), dtype=np.float64)], axis=1)
    basis = np.asarray(data_to_mesh, dtype=np.float64)
    verts_data = verts_h @ np.linalg.inv(basis).T

    faces_np = np.asarray(mesh.faces, dtype=np.int32).reshape(-1)
    uv_np = np.asarray(mesh.visual.uv, dtype=np.float32)

    material = mesh.visual.material
    tex_pil = material.baseColorTexture.convert("RGBA")
    tex_arr = np.asarray(tex_pil, dtype=np.uint8)[::-1].copy()  # flip Y to match OpenGL bottom-up UV
    factor = np.asarray(material.baseColorFactor, dtype=np.float32) / 255.0
    if factor.size == 3:
        factor = np.append(factor, 1.0)

    mgr = ModernGLContextManager.get()
    ctx = mgr.ctx
    fbo = mgr.get_fbo(resolution, resolution, dtype="f4")

    gl_tex = ctx.texture((tex_arr.shape[1], tex_arr.shape[0]), 4, data=tex_arr.tobytes())
    gl_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    gl_tex.repeat_x = False
    gl_tex.repeat_y = False
    ibo = ctx.buffer(faces_np.tobytes())

    extr_np = extrinsics.detach().cpu().double().numpy()
    intr_np = intrinsics.detach().cpu().double().numpy()

    images: List[np.ndarray] = []
    try:
        mgr.prog_tex["u_tex"].value = 0
        mgr.prog_tex["u_factor"].value = tuple(float(x) for x in factor[:4])
        gl_tex.use(location=0)

        for ext, intr in zip(extr_np, intr_np):
            camera = verts_data @ ext.T
            q = camera[:, :3] @ intr.T
            depth = camera[:, 2]
            near = 0.001
            far = max(100.0, float(depth.max()) + 1.0)
            # OpenCV screen top-left (u,v) -> OpenGL NDC (x right, y UP!)
            clip_x = 2.0 * q[:, 0] - q[:, 2]
            clip_y = q[:, 2] - 2.0 * q[:, 1]
            clip_z = depth * (far + near) / (far - near) - 2.0 * near * far / (far - near)
            clip_w = q[:, 2]
            clip = np.stack([clip_x, clip_y, clip_z, clip_w], axis=1).astype(np.float32)

            interleaved = np.concatenate([clip, uv_np], axis=-1).astype(np.float32, copy=False)
            vbo = ctx.buffer(interleaved.tobytes())
            vao = ctx.vertex_array(
                mgr.prog_tex,
                [(vbo, "4f 2f", "in_clip", "in_uv")],
                index_buffer=ibo,
            )
            try:
                fbo.use()
                ctx.viewport = (0, 0, resolution, resolution)
                ctx.enable(moderngl.DEPTH_TEST)
                ctx.disable(moderngl.CULL_FACE)
                ctx.disable(moderngl.BLEND)
                ctx.depth_func = "<="
                fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                vao.render(moderngl.TRIANGLES)

                raw = fbo.read(components=4, dtype="f4")
                rgba = np.frombuffer(raw, dtype=np.float32).reshape(resolution, resolution, 4)[::-1].copy()
                rgb_u8 = np.clip(rgba[..., :3] * 255.0, 0.0, 255.0).round().astype(np.uint8)
                images.append(rgb_u8)
            finally:
                vao.release()
                vbo.release()
    finally:
        gl_tex.release()
        ibo.release()

    return images


@torch.no_grad()
def render_gaussians_moderngl(
    means3d: torch.Tensor,
    opacities: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    colors_rgb: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    bg_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    near: float = 0.2,
    kernel_size: float = 0.3,
    scaling_modifier: float = 1.0,
) -> torch.Tensor:
    """
    GPU-accelerated 3D Gaussian Splatting renderer using PyTorch EWA projection + ModernGL instanced quads.

    Args:
        means3d:    (N, 3) float32 world positions
        opacities:  (N, 1) float32 opacities in [0, 1]
        scales:     (N, 3) float32 positive Gaussian scales
        rotations:  (N, 4) float32 unit quaternions (w, x, y, z)
        colors_rgb: (N, 3) float32 evaluated SH RGB colors in [0, 1]
        extrinsics: (4, 4) OpenCV world-to-camera matrix
        intrinsics: (3, 3) normalized OpenCV intrinsics (fx, fy, cx, cy in [0, 1])
    Returns:
        (3, H, W) float32 tensor in [0, 1], row 0 = TOP.
    """
    dev = means3d.device
    extr = extrinsics.to(device=dev, dtype=torch.float32)
    intr = intrinsics.to(device=dev, dtype=torch.float32)

    r_cam = extr[:3, :3]  # (3, 3)
    t_cam = extr[:3, 3]   # (3,)

    p_cam = means3d.float() @ r_cam.T + t_cam.unsqueeze(0)  # (N, 3)
    z = p_cam[:, 2]
    op = opacities.float().reshape(-1)
    valid = (z > max(float(near), 1e-3)) & (op > (1.0 / 255.0))

    if not torch.any(valid):
        bg = torch.tensor(bg_color, dtype=torch.float32, device=dev).view(3, 1, 1)
        return bg.expand(3, int(height), int(width)).clone()

    p_cam = p_cam[valid]
    z = z[valid]
    op = op[valid]
    sc = scales.float()[valid] * float(scaling_modifier)
    quat = rotations.float()[valid]
    col = colors_rgb.float()[valid].clamp(0.0, 1.0)

    # Normalize quaternions (w, x, y, z) -> rotation matrices (M, 3, 3)
    q = F.normalize(quat, dim=-1)
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)
    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    rot_g = torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )  # (M, 3, 3)

    # RS = R_cam @ (R_g * s), then Sigma_cam = RS @ RS^T
    m_mat = torch.matmul(r_cam.unsqueeze(0), rot_g * sc.unsqueeze(-2))  # (M, 3, 3)
    cov_cam = torch.matmul(m_mat, m_mat.transpose(-1, -2))  # (M, 3, 3)

    # EWA splatting projection to pixel space
    fx_px = intr[0, 0] * float(width)
    fy_px = intr[1, 1] * float(height)
    cx_px = intr[0, 2] * float(width)
    cy_px = intr[1, 2] * float(height)

    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    tx = p_cam[:, 0]
    ty = p_cam[:, 1]

    # Clamp tx/ty outside frustum to prevent huge Jacobian distortion
    lim_x = 1.3 * (0.5 * float(width) / max(float(fx_px.item()), 1e-4)) * z
    lim_y = 1.3 * (0.5 * float(height) / max(float(fy_px.item()), 1e-4)) * z
    tx = tx.clamp(-lim_x, lim_x)
    ty = ty.clamp(-lim_y, lim_y)

    j00 = fx_px * inv_z
    j02 = -fx_px * tx * inv_z2
    j11 = fy_px * inv_z
    j12 = -fy_px * ty * inv_z2

    c00, c01, c02 = cov_cam[:, 0, 0], cov_cam[:, 0, 1], cov_cam[:, 0, 2]
    c11, c12, c22 = cov_cam[:, 1, 1], cov_cam[:, 1, 2], cov_cam[:, 2, 2]

    # T = J @ cov_cam @ J^T
    # Row 0 of J @ cov: [j00*c00 + j02*c02, j00*c01 + j02*c12, j00*c02 + j02*c22]
    # Row 1 of J @ cov: [j11*c01 + j12*c02, j11*c11 + j12*c12, j11*c12 + j12*c22]
    low_pass = max(float(kernel_size), 0.3)
    s_xx = (j00 * c00 + j02 * c02) * j00 + (j00 * c02 + j02 * c22) * j02 + low_pass
    s_xy = (j00 * c01 + j02 * c12) * j11 + (j00 * c02 + j02 * c22) * j12
    s_yy = (j11 * c11 + j12 * c12) * j11 + (j11 * c12 + j12 * c22) * j12 + low_pass

    det = s_xx * s_yy - s_xy * s_xy
    det_valid = det > 1e-6
    if not torch.any(det_valid):
        bg = torch.tensor(bg_color, dtype=torch.float32, device=dev).view(3, 1, 1)
        return bg.expand(3, int(height), int(width)).clone()

    # Screen-space center coordinates
    u_px = fx_px * p_cam[:, 0] * inv_z + cx_px
    v_px = fy_px * p_cam[:, 1] * inv_z + cy_px

    mid = 0.5 * (s_xx + s_yy)
    disc = torch.sqrt((mid * mid - det).clamp(min=1e-6))
    lambda_max = (mid + disc).clamp(min=1e-6)
    rad_px = (3.0 * torch.sqrt(lambda_max)).clamp(min=1.0, max=max(width, height) * 0.5)

    on_screen = (
        det_valid
        & ((u_px + rad_px) >= 0.0)
        & ((u_px - rad_px) <= float(width))
        & ((v_px + rad_px) >= 0.0)
        & ((v_px - rad_px) <= float(height))
    )
    if not torch.any(on_screen):
        bg = torch.tensor(bg_color, dtype=torch.float32, device=dev).view(3, 1, 1)
        return bg.expand(3, int(height), int(width)).clone()

    u_px = u_px[on_screen]
    v_px = v_px[on_screen]
    rad_px = rad_px[on_screen]
    op = op[on_screen]
    col = col[on_screen]
    z = z[on_screen]
    inv_det = 1.0 / det[on_screen]
    cxx = s_yy[on_screen] * inv_det
    cxy = -s_xy[on_screen] * inv_det
    cyy = s_xx[on_screen] * inv_det

    # Sort back-to-front (largest z first) for standard OpenGL alpha blending
    order = torch.argsort(z, descending=True)
    inst_data = torch.stack(
        [
            u_px[order],
            v_px[order],
            rad_px[order],
            op[order],
            cxx[order],
            cxy[order],
            cyy[order],
            col[order, 0],
            col[order, 1],
            col[order, 2],
        ],
        dim=-1,
    )
    inst_np = inst_data.detach().cpu().numpy().astype(np.float32, copy=False)
    num_instances = int(inst_np.shape[0])

    mgr = ModernGLContextManager.get()
    ctx = mgr.ctx
    fbo = mgr.get_fbo(width, height, dtype="f4")

    inst_vbo = ctx.buffer(inst_np.tobytes())
    vao = ctx.vertex_array(
        mgr.prog_gs,
        [
            (mgr._quad_vbo, "2f", "in_quad"),
            (inst_vbo, "4f 3f 3f/i", "in_center_rad_op", "in_conic", "in_color"),
        ],
    )
    try:
        fbo.use()
        ctx.viewport = (0, 0, int(width), int(height))
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        mgr.prog_gs["u_resolution"].value = (float(width), float(height))
        fbo.clear(float(bg_color[0]), float(bg_color[1]), float(bg_color[2]), 1.0)
        vao.render(moderngl.TRIANGLE_STRIP, instances=num_instances)

        raw = fbo.read(components=4, dtype="f4")
        rgba = np.frombuffer(raw, dtype=np.float32).reshape(int(height), int(width), 4)[::-1].copy()
    finally:
        vao.release()
        inst_vbo.release()

    rgb = torch.from_numpy(rgba[..., :3]).permute(2, 0, 1).contiguous().to(device=dev, dtype=torch.float32)
    return rgb.clamp(0.0, 1.0)
