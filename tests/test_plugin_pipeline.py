"""
Comprehensive Unit & Integration Test Suite for mrGenSfM (Dual-OS Native GPU Edition).

Tests:
1. Environment bootstrap & .env parsing
2. Dual-OS Engine auto-dispatcher (`WindowsNativeEngine` vs `LinuxNativeEngine`) & unsupported OS error
3. GPU VRAM profile resolution (`auto`, `high_vram`, `low_vram`) & frozen Meshroom subprocess detection
4. View loading (.sfm & directory), view selection, and foreground RGBA masking
5. Binary glTF 2.0 (.glb) <-> Wavefront (.obj + .mtl + texture.png) roundtrip & 3DGS (.ply) export
6. OpenCV Z-up cameras.json -> AliceVision Y-up sfmData.sfm, sfmData.abc & dense synthetic views
7. Clean GenSfM.py node UI schema & GenSfM.mg pipeline template (zero executionBackend / legacy clutter)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from gensfm_core.camera_converter import (
    DEFAULT_DATA_TO_MESH,
    convert_cameras_json_to_sfm,
    synthesize_dense_views_and_sfm,
)
from gensfm_core.engines import (
    LinuxNativeEngine,
    WindowsNativeEngine,
    get_os_engine,
    resolve_gpu_profile,
)
from gensfm_core.engines.base_engine import _can_run_in_process
from gensfm_core.env_bootstrap import bootstrap_environment, load_dotenv_file
from gensfm_core.gensfm_runner import GenSfMRunnerConfig
from gensfm_core.masking import load_input_views, prepare_masked_views, select_views
from gensfm_core.mesh_converter import (
    convert_glb_to_obj,
    write_gaussian_ply,
    write_textured_glb,
)


class TestMrGenSfMDualOSEngines(unittest.TestCase):
    def setUp(self) -> None:
        bootstrap_environment(plugin_root=PLUGIN_ROOT)
        self.tmp_dir_obj = tempfile.TemporaryDirectory(prefix="test_mrgensfm_")
        self.tmp_dir = Path(self.tmp_dir_obj.name)

    def tearDown(self) -> None:
        self.tmp_dir_obj.cleanup()

    def _create_synthetic_views(self, folder: Path, count: int = 4) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            arr = np.zeros((128, 128, 4), dtype=np.uint8)
            yy, xx = np.ogrid[:128, :128]
            cx = 64 + (i - count // 2) * 3
            cy = 64
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (34 ** 2)
            arr[mask, 0] = (50 + i * 40) % 255
            arr[mask, 1] = (120 + i * 25) % 255
            arr[mask, 2] = (200 - i * 30) % 255
            arr[mask, 3] = 255
            Image.fromarray(arr, mode="RGBA").save(folder / f"{i:02d}.png")
        return folder

    def test_env_bootstrap_and_dotenv(self) -> None:
        env_file = self.tmp_dir / ".env"
        env_file.write_text("# Comment\nTEST_GENSFM_VAR='ok_value'\n", encoding="utf-8")
        parsed = load_dotenv_file(env_file)
        self.assertEqual(parsed.get("TEST_GENSFM_VAR"), "ok_value")

    def test_os_engine_dispatcher_and_env(self) -> None:
        win_eng = get_os_engine(plugin_root=PLUGIN_ROOT, platform_override="win32")
        self.assertIsInstance(win_eng, WindowsNativeEngine)
        self.assertEqual(win_eng.os_name, "windows")
        self.assertEqual(win_eng.resolve_sparse_backend(), "pytorch")
        self.assertTrue(str(win_eng.venv_python_path()).endswith(str(Path("venv") / "Scripts" / "python.exe")))
        win_env = win_eng.build_subprocess_env()
        self.assertEqual(win_env["SPARSE_BACKEND"], "pytorch")
        self.assertNotIn("PYTHONHOME", win_env)

        lin_eng = get_os_engine(plugin_root=PLUGIN_ROOT, platform_override="linux")
        self.assertIsInstance(lin_eng, LinuxNativeEngine)
        self.assertEqual(lin_eng.os_name, "linux")
        self.assertIn(lin_eng.resolve_sparse_backend(), ("pytorch", "spconv"))
        self.assertTrue(str(lin_eng.venv_python_path()).endswith(str(Path("venv") / "bin" / "python")))
        lin_env = lin_eng.build_subprocess_env()
        self.assertNotIn("PYTHONHOME", lin_env)

        with self.assertRaises(RuntimeError):
            get_os_engine(plugin_root=PLUGIN_ROOT, platform_override="darwin")

    def test_gpu_profile_resolution_and_frozen_meshroom_guard(self) -> None:
        self.assertEqual(resolve_gpu_profile("high_vram"), ("high_vram", False))
        self.assertEqual(resolve_gpu_profile("low_vram"), ("low_vram", True))

        with patch("gensfm_core.engines.base_engine.detect_nvidia_gpu_info", return_value=(True, "RTX 4090", 24576)):
            self.assertEqual(resolve_gpu_profile("auto"), ("high_vram", False))
        with patch("gensfm_core.engines.base_engine.detect_nvidia_gpu_info", return_value=(True, "RTX 3050 Laptop", 4096)):
            self.assertEqual(resolve_gpu_profile("auto"), ("low_vram", True))

        # Frozen Meshroom cx_Freeze process must always delegate to plugin venv subprocess
        with patch.object(sys, "frozen", True, create=True):
            self.assertFalse(_can_run_in_process())

    def test_view_loading_selection_and_masking(self) -> None:
        empty_dir = self.tmp_dir / "empty"
        empty_dir.mkdir()
        with self.assertRaises(RuntimeError):
            load_input_views(empty_dir)

        img_dir = self._create_synthetic_views(self.tmp_dir / "views", count=6)
        views = load_input_views(img_dir)
        self.assertEqual(len(views), 6)

        sel = select_views(views, "all_up_to_4", "")
        self.assertEqual([v.frame_id for v in sel], [0, 1, 2, 3])

        prepared = prepare_masked_views(
            views=sel,
            output_dir=self.tmp_dir / "masked_out",
            masking_mode="existing_alpha",
            allow_wsl_fallback=False,
        )
        self.assertEqual(len(prepared), 4)
        for pv in prepared:
            self.assertTrue(pv.rgba_path.is_file())
            self.assertTrue(pv.rgb_cond_path.is_file())

    def test_mesh_conversion_and_sfm_dense_export(self) -> None:
        out_dir = self.tmp_dir / "mesh_sfm_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        verts = np.array(
            [[-0.3, -0.3, 0.0], [0.3, -0.3, 0.0], [0.3, 0.3, 0.0], [-0.3, 0.3, 0.0], [0.0, 0.0, 0.4]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
        uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.5, 0.5]], dtype=np.float32)
        tex = Image.new("RGB", (64, 64), (180, 120, 90))

        glb_path = out_dir / "mesh.glb"
        obj_path = out_dir / "mesh.obj"
        ply_path = out_dir / "gaussian.ply"
        write_textured_glb(glb_path, verts, faces, uvs, tex)
        convert_glb_to_obj(glb_path, obj_path)
        write_gaussian_ply(ply_path, verts, np.full_like(verts, 0.5))

        self.assertTrue(glb_path.is_file())
        self.assertTrue(obj_path.is_file())
        self.assertTrue((out_dir / "mesh.mtl").is_file())
        self.assertTrue((out_dir / "mesh_texture.png").is_file())
        self.assertTrue(ply_path.is_file())

        img_dir = self._create_synthetic_views(self.tmp_dir / "sfm_views", count=4)
        views = load_input_views(img_dir)
        ext = np.eye(4, dtype=np.float64)
        ext[2, 3] = 2.0
        intr = np.array([[1.2, 0.0, 0.5], [0.0, 1.2, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_json = out_dir / "cameras.json"
        cam_json.write_text(
            json.dumps(
                {
                    "extrinsics": [ext.tolist() for _ in range(4)],
                    "intrinsics": [intr.tolist() for _ in range(4)],
                    "data_to_mesh": DEFAULT_DATA_TO_MESH,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        sfm_json, sfm_abc = convert_cameras_json_to_sfm(
            cameras_json_path=cam_json,
            views=views,
            output_sfm_path=out_dir / "sfmData.sfm",
            output_abc_path=out_dir / "sfmData.abc",
        )
        self.assertTrue(sfm_json.is_file())
        self.assertIsNotNone(sfm_abc)
        self.assertTrue(sfm_abc.is_file())

        dense_sfm, dense_abc, synth_paths = synthesize_dense_views_and_sfm(
            mesh_glb_path=glb_path,
            cameras_json_path=cam_json,
            original_views=views,
            output_dir=out_dir,
            num_synthetic_views=4,
            resolution=128,
        )
        self.assertTrue(dense_sfm.is_file())
        self.assertIsNotNone(dense_abc)
        self.assertTrue(dense_abc.is_file())
        self.assertEqual(len(synth_paths), 4)

    def test_clean_node_ui_and_template_schema(self) -> None:
        tpl_path = PLUGIN_ROOT / "meshroom" / "GenSfM.mg"
        self.assertTrue(tpl_path.is_file())
        tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
        self.assertTrue(tpl["header"].get("template", False))
        gsfm_inputs = tpl["graph"]["GenSfM_1"]["inputs"]
        self.assertEqual(gsfm_inputs["gpuProfile"], "auto")
        self.assertNotIn("executionBackend", gsfm_inputs)
        self.assertNotIn("modelProfile", gsfm_inputs)

        gensfm_py = (PLUGIN_ROOT / "meshroom" / "genSfm" / "GenSfM.py").read_text(encoding="utf-8")
        self.assertIn('name="gpuProfile"', gensfm_py)
        for removed_attr in ('name="executionBackend"', 'name="modelProfile"', 'name="cloudEndpoint"', 'name="liteModelDir"'):
            self.assertNotIn(removed_attr, gensfm_py)

        # Verify OS installers & requirements exist
        for req_file in (
            "setup_windows.bat",
            "setup_windows.ps1",
            "setup_linux.sh",
            "setup_wsl_dev.bat",
            "requirements-windows.txt",
            "requirements-linux.txt",
        ):
            self.assertTrue((PLUGIN_ROOT / req_file).is_file(), f"Missing {req_file}")

        cfg = GenSfMRunnerConfig(input_path="in", output_dir="out")
        self.assertEqual(cfg.gpu_profile, "auto")
        self.assertEqual(cfg.generate_synthetic_views, 24)


if __name__ == "__main__":
    unittest.main()
