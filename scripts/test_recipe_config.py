#!/usr/bin/env python3
"""Offline regression tests for recipe updates: config.sh defaults/overrides, tools -I imports,
scoped POSIX_FADV_DONTNEED in prepare.sh, and DRY_RUN=1 ./start.sh."""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_config(env=None, local_sh=None, dot_env=None, cmd="true"):
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/config.sh", tmp / "scripts/config.sh")
        if local_sh is not None:
            (tmp / "scripts/local.sh").write_text(local_sh)
        if dot_env is not None:
            (tmp / ".env").write_text(dot_env)
        e = {"HOME": str(tmp / "home"), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        (tmp / "home").mkdir()
        if env:
            e.update(env)
        script = f"""
set -euo pipefail
source "{tmp}/scripts/config.sh"
{cmd}
"""
        return subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True, timeout=15)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_preserved_names(self):
        res = run_config(cmd="""
dsv41_engine_env ENV_ARR
printf 'DERISKED=%s\\n' "$DERISKED"
printf 'VISION=%s\\n' "$VISION"
printf 'VISION_ON_WORKER=%s\\n' "$VISION_ON_WORKER"
printf 'POOL_TOKENS=%s\\n' "$POOL_TOKENS"
printf 'CONTAINER_NAME=%s\\n' "$CONTAINER_NAME"
printf 'NFS_VOLUME=%s\\n' "$NFS_VOLUME"
printf 'ROCE_POLLERS=%s\\n' "$ROCE_POLLERS"
printf 'SERVED_NAME=%s\\n' "$SERVED_NAME"
printf '%s\\n' "${ENV_ARR[@]}"
""")
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.splitlines()
        self.assertIn("DERISKED=0", lines)
        self.assertIn("VISION=1", lines)
        self.assertIn("VISION_ON_WORKER=1", lines)
        self.assertIn("POOL_TOKENS=1572864", lines)
        self.assertIn("CONTAINER_NAME=dsv41-1017-exl3-tf", lines)
        self.assertIn("NFS_VOLUME=dsv41-1017-exl3-hf", lines)
        self.assertIn("ROCE_POLLERS=1", lines)
        self.assertIn("SERVED_NAME=DeepSeek-V4.1-Flash-1214", lines)
        self.assertIn("TF_TP_ROCE_POLLERS=1", lines)
        self.assertFalse(any(l.startswith("TF_DSV41_PREFILL_PIECES=") for l in lines))

    def test_roce_pollers_and_prefill_pieces_overrides(self):
        res = run_config(
            env={"ROCE_POLLERS": "2", "PREFILL_PIECES": "1", "VISION_ADDR": "10.0.0.2:19999"},
            cmd="""
dsv41_engine_env ENV_ARR
printf '%s\\n' "${ENV_ARR[@]}"
""",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.splitlines()
        self.assertIn("TF_TP_ROCE_POLLERS=2", lines)
        self.assertIn("TF_DSV41_PREFILL_PIECES=1", lines)
        self.assertIn("TF_DSV41_VISION_ADDR=10.0.0.2:19999", lines)

        res2 = run_config(
            env={"TF_TP_ROCE_POLLERS": "3", "TF_DSV41_PREFILL_PIECES": "0"},
            cmd="""
dsv41_engine_env ENV_ARR
printf '%s\\n' "${ENV_ARR[@]}"
""",
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        lines2 = res2.stdout.splitlines()
        self.assertIn("TF_TP_ROCE_POLLERS=3", lines2)
        self.assertIn("TF_DSV41_PREFILL_PIECES=0", lines2)

    def test_derisked_isolation_and_precedence(self):
        res = run_config(env={"DERISKED": "1"}, cmd='printf "%s|%s|%s\\n" "$DERISKED" "$SERVED_NAME" "$MODEL_DIR"')
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("1|DeepSeek-V4.1-Flash-1214-DERISKED|", res.stdout)
        self.assertTrue(res.stdout.strip().endswith("DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw"))

        # Reusing stock MODEL_DIR with DERISKED=1 must fail.
        bad = run_config(
            local_sh='DERISKED=1\nMODEL_DIR="$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"\n',
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("cannot reuse", bad.stderr)

        # Precedence: env > local.sh > .env > config.sh
        prec = run_config(
            env={"VISION_ON_WORKER": "0"},
            local_sh="VISION_ON_WORKER=1\nPOOL_TOKENS=1048576\n",
            dot_env="POOL_TOKENS=2097152\nROCE_POLLERS=4\n",
            cmd='printf "%s|%s|%s\\n" "$VISION_ON_WORKER" "$POOL_TOKENS" "$ROCE_POLLERS"',
        )
        self.assertEqual(prec.returncode, 0, prec.stderr)
        self.assertEqual(prec.stdout.strip(), "0|1048576|4")


class IsolatedToolsImportTests(unittest.TestCase):
    def test_tools_import_cleanly_with_python_I(self):
        for tool in ("client.py", "anthropiccheck.py", "toolcheck.py", "end_of_turn.py", "checklib.py"):
            with self.subTest(tool=tool):
                mod = tool[:-3]
                res = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        f"import importlib.util; s = importlib.util.spec_from_file_location({mod!r}, {str(ROOT / 'tools' / tool)!r}); "
                        f"m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print('OK')",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(res.stdout.strip(), "OK")

    def test_anthropiccheck_cli_entrypoint_reaches_import_cleanly_with_I(self):
        # Point API_URL to an unused local port: script must fail connecting, NOT with ModuleNotFoundError.
        res = subprocess.run(
            [sys.executable, "-I", str(ROOT / "tools/anthropiccheck.py")],
            env={"API_URL": "http://127.0.0.1:9"},
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("ModuleNotFoundError", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("cannot reach the server", res.stderr)


class PrepareFadviseTests(unittest.TestCase):
    def test_scoped_fadvise_drops_only_regular_files_in_explicit_dirs(self):
        # Extract _FADVISE_PY from scripts/prepare.sh and verify symlink safety + scoping.
        text = (ROOT / "scripts/prepare.sh").read_text()
        start = text.index("_FADVISE_PY='") + len("_FADVISE_PY='")
        end = text.index("\n'\nif [[ \"${DROP_PAGE_CACHE", start)
        snippet = text[start:end]

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            served = tmp / "model"
            outside = tmp / "hf_hub"
            served.mkdir()
            outside.mkdir()
            (served / "weights.safetensors").write_bytes(b"abc" * 1024)
            (outside / "blob.bin").write_bytes(b"xyz" * 1024)
            (served / "link.bin").symlink_to(outside / "blob.bin")

            res = subprocess.run(
                [sys.executable, "-c", snippet, str(served)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(res.stdout.strip().startswith("1 files"), res.stdout)


class StartDryRunTests(unittest.TestCase):
    def test_dry_run_start_sh_with_mocked_cluster(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = tmp / "repo"
            repo.mkdir()
            shutil.copy2(ROOT / "start.sh", repo / "start.sh")
            shutil.copytree(ROOT / "scripts", repo / "scripts")
            (repo / "zig").mkdir()
            (repo / "zig/Dockerfile").write_text("FROM scratch\n")
            (repo / "scripts/local.sh").unlink(missing_ok=True)
            (repo / "home").mkdir()
            model_dir = tmp / "model"
            model_dir.mkdir()

            bindir = tmp / "bin"
            bindir.mkdir()

            def write_stub(name, body):
                p = bindir / name
                p.write_text("#!/usr/bin/env bash\n" + body)
                p.chmod(p.stat().st_mode | stat.S_IEXEC)

            write_stub("ssh", """
while [[ "${1:-}" == -o ]]; do shift 2; done
shift || true
exec bash -c "$*"
""")
            write_stub("docker", """
case "${1:-}" in
  image) exit 1 ;;
  *) exit 0 ;;
esac
""")
            write_stub("ip", """
if [[ "$*" == *"route get"* ]]; then
  echo "192.0.2.2 dev enp1s0f1np1 src 192.0.2.1 uid 1000"
elif [[ "$*" == *"addr show"* ]]; then
  echo "5: enp1s0f1np1 inet 192.0.2.1/24 brd 192.0.2.255 scope global enp1s0f1np1"
fi
""")
            # Append a deterministic detect_link override to the temp copy's scripts/nodes.sh (no /sys RDMA needed).
            with (repo / "scripts/nodes.sh").open("a") as f:
                f.write("""
detect_link() {
  HEAD_ADDR=192.0.2.1; HEAD_DEV=enp1s0f1np1; HEAD_HCA=rocep1s0f1; HEAD_GID=3
  WORKER_ADDR=192.0.2.2; WORKER_DEV=enp1s0f1np1; WORKER_HCA=rocep1s0f1; WORKER_GID=3
  HEAD_HCAS=rocep1s0f1; WORKER_HCAS=rocep1s0f1
  NODE_DEV=("$HEAD_DEV" "$WORKER_DEV"); NODE_HCAS=("$HEAD_HCAS" "$WORKER_HCAS"); NODE_GID=("$HEAD_GID" "$WORKER_GID")
  LINK_HEAD_ADDR[1]=$HEAD_ADDR; LINK_WORKER_ADDR[1]=$WORKER_ADDR
  MASTER_ADDR=${MASTER_ADDR:-$HEAD_ADDR}
}
""")
            env = {
                "PATH": f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "HOME": str(tmp / "home"),
                "DRY_RUN": "1",
                "WORKER": "user@192.0.2.2",
                "MODEL_DIR": str(model_dir),
            }
            res = subprocess.run(["bash", str(repo / "start.sh")], env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("vision sidecar dsv41-vision on user@192.0.2.2 (192.0.2.2:18950", res.stdout)
            self.assertIn("TF_DSV41_VISION_ADDR=192.0.2.2:18950", res.stdout)
            self.assertIn("TF_TP_ROCE_POLLERS=1", res.stdout)


if __name__ == "__main__":
    unittest.main()
