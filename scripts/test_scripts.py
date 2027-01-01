"""Regression tests for stop.sh, ./start.sh with the prepared marker, and the prepared marker itself (scripts/config.sh).

Stop.sh and marker cases written for the 4-Spark recipe by SvangenStudios (MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold,
pull requests #4 and #5), adapted to this recipe's two ranks.

Offline: no Spark, GPU, Docker or network. Each test copies the scripts into a temporary folder and puts fake `ssh`, `scp`,
`docker`, `curl` and `getent` first on PATH. The fake ssh runs a worker's command locally with that worker's own HOME
and container list (under the test's folder); the fake docker keeps each Spark's containers as lines in a file.
Run: python3 -IB scripts/test_scripts.py       SCRIPTS_DIR=<a repository copy> tests the scripts there instead.
The scripts need bash 4 or later: BASH4=<path> picks one, else the first bash on PATH (or Homebrew's) that is.
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("SCRIPTS_DIR") or Path(__file__).resolve().parent.parent)
COPY = ["stop.sh", "start.sh", "scripts", "zig", "tools"]


def find_bash():
    for cand in [os.environ.get("BASH4"), shutil.which("bash"), "/opt/homebrew/bin/bash", "/usr/local/bin/bash"]:
        if not cand or not os.path.exists(cand):
            continue
        out = subprocess.run([cand, "-c", "echo ${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"], capture_output=True, text=True).stdout.strip().split()
        if len(out) == 2 and out[0].isdigit() and out[1].isdigit() and (int(out[0]), int(out[1])) >= (4, 3):
            return cand
    return None


BASH = find_bash()

FAKE_SSH = r"""#!BASH
# fake ssh: ssh [-o opt]... host command...; a host listed in $SIM/unreachable cannot be reached, one in $SIM/flaky
# answers `true` (the reachability probe) and drops every other command
while [[ "$1" == -o ]]; do shift 2; done
host=$1; shift
echo "$host $*" >> "$SIM/ssh.log"
grep -qxF "$host" "$SIM/unreachable" 2>/dev/null && { echo "ssh: connect to host $host: No route to host" >&2; exit 255; }
grep -qxF "$host" "$SIM/flaky" 2>/dev/null && [[ "$*" != true && "$*" != "bash -c true" ]] && { echo "Connection to $host closed by remote host." >&2; exit 255; }
mkdir -p "$SIM/home/$host"
[[ -e "$SIM/worker_mem_gb" && "$*" == *mem_available_gib* ]] && { cat "$SIM/worker_mem_gb"; exit 0; }
SIM_HOST=$host HOME="$SIM/home/$host" exec BASH -c "$*"
"""

FAKE_SCP = r"""#!BASH
# Copy launcher files into the same per-worker home that fake ssh uses.
set -eu
[[ "$1" != -q ]] || shift
[[ $# == 2 && "$2" == "w1:.local/state/dsv41-tensorfold/"* ]]
cp "$1" "$SIM/home/w1/${2#w1:}"
"""

FAKE_DOCKER = r"""#!BASH
# fake docker: each Spark's containers are lines in $SIM/hosts/<host>/containers; a container named in
# $SIM/hosts/<host>/stuck cannot be stopped or removed; with $SIM/hosts/<host>/ps_fails `docker ps` fails; with
# $SIM/image the image exists (its identity: "image-ident"); `run -d --name N` adds N
h=${SIM_HOST:-head}; d="$SIM/hosts/$h"; mkdir -p "$d"; touch "$d/containers"
echo "$h docker $*" >> "$SIM/docker.log"
has() { grep -qxF "$1" "$d/containers"; }
stuck() { grep -qxF "$1" "$d/stuck" 2>/dev/null; }
last=${!#}
case "$1" in
  ps) [[ ! -e "$d/ps_fails" ]] || { echo "Cannot connect to the Docker daemon" >&2; exit 1; }; cat "$d/containers" ;;
  inspect) has "$last" || { echo "Error: No such object: $last" >&2; exit 1; }
           if [[ "$*" == *State.Running* ]]; then
             if grep -qxF "$last" "$d/exited" 2>/dev/null; then
               [[ "$*" == *State.ExitCode* ]] && echo "false 1" || echo false
             else
               [[ "$*" == *State.ExitCode* ]] && echo "true 0" || echo true
             fi
           fi
           [[ "$*" != *Config.Env* || ! -e "$d/env" ]] || cat "$d/env" ;;
  stop) stuck "$last" && { echo "Error response from daemon: cannot stop container: $last" >&2; exit 1; }; true ;;
  rm) stuck "$last" && { echo "Error response from daemon: cannot remove container: $last" >&2; exit 1; }
      grep -vxF "$last" "$d/containers" > "$d/c.$$.new" || true; mv "$d/c.$$.new" "$d/containers" ;;
  logs) [[ -f "$d/logs.$last" ]] && cat "$d/logs.$last" || echo "a log line" ;;
  image) [[ -e "$SIM/image" ]] || exit 1; echo image-ident ;;
  run) if [[ "$*" == *"session_cache_trim /sessions "* ]]; then   # the disk guard's one-off container: run its script here
         v="$*"; v=${v#* -v }; exec BASH -c "${last//session_cache_trim \/sessions /session_cache_trim ${v%%:/sessions *} }"
       fi
       n=""; prev=""; for a in "$@"; do [[ "$prev" != --name ]] || n=$a; prev=$a; done; echo "$n" >> "$d/containers"; echo container-id ;;
  exec) [[ "$last" != *"prepared_trim /prepared "* ]] || exec BASH -c "${last//prepared_trim \/prepared /prepared_trim $HOME/.cache/dsv41-tensorfold/prepared-model }" ;;
  *) exit 0 ;;
esac
"""

FAKE_CURL = """#!/bin/sh
echo '{"requests_running": 0}'
"""

FAKE_GETENT = """#!/bin/sh
exit 2
"""

# macOS's paste reads stdin only when told "-" (GNU paste, on a Spark, by itself): stop.sh's `paste -sd, <<<...`
FAKE_PASTE = """#!/bin/sh
for a in "$@"; do case "$a" in -*) ;; *) exec /usr/bin/paste "$@" ;; esac; done
exec /usr/bin/paste "$@" -
"""

# (not the recipe's own container name: a sandboxed start.sh must never name a real one, whatever it leaves behind)
NAME = "tf-scripts-test-container"
WORKERS = {"WORKER": "w1"}


@unittest.skipIf(BASH is None, "needs bash 4 or later")
class ScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tf-scripts-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        for name in COPY:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, self.repo / name, ignore=shutil.ignore_patterns("local.sh", "__pycache__"))
            else:
                shutil.copy2(src, self.repo / name)
        self.sim = self.tmp / "sim"
        (self.sim / "hosts").mkdir(parents=True)
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        for name, body in [("ssh", FAKE_SSH), ("scp", FAKE_SCP), ("docker", FAKE_DOCKER), ("curl", FAKE_CURL), ("getent", FAKE_GETENT)]:
            p = bin_ / name
            p.write_text(body.replace("BASH", BASH))
            p.chmod(0o755)
        if sys.platform == "darwin":
            (bin_ / "paste").write_text(FAKE_PASTE)
            (bin_ / "paste").chmod(0o755)
        # the scripts' #!/usr/bin/env bash: a bash 4 first on PATH
        (bin_ / "bash").symlink_to(BASH)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.model = self.home / "model"
        self.model.mkdir()
        for name in ("config.json", "model.safetensors.index.json"):
            (self.model / name).write_text("{}")
        self.env = {
            "PATH": f"{bin_}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(self.home),
            "SIM": str(self.sim),
            "LANG": "C",
            "MODEL_DIR": str(self.model),
            "VISION": "0",  # the two rank launches are the subject of these tests
            "IMAGES_MODE": "0",
            "CONTAINER_NAME": NAME,
            "SPARK_ATTIC": "0",    # keep sandboxed tests isolated from host /run/spark-attic
            "MEMGUARD_GIB": "0",   # no background watchdog in a sandbox: start.sh would leave it running when the test ends
            **WORKERS,
        }

    def break_model_hash(self):
        # Fail reading the index but let the digest of stdin run. A truncated pipeline is not a valid fingerprint.
        real = shutil.which("sha256sum")
        self.assertIsNotNone(real)
        fake = self.tmp / "bin" / "sha256sum"
        fake.write_text('#!/bin/sh\ncase "$*" in *model.safetensors.index.json*) exit 1;; esac\n'
                        f'exec "{real}" "$@"\n')
        fake.chmod(0o755)

    def containers(self, host, *names):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "containers").write_text("".join(n + "\n" for n in names))

    def left(self, host):
        f = self.sim / "hosts" / host / "containers"
        return f.read_text().split() if f.exists() else []

    def stuck(self, host):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "stuck").write_text(NAME + "\n")

    def unreachable(self, *hosts):
        (self.sim / "unreachable").write_text("".join(h + "\n" for h in hosts))

    def flaky(self, *hosts):
        (self.sim / "flaky").write_text("".join(h + "\n" for h in hosts))

    def ps_fails(self, host):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "ps_fails").write_text("")

    def run_script(self, args, extra_env=None, timeout=20):
        env = {**self.env, **(extra_env or {})}
        try:
            r = subprocess.run([BASH, *args], cwd=self.repo, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:   # a script that waits for a Spark: its output so far tells where
            out = lambda b: b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
            return 124, f"timed out after {timeout} s\n" + out(e.stdout) + out(e.stderr)
        return r.returncode, r.stdout + r.stderr

    def bash(self, body, extra_env=None):
        """Source config.sh and nodes.sh in the copy, then run body; returns (exit code, output)."""
        script = f"set -euo pipefail\ncd {self.repo}\nsource ./scripts/config.sh\nsource ./scripts/nodes.sh\n{body}\n"
        return self.run_script(["-c", script], extra_env)

    def assertNoTraceback(self, out):
        self.assertNotIn("unbound variable", out)
        self.assertNotIn("syntax error", out)
        self.assertNotIn("command not found", out)


class StopSh(ScriptTest):
    def all_up(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)

    def test_every_rank_stopped_exits_zero(self):
        self.all_up()
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 0, out)
        self.assertIn("its GPU memory is free again", out)
        for h in ["head", "w1"]:
            self.assertEqual(self.left(h), [], h)

    def test_nothing_to_stop_exits_zero(self):
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 0, out)
        self.assertIn("nothing to stop", out)

    def test_worker_that_cannot_be_stopped_fails(self):
        self.all_up()
        self.stuck("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("could not stop rank 1", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [], "rank 0 is still stopped")
        self.assertNoTraceback(out)

    def test_unreachable_worker_fails(self):
        self.all_up()
        self.unreachable("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [])
        self.assertNoTraceback(out)

    def test_unreachable_worker_is_not_nothing_to_stop(self):
        self.unreachable("w1")
        self.containers("w1", NAME)
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertNotIn("nothing to stop", out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNoTraceback(out)

    def test_container_list_failing_on_a_worker_fails(self):
        self.all_up()
        self.ps_fails("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [])
        self.assertNoTraceback(out)

    def test_ssh_dropping_after_the_probe_fails(self):
        self.all_up()
        self.flaky("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertNoTraceback(out)

    def test_container_list_failing_here_fails(self):
        self.all_up()
        self.ps_fails("head")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 0 was left alone", out)
        self.assertNotIn("nothing to stop", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("head"), [NAME])
        self.assertEqual(self.left("w1"), [])
        self.assertNoTraceback(out)

    def test_container_list_failing_here_alone_is_not_nothing_to_stop(self):
        self.containers("head", NAME)
        self.ps_fails("head")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertNotIn("nothing to stop", out)
        self.assertEqual(self.left("head"), [NAME])

    def test_dry_run_stops_nothing(self):
        self.all_up()
        code, out = self.run_script(["stop.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertIn("nothing is stopped", out)
        for h in ["head", "w1"]:
            self.assertEqual(self.left(h), [NAME], h)

    def test_dry_run_with_a_spark_it_cannot_list_fails(self):
        for case, setup in [("docker ps fails", lambda: self.ps_fails("w1")), ("unreachable", lambda: self.unreachable("w1"))]:
            with self.subTest(case=case):
                self.setUp()
                self.all_up()
                setup()
                code, out = self.run_script(["stop.sh"], {"DRY_RUN": "1"})
                self.assertEqual(code, 1, out)
                self.assertIn("nothing is stopped", out)
                for h in ["head", "w1"]:
                    self.assertEqual(self.left(h), [NAME], h)


class StartRestart(ScriptTest):
    """./start.sh with only what needs a Spark replaced: the links (detect_links), flock, ss, free, hostname, curl's
    answers (the server ready, the smoke test's reply) and scripts/prepare.sh (it records that it ran)."""
    FAKES = {
        "flock": "#!/bin/sh\nexit 0\n",
        "ss": "#!/bin/sh\nexit 0\n",
        "free": "#!/bin/sh\necho 'Mem: 128 1 1 0 0 120'\n",
        "hostname": "#!/bin/sh\necho 10.0.0.1\n",
        "curl": "#!/bin/sh\ncase \"$*\" in *completions*) echo '{\"choices\": [{\"message\": {\"content\": \"OK\"}}], \"usage\": {\"completion_tokens\": 1}}' ;; "
                "*) echo '{\"requests_running\": 0}' ;; esac\n",
    }

    def setUp(self):
        super().setUp()
        bin_ = self.tmp / "bin"
        for name, body in self.FAKES.items():
            (bin_ / name).write_text(body)
            (bin_ / name).chmod(0o755)
        nodes = self.repo / "scripts" / "nodes.sh"
        nodes.write_text(nodes.read_text() + """
detect_links() {
  MASTER_ADDR=127.0.0.1
  NODE_DEV=(fake fake); NODE_HCAS=(fake fake); NODE_GID=(0 0); LINK_HEAD_ADDR=(127.0.0.1 127.0.0.1)
  LINK_WORKER_ADDR[1]=192.0.2.11
}
""")
        # the serve-flag check reads the image's capabilities: nothing to read here
        (self.repo / "scripts" / "zig_flags.py").write_text("import sys\nsys.stdin.read()\n")
        (self.repo / "scripts" / "prepare.sh").write_text("#!/usr/bin/env bash\necho prepared >> \"$SIM/events\"\n")
        (self.sim / "image").write_text("")
        self.env["MIN_AVAIL_GIB"] = "0"   # the memory check reads this machine's /proc/meminfo

    def launched(self):
        log = (self.sim / "docker.log").read_text() if (self.sim / "docker.log").exists() else ""
        return [l.split()[0] for l in log.splitlines() if " docker run -d " in l]

    def prepared(self):
        return (self.sim / "events").exists()

    def test_cold_vision_dry_run_resolves_the_sidecar_and_both_ranks(self):
        # The automatically detected worker address only exists after detect_links.
        for settings, host in [
            ({"VISION_ON_WORKER": "0"}, "127.0.0.1"),
            ({"VISION_ON_WORKER": "1"}, "192.0.2.11"),
            ({"VISION_ON_WORKER": "1", "VISION_ADDR": "192.0.2.12:18951"}, "192.0.2.12"),
        ]:
            with self.subTest(settings=settings):
                env = {"VISION": "1", "IMAGES_MODE": "native", "VISION_PORT": "18951",
                       "DRY_RUN": "1", "PREPARE": "auto", **settings}
                code, out = self.run_script([
                    "-c", 'source scripts/config.sh && source scripts/nodes.sh && '
                          'mkdir -p "$STATE_DIR" && write_prepared_marker',
                ], env)
                self.assertEqual(code, 0, out)
                code, out = self.run_script(["start.sh"], env)
                self.assertEqual(code, 0, out)
                self.assertNotIn("scripts/prepare.sh would run", out)
                address = host + ":18951"
                sidecar = [s for s in out.splitlines() if "[dry-run] vision sidecar" in s]
                self.assertEqual(len(sidecar), 1, out)
                self.assertIn(address, sidecar[0])
                self.assertEqual(out.split().count("TF_DSV41_VISION_ADDR=" + address), 2, out)
                self.assertEqual(self.launched(), [], out)

    def test_restart_starts_every_rank(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertEqual(code, 0, out)
        self.assertEqual(sorted(self.launched()), ["head", "w1"], out)
        self.assertIn("is now LIVE", out)

    def test_context_and_pool_are_independent(self):
        code, out = self.run_script(["start.sh", "restart"], {
            "PREPARE": "0", "CONTEXT": "400000", "POOL_TOKENS": "1048576", "PARALLEL": "6",
        })
        self.assertEqual(code, 0, out)
        commands = [s for s in (self.sim / "docker.log").read_text().splitlines() if " docker run -d " in s]
        self.assertEqual([s.split()[0] for s in commands], ["w1", "head"])
        for cmd in commands:
            self.assertIn("TF_DSV41_POOL_TOKENS=1048576", cmd.split())
        self.assertIn("--context 400000 --parallel 6", commands[1])

    def test_restart_stops_when_a_rank_cannot_be_stopped(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        self.stuck("w1")
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("could not stop rank 1", out)
        self.assertEqual(self.launched(), [], out)
        self.assertNotIn("is now LIVE", out)

    def test_bad_vision_setting_stops_nothing(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        for extra, msg in [
            ({"VISION": "1", "VISION_MAX_IMAGES": "101"}, "VISION_MAX_IMAGES must be in 1..100"),
            ({"VISION": "1", "VISION_ADAPTIVE_TOKENS": "2"}, "VISION_ADAPTIVE_TOKENS must be 0 or 1"),
            ({"VISION": "1", "VISION_EMBED_CACHE_MIB": "4097"}, "VISION_EMBED_CACHE_MIB must be"),
            ({"VISION": "1", "VISION_EMBED_CACHE_MIB": "1;rm"}, "VISION_EMBED_CACHE_MIB must be"),
            ({"VISION": "1", "VISION_ON_WORKER": "maybe"}, "VISION_ON_WORKER must be 0, 1, or auto"),
            ({"VISION": "1", "VISION_ON_WORKER": "auto", "VISION_AUTO_MARGIN_GIB": "-1"}, "VISION_AUTO_MARGIN_GIB must be"),
            ({"VISION": "1", "VISION_ON_WORKER": "auto", "VISION_ADDR": "10.0.0.2:18950"}, "cannot be combined with VISION_ADDR"),
            ({"VISION": "1", "VISION_ON_WORKER": "auto", "VISION_HOST": "127.0.0.1"}, "cannot be combined with VISION_HOST"),
            ({"VISION": "1", "VISION_ON_WORKER": "1", "VISION_ADDR": "127.0.0.1:18950"}, "cannot use loopback"),
            ({"VISION": "1", "VISION_ADDR": "010.0.0.2:18950"}, "valid IPv4 address"),
            ({"VISION": "1", "VISION_ON_WORKER": "1", "VISION_ADDR": "0.0.0.0:18950"}, "cannot use wildcard"),
            ({"VISION": "1", "VISION_ADDR": "0.0.0.0:18950"}, "cannot use wildcard"),
            ({"VISION": "1", "VISION_HOST": "10.0.0.1", "VISION_ADDR": "10.0.0.2:18950"}, "must match VISION_ADDR"),
        ]:
            with self.subTest(extra=extra):
                code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", **extra})
                self.assertNotEqual(code, 0, out)
                self.assertIn(msg, out)
                self.assertEqual(self.left("head"), [NAME], out)
                self.assertEqual(self.left("w1"), [NAME], out)

    def test_vision_ready_checks_protocol_and_rejects_unrelated_listener(self):
        import socket, struct, threading

        def serve(mode):
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            srv.listen(1)

            def run():
                try:
                    conn, _ = srv.accept()
                    with conn:
                        conn.settimeout(2)
                        if mode == "pong":
                            raw_len = conn.recv(4)
                            (n,) = struct.unpack("<I", raw_len)
                            _ = conn.recv(n)
                            pong = b'{"ok":true}'
                            conn.sendall(struct.pack("<I", len(pong)) + pong + struct.pack("<Q", 0))
                        else:
                            conn.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
                except OSError:
                    pass
                finally:
                    srv.close()

            th = threading.Thread(target=run, daemon=True)
            th.start()
            return port, th

        good_port, t1 = serve("pong")
        code, out = self.bash(f'vision_ready "127.0.0.1:{good_port}"')
        t1.join(timeout=2)
        self.assertEqual(code, 0, out)

        bad_port, t2 = serve("http")
        code, out = self.bash(f'vision_ready "127.0.0.1:{bad_port}"')
        t2.join(timeout=2)
        self.assertNotEqual(code, 0, out)

    def test_vision_host_wildcard_defaults_head_dial_to_loopback(self):
        code, out = self.run_script(["start.sh", "vision"], {
            "DRY_RUN": "1", "VISION": "1", "VISION_ON_WORKER": "0", "VISION_HOST": "0.0.0.0",
        })
        self.assertEqual(code, 0, out)
        self.assertIn("0.0.0.0:18950", out)

    def test_vision_staging_quotes_worker_home_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="worker home ") as wdir:
            wpath = Path(wdir)
            (wpath / "sentinel").write_text("keep")
            # Run the exact staging snippet from start.sh with a worker HOME containing spaces.
            code, out = self.run_script([
                "-c",
                'HOME="$1"; test -n "$HOME" && rm -rf "$HOME/.cache/dsv41-tensorfold/vision.staging" '
                '&& mkdir -p "$HOME/.cache/dsv41-tensorfold/vision.staging" '
                '&& rm -rf "$HOME/.cache/dsv41-tensorfold/vision" '
                '&& mv "$HOME/.cache/dsv41-tensorfold/vision.staging" "$HOME/.cache/dsv41-tensorfold/vision"',
                "_", str(wpath),
            ])
            self.assertEqual(code, 0, out)
            self.assertTrue((wpath / "sentinel").exists())
            self.assertTrue((wpath / ".cache/dsv41-tensorfold/vision").is_dir())

    def test_vision_lock_released_after_start_vision(self):
        src = (ROOT / "start.sh").read_text()
        self.assertIn("start_vision\nvision_unlock", src)

    def test_vision_restart_needs_rank_0_with_the_same_endpoint(self):
        code, out = self.run_script(["start.sh", "vision"], {"VISION": "1"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("rank 0 must be running", out)
        self.containers("head", NAME)   # running, but started without this vision endpoint
        code, out = self.run_script(["start.sh", "vision"], {"VISION": "1"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("different vision endpoint", out)
        self.assertEqual(self.launched(), [], out)

    def test_vision_dry_run_names_the_worker_placement(self):
        code, out = self.run_script(["start.sh", "vision"], {
            "DRY_RUN": "1", "VISION": "1", "VISION_ON_WORKER": "1",
            "VISION_ADDR": "10.0.0.2:18950", "VISION_EMBED_CACHE_MIB": "256",
            "VISION_ADAPTIVE_TOKENS": "1",
        })
        self.assertEqual(code, 0, out)
        self.assertIn("[dry-run] vision sidecar dsv41-vision on w1 (10.0.0.2:18950", out)
        self.assertIn("cache_mib=256", out)
        self.assertIn("adaptive_tokens=1", out)

    def test_vision_on_worker_auto_balances_head_and_worker_memory(self):
        code, raw_gb = self.bash("mem_available_gib")
        self.assertEqual(code, 0, raw_gb)
        host_gb = float(raw_gb.strip())
        base = {"VISION": "1", "IMAGES_MODE": "native", "VISION_PORT": "18951",
                "VISION_ON_WORKER": "auto", "DRY_RUN": "1", "PREPARE": "0"}
        for label, worker_gb, extra, expected_host, expected_preload, expected_unload in [
            ("worker freer by 3 GiB -> worker with idle_unload=60, preload=0",
             host_gb + 3.0, {}, "192.0.2.11", 0, 60),
            ("worker freer by 0.2 GiB (< 1.0 margin) -> head with idle_unload=0, preload=1",
             host_gb + 0.2, {}, "127.0.0.1", 1, 0),
            ("worker freer by 0.8 GiB (custom 0.5 margin) -> worker",
             host_gb + 0.8, {"VISION_AUTO_MARGIN_GIB": "0.5"}, "192.0.2.11", 0, 60),
            ("head freer -> head",
             max(0.0, host_gb - 2.0), {}, "127.0.0.1", 1, 0),
            ("explicit VISION_IDLE_UNLOAD_S=0 overrides worker default",
             host_gb + 3.0, {"VISION_IDLE_UNLOAD_S": "0"}, "192.0.2.11", 1, 0),
            ("explicit VISION_IDLE_UNLOAD_S=90 respected on head",
             host_gb + 0.2, {"VISION_IDLE_UNLOAD_S": "90"}, "127.0.0.1", 0, 90),
        ]:
            with self.subTest(case=label):
                (self.sim / "worker_mem_gb").write_text(f"{worker_gb:.1f}\n")
                code, out = self.run_script(["start.sh"], {**base, **extra})
                self.assertEqual(code, 0, out)
                address = expected_host + ":18951"
                sidecar = [s for s in out.splitlines() if "[dry-run] vision sidecar" in s]
                self.assertEqual(len(sidecar), 1, out)
                self.assertIn(address, sidecar[0])
                self.assertIn(f"preload={expected_preload}", sidecar[0])
                self.assertIn(f"idle_unload_s={expected_unload}", sidecar[0])
                self.assertEqual(out.split().count("TF_DSV41_VISION_ADDR=" + address), 2, out)

    def test_vision_on_worker_auto_falls_back_to_head_when_worker_unreachable_in_dry_run(self):
        (self.sim / "unreachable").write_text("w1\n")
        code, out = self.run_script(["start.sh"], {
            "VISION": "1", "IMAGES_MODE": "native", "VISION_PORT": "18951",
            "VISION_ON_WORKER": "auto", "DRY_RUN": "1", "PREPARE": "0",
        })
        self.assertEqual(code, 0, out)
        self.assertIn("Vision placement (auto): head", out)
        self.assertIn("127.0.0.1:18951", out)
        self.assertIn("preload=1", out)
        self.assertIn("idle_unload_s=0", out)

    def test_vision_restart_auto_follows_running_rank_0_endpoint(self):
        code, out = self.run_script(["start.sh", "vision"], {"VISION": "1", "VISION_ON_WORKER": "auto", "VISION_WAIT": "1"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("rank 0 must be running", out)
        self.containers("head", NAME)
        (self.sim / "hosts" / "head" / "env").write_text("TF_DSV41_VISION_ADDR=192.0.2.11:18950\n")
        code, out = self.run_script(["start.sh", "vision"], {"VISION": "1", "VISION_ON_WORKER": "auto", "VISION_WAIT": "1"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("on w1", out)
        self.assertIn("192.0.2.11:18950", out)
        self.assertIn("preload=0", out)
        self.assertIn("idle_unload_s=60", out)

    def test_restart_stops_when_a_worker_cannot_be_checked(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        self.ps_fails("w1")
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertNotEqual(code, 0, out)
        self.assertEqual(self.launched(), [], out)

    def test_failed_model_hash_starts_nothing(self):
        # no marker yet, or an empty one: a failed hash must not read as "Ready" and start the ranks
        self.break_model_hash()
        state = self.home / ".local/state/dsv41-tensorfold"
        for marker in [None, ""]:
            with self.subTest(marker=marker):
                if marker is not None:
                    state.mkdir(parents=True, exist_ok=True)
                    (state / "prepared").write_text(marker)
                code, out = self.run_script(["start.sh"])
                self.assertNotEqual(code, 0, out)
                self.assertNotIn("Ready:", out)
                self.assertIn("cannot compute prepared_state", out)
                self.assertEqual(self.launched(), [], out)
                self.assertFalse(self.prepared(), out)

    def test_old_marker_runs_prepare_once(self):
        state = self.home / ".local/state/dsv41-tensorfold"
        state.mkdir(parents=True)
        (state / "prepared").write_text("model=old image=old kit=old\n")
        code, out = self.run_script(["start.sh"])
        self.assertEqual(code, 0, out)
        self.assertEqual((self.sim / "events").read_text().splitlines(), ["prepared"])


class StartOnRunningPair(ScriptTest):
    """./start.sh when both ranks already run: success only once the server answers."""

    def running_pair(self, models_answer, env=None):
        """Both ranks run with a matching marker; `models_answer` is what the fake curl does for /v1/models."""
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        code, out = self.run_script([
            "-c", 'source scripts/config.sh && source scripts/nodes.sh && mkdir -p "$STATE_DIR" && write_prepared_marker',
        ], env)
        self.assertEqual(code, 0, out)
        (self.tmp / "bin" / "curl").write_text("#!/bin/sh\ncase \"$*\" in *v1/models*) " + models_answer + " ;; esac\n")

    def test_start_on_a_serving_pair_says_already_running(self):
        self.running_pair("exit 0")
        code, out = self.run_script(["start.sh"])
        self.assertEqual(code, 0, out)
        self.assertIn("already running on both Sparks", out)
        self.assertNotIn(" docker run -d ", (self.sim / "docker.log").read_text(), out)

    def test_start_on_a_loading_pair_waits_for_the_server(self):
        self.running_pair('[ -e "$SIM/loaded" ] && exit 0; : > "$SIM/loaded"; exit 22')
        code, out = self.run_script(["start.sh"])
        self.assertEqual(code, 0, out)
        self.assertTrue((self.sim / "loaded").exists(), out)
        self.assertIn("already running on both Sparks", out)

    def test_start_fails_when_the_running_pair_never_answers(self):
        self.running_pair("exit 22")
        code, out = self.run_script(["start.sh"], {"WAIT_TIMEOUT": "0"})
        self.assertEqual(code, 1, out)
        self.assertIn("did not answer", out)
        self.assertNotIn("already running on both Sparks", out)

    def test_start_fails_when_a_rank_exits_while_waiting(self):
        self.running_pair('echo "' + NAME + '" >> "$SIM/hosts/w1/exited"; exit 22')
        code, out = self.run_script(["start.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("a rank exited", out)

    def test_start_on_a_running_pair_does_not_replace_a_missing_api_key(self):
        key = self.tmp / "api-key"
        env = {"API_KEY": "1", "API_KEY_FILE": str(key), "WAIT_TIMEOUT": "0"}
        self.running_pair("exit 22", env)
        code, out = self.run_script(["start.sh"], env)
        self.assertEqual(code, 1, out)
        self.assertIn("cannot read " + str(key), out)
        self.assertFalse(key.exists(), out)

    def test_start_on_a_running_pair_sends_the_existing_api_key(self):
        key = self.tmp / "api-key"
        key.write_text("sk-tf-test\n")
        key.chmod(0o600)
        env = {"API_KEY": "1", "API_KEY_FILE": str(key), "WAIT_TIMEOUT": "0"}
        self.running_pair('for a; do case "$a" in @*) grep -q "Bearer sk-tf-test" "${a#@}" && exit 0 ;; esac; done; exit 22', env)
        code, out = self.run_script(["start.sh"], env)
        self.assertEqual(code, 0, out)
        self.assertIn("already running on both Sparks", out)


class ProgramLimit(ScriptTest):
    """PROGRAMS_MAX defaults to 64, accepts zero (unlimited), and respects TF_DSV41_PROGRAMS_MAX precedence."""

    def forwarded(self, extra):
        code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
        self.assertEqual(code, 0, out)
        return [line for line in out.splitlines() if line.startswith("TF_DSV41_PROGRAMS_MAX=")]

    def test_default_is_forwarded(self):
        self.assertEqual(self.forwarded({}), ["TF_DSV41_PROGRAMS_MAX=64"])

    def test_set_is_forwarded(self):
        self.assertEqual(self.forwarded({"PROGRAMS_MAX": "0"}), ["TF_DSV41_PROGRAMS_MAX=0"])

    def test_engine_variable_is_kept_and_the_recipe_variable_wins(self):
        self.assertEqual(self.forwarded({"TF_DSV41_PROGRAMS_MAX": "48"}), ["TF_DSV41_PROGRAMS_MAX=48"])
        self.assertEqual(self.forwarded({"TF_DSV41_PROGRAMS_MAX": "48", "PROGRAMS_MAX": "32"}), ["TF_DSV41_PROGRAMS_MAX=32"])


class PreparedState(ScriptTest):
    BODY = 'image_ident() { echo image-ident; }\nprepared_state'

    def state(self, extra=None):
        code, out = self.bash(self.BODY, extra)
        self.assertEqual(code, 0, out)
        self.assertNoTraceback(out)
        return out.strip()

    def assertChanges(self, extra=None, edit=None):
        before = self.state()
        if edit:
            edit()
        after = self.state(extra)
        self.assertNotEqual(before, after, f"the marker did not change: {after}")

    def test_same_settings_same_marker(self):
        self.assertEqual(self.state(), self.state())

    def test_model_dirs_change_marker(self):
        for key in ("MODEL_DIR", "WORKER_MODEL_DIR"):
            with self.subTest(key=key):
                self.assertChanges({key: str(self.tmp / "other-model")})

    def test_engram_identity_changes_marker(self):
        for key, value in (("ENGRAM_ID", "local/model"), ("ENGRAM_REVISION", "123456789abcdef"),
                           ("HEAD_ENGRAM_DIR", "/a"), ("WORKER_ENGRAM_DIR", "/b")):
            with self.subTest(key=key):
                self.assertChanges({key: value})

    def test_pool_and_slots_change_marker(self):
        for key, value in (("CONTEXT", "32768"), ("POOL_TOKENS", "1048576"), ("KV_SPLIT", "1"), ("PARALLEL", "6")):
            with self.subTest(key=key):
                self.assertChanges({key: value})

    def test_missing_checkpoint_metadata_changes_marker(self):
        for name in ("config.json", "model.safetensors.index.json"):
            with self.subTest(name=name):
                path = self.model / name
                self.assertChanges(edit=path.unlink)
                self.assertIn("@missing", self.state())
                path.write_text("{}")

    def test_config_change_changes_marker(self):
        self.assertChanges(edit=lambda: (self.model / "config.json").write_text('{"width":128}'))

    def test_same_length_index_change_changes_marker(self):
        path = self.model / "model.safetensors.index.json"
        path.write_text('{"shard":1}')
        self.assertChanges(edit=lambda: path.write_text('{"shard":2}'))

    def test_spaces_in_paths_count(self):
        a = self.state({"ASSETS_DIR": "/data/my assets"})
        b = self.state({"ASSETS_DIR": "/data/myassets"})
        self.assertNotEqual(a, b)

    def test_no_two_settings_give_the_same_marker(self):
        # a field's value holding the next field's text must not shift it into that field
        a = {"HEAD_ENGRAM_DIR": "/a wengram=/b", "WORKER_ENGRAM_DIR": "/c"}
        b = {"HEAD_ENGRAM_DIR": "/a", "WORKER_ENGRAM_DIR": "/b wengram=/c"}
        self.assertNotEqual(self.state(a), self.state(b))

    def test_model_hash_failure_rejects_marker(self):
        self.break_model_hash()
        for setting in ("set -o pipefail", "set +o pipefail"):
            with self.subTest(setting=setting):
                code, out = self.bash(setting + "\n" + self.BODY)
                self.assertNotEqual(code, 0, out)
                self.assertNotIn("model=", out)

    def test_marker_does_not_depend_on_the_locale(self):
        a = self.state({"ASSETS_DIR": "/data/\u00e5", "LC_ALL": "C"})
        utf8 = "en_US.UTF-8" if sys.platform == "darwin" else "C.UTF-8"
        b = self.state({"ASSETS_DIR": "/data/\u00e5", "LC_ALL": utf8})
        self.assertEqual(a, b)

    def test_writing_the_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        body = 'image_ident() { echo image-ident; }\nmkdir -p "$STATE_DIR"\nwrite_prepared_marker'
        code, out = self.bash(body)
        self.assertEqual(code, 0, out)
        self.assertEqual(marker.read_text().strip(), self.state())

    def test_failed_hash_keeps_the_previous_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        marker.parent.mkdir(parents=True)
        marker.write_text("model=valid-before\n")
        self.break_model_hash()
        code, out = self.bash('image_ident() { echo image-ident; }\nwrite_prepared_marker')
        self.assertNotEqual(code, 0, out)
        self.assertEqual(marker.read_text(), "model=valid-before\n")
        self.assertFalse(marker.with_name("prepared.new").exists(), out)

    def test_failed_rename_keeps_the_previous_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        marker.parent.mkdir(parents=True)
        marker.write_text("model=valid-before\n")
        fake = self.tmp / "bin" / "mv"
        fake.write_text("#!/bin/sh\necho 'mv: cannot move' >&2\nexit 1\n")
        fake.chmod(0o755)
        code, out = self.bash('image_ident() { echo image-ident; }\nwrite_prepared_marker')
        self.assertNotEqual(code, 0, out)
        self.assertEqual(marker.read_text(), "model=valid-before\n")

    def test_existing_fields_still_change_marker(self):
        for var, value in [("DRAFTS", "0"), ("ASSETS_DIR", "/other/assets"), ("WORKER", "w9"), ("TF_REF", "1234")]:
            with self.subTest(var=var):
                self.assertChanges({var: value})



class ResidentLimit(ScriptTest):
    """SESSION_RESIDENT_GIB forwards when set and validates finite non-negative range before restart."""

    def forwarded(self, extra):
        code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}" | grep RESIDENT_GIB || true', extra)
        self.assertEqual(code, 0, out)
        return out.split()

    def test_unset_is_not_forwarded(self):
        self.assertEqual(self.forwarded({}), [])

    def test_set_and_precedence(self):
        self.assertEqual(self.forwarded({"SESSION_RESIDENT_GIB": "0.5"}), ["TF_DSV41_SESSION_RESIDENT_GIB=0.5"])
        self.assertEqual(self.forwarded({"SESSION_RESIDENT_GIB": "0"}), ["TF_DSV41_SESSION_RESIDENT_GIB=0"])
        self.assertEqual(self.forwarded({"TF_DSV41_SESSION_RESIDENT_GIB": "2"}), ["TF_DSV41_SESSION_RESIDENT_GIB=2"])
        self.assertEqual(self.forwarded({"TF_DSV41_SESSION_RESIDENT_GIB": "2", "SESSION_RESIDENT_GIB": "1"}),
                         ["TF_DSV41_SESSION_RESIDENT_GIB=1"])

    def test_invalid_values_fail_before_restart(self):
        for bad in ("-1", "NaN", "abc", "9" * 400, "17179869184"):
            with self.subTest(bad=bad):
                code, out = self.run_script(["start.sh", "restart"], {"DRY_RUN": "1", "SESSION_RESIDENT_GIB": bad})
                self.assertNotEqual(code, 0, out)
                self.assertIn("SESSION_RESIDENT_GIB must be", out)


class LookupRows(ScriptTest):
    """LOOKUP_MAX_ROWS forwards TF_DSV41_MAX_ROWS and validates 2..16 before restart."""

    def test_optional_limit_and_precedence(self):
        for extra, want in [
            ({}, []),
            ({"LOOKUP_MAX_ROWS": ""}, []),
            ({"TF_DSV41_MAX_ROWS": "16"}, ["TF_DSV41_MAX_ROWS=16"]),
            ({"TF_DSV41_MAX_ROWS": "16", "LOOKUP_MAX_ROWS": "3"}, ["TF_DSV41_MAX_ROWS=3"]),
        ]:
            with self.subTest(extra=extra):
                code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
                self.assertEqual(code, 0, out)
                self.assertEqual([x for x in out.splitlines() if x.startswith("TF_DSV41_MAX_ROWS=")], want)

    def test_bounds_before_restart(self):
        for bad in ("0", "1", "17", "-2", "abc", "99999999999999999999"):
            with self.subTest(bad=bad):
                code, out = self.run_script(["start.sh", "restart"], {"DRY_RUN": "1", "LOOKUP_MAX_ROWS": bad})
                self.assertNotEqual(code, 0, out)
                self.assertIn("LOOKUP_MAX_ROWS must be an integer from 2 to 16", out)


class OldestPrefill(ScriptTest):
    """PREFILL_OLDEST_PCT forwards TF_DSV41_PREFILL_OLDEST_PCT and validates 0..100."""

    def test_optional_share_and_precedence(self):
        for extra, want in [
            ({}, []),
            ({"PREFILL_OLDEST_PCT": ""}, []),
            ({"PREFILL_OLDEST_PCT": "0"}, ["TF_DSV41_PREFILL_OLDEST_PCT=0"]),
            ({"TF_DSV41_PREFILL_OLDEST_PCT": "100"}, ["TF_DSV41_PREFILL_OLDEST_PCT=100"]),
            ({"TF_DSV41_PREFILL_OLDEST_PCT": "100", "PREFILL_OLDEST_PCT": "25"}, ["TF_DSV41_PREFILL_OLDEST_PCT=25"]),
        ]:
            with self.subTest(extra=extra):
                code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
                self.assertEqual(code, 0, out)
                self.assertEqual([x for x in out.splitlines() if x.startswith("TF_DSV41_PREFILL_OLDEST_PCT=")], want)

    def test_invalid_share_fails_before_restart(self):
        for bad in ("-1", "101", "25.5", "abc"):
            with self.subTest(bad=bad):
                code, out = self.run_script(["start.sh", "restart"], {"DRY_RUN": "1", "PREFILL_OLDEST_PCT": bad})
                self.assertNotEqual(code, 0, out)
                self.assertIn("PREFILL_OLDEST_PCT must be", out)


class AssetNeeds(ScriptTest):
    """generate_assets.sh checks which kernels are missing for both ranks at once, then compiles rank by rank."""

    def setUp(self):
        super().setUp()
        self.assets = self.tmp / "assets"
        (self.assets / "aot").mkdir(parents=True)
        for name in ("engram-token-map.bin", "sigs.json", "aot/aot.json"):
            (self.assets / name).write_text("x")
        with open(self.assets / "rope.bin", "wb") as f:  # sparse: CONTEXT 4096 + 2048 rows
            f.truncate(16 + 2 * (4096 + 2048) * 64 * 4)
        cache = self.tmp / "cache"
        env = {"ASSETS_DIR": str(self.assets), "CACHE_ROOT": str(cache), "STATE_DIR": str(self.tmp / "state"), "CONTEXT": "4096"}
        code, out = self.bash('echo "$CACHE_ROOT/triton-ref-${REF_TF_REV:0:8} $CACHE_ROOT/triton-tools-${REF_RECIPE_REV:0:8}"', env)
        self.assertEqual(code, 0, out)
        ref, tools = map(Path, out.split()[-2:])
        rope = ref / "src/tensorfold/families/deepseek_v41/cuda/rope.py"
        rope.parent.mkdir(parents=True)
        rope.write_text("")
        tools.mkdir(parents=True)
        for name in ("triton_fill.py", "dsv41_rope_tables.py"):
            (tools / name).write_text("")
        self.assets_env = env

    def docker(self, needs):
        p = self.tmp / "bin" / "docker"
        p.write_text(f"""#!{BASH}
a=" $* "
case "$a" in
  *" aot-needs "*) r=${{a##*TF_TP_RANK=}}; r=${{r%% *}}; echo "start $r" >> "$SIM/order"
{needs}
    echo "needs $r" >> "$SIM/order" ;;
  *" compile "*) r=${{a##*needs-r}}; echo "compile ${{r%%.*}}" >> "$SIM/order" ;;
esac
""")
        p.chmod(0o755)

    def order(self):
        return (self.sim / "order").read_text().splitlines()

    def test_both_ranks_are_checked_at_once_before_compiling(self):
        # a rank's check ends only when the other one has started too: one after the other would time out
        self.docker('for _ in {1..100}; do [[ $(grep -c start "$SIM/order") != 2 ]] || break; sleep 0.1; done\n'
                    '[[ $(grep -c start "$SIM/order") == 2 ]] || exit 1')
        code, out = self.run_script(["scripts/generate_assets.sh"], self.assets_env)
        self.assertEqual(code, 0, out)
        self.assertNoTraceback(out)
        self.assertEqual(sorted(self.order()[2:4]), ["needs 0", "needs 1"])
        self.assertEqual(self.order()[4:], ["compile 0", "compile 1"])

    def test_a_failed_check_stops_the_script(self):
        for bad in ("0", "1"):
            with self.subTest(rank=bad):
                (self.sim / "order").unlink(missing_ok=True)
                self.docker(f'    [[ $r != {bad} ]] || exit 3')
                code, out = self.run_script(["scripts/generate_assets.sh"], self.assets_env)
                self.assertNotEqual(code, 0, out)
                self.assertIn(f"needs of rank {bad} failed", out)
                self.assertFalse([x for x in self.order() if x.startswith("compile")])

class PrefillShare(ScriptTest):
    """PREFILL_SHARE forwards TF_DSV41_PREFILL_SHARE and validates a share above 0 and at most 1."""

    def test_optional_share_and_precedence(self):
        for extra, want in [
            ({}, []),
            ({"PREFILL_SHARE": ""}, []),
            ({"PREFILL_SHARE": "0.65"}, ["TF_DSV41_PREFILL_SHARE=0.65"]),
            ({"TF_DSV41_PREFILL_SHARE": "1"}, ["TF_DSV41_PREFILL_SHARE=1"]),
            ({"TF_DSV41_PREFILL_SHARE": "1", "PREFILL_SHARE": "0.5"}, ["TF_DSV41_PREFILL_SHARE=0.5"]),
        ]:
            with self.subTest(extra=extra):
                code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
                self.assertEqual(code, 0, out)
                self.assertEqual([x for x in out.splitlines() if x.startswith("TF_DSV41_PREFILL_SHARE=")], want)

    def test_invalid_share_fails_before_restart(self):
        for bad in ("0", "0.0", "1.5", "-0.5", "50", "abc"):
            with self.subTest(bad=bad):
                code, out = self.run_script(["start.sh", "restart"], {"DRY_RUN": "1", "PREFILL_SHARE": bad})
                self.assertNotEqual(code, 0, out)
                self.assertIn("PREFILL_SHARE must be", out)


class EffortBudgets(StartRestart):
    """THINKING_BUDGET_LOW / MEDIUM forward only when non-zero and reject invalid values."""

    def test_forwarding_and_validation(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "PREPARE": "0",
                                                   "THINKING_BUDGET_LOW": "1024", "THINKING_BUDGET_MEDIUM": "4096"})
        self.assertEqual(code, 0, out)
        self.assertIn("--thinking-budget-low 1024", out)
        self.assertIn("--thinking-budget-medium 4096", out)
        for bad in ("-1", "4294967296", "abc"):
            code, out = self.run_script(["start.sh", "restart"], {"DRY_RUN": "1", "THINKING_BUDGET_LOW": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("THINKING_BUDGET_LOW must be", out)


class RuntimeMemoryGuardrails(StartRestart):
    """Runtime floor/cache defaults, alias precedence, validation, marker invariance, and context-vs-pool warning."""

    def env_map(self, extra=None):
        code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
        self.assertEqual(code, 0, out)
        return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)

    def test_safe_runtime_defaults(self):
        m = self.env_map()
        self.assertEqual(m["TF_DSV41_FLOOR_HARD_GIB"], "2.0")
        self.assertEqual(m["TF_DSV41_PF_WS_FLOOR_GIB"], "3.0")
        self.assertEqual(m["TF_DSV41_GRAPH_FLOOR_GIB"], "3.5")
        self.assertEqual(m["TF_DSV41_GRAPHS_MAX"], "24")
        self.assertEqual(m["TF_DSV41_PROGRAMS_MAX"], "64")
        self.assertNotIn("TF_DSV41_DRAFT_GRAPHS_MAX", m)

    def test_derived_floors_scale_with_higher_hard_or_workspace_floor(self):
        m_hard = self.env_map({"FLOOR_GIB": "5.0", "FLOOR_HARD_GIB": "4.0"})
        self.assertEqual(m_hard["TF_DSV41_PF_WS_FLOOR_GIB"], "4.0")
        self.assertEqual(m_hard["TF_DSV41_GRAPH_FLOOR_GIB"], "4.125")
        m_ws = self.env_map({"PF_WS_FLOOR_GIB": "4.0"})
        self.assertEqual(m_ws["TF_DSV41_PF_WS_FLOOR_GIB"], "4.0")
        self.assertEqual(m_ws["TF_DSV41_GRAPH_FLOOR_GIB"], "4.125")

    def test_raw_tf_aliases_and_recipe_precedence(self):
        m = self.env_map({
            "TF_DSV41_GRAPH_FLOOR_GIB": "4.2",
            "TF_DSV41_PF_WS_FLOOR_GIB": "3.4",
            "TF_DSV41_GRAPHS_MAX": "16",
            "TF_DSV41_DRAFT_GRAPHS_MAX": "32",
        })
        self.assertEqual(m["TF_DSV41_GRAPH_FLOOR_GIB"], "4.2")
        self.assertEqual(m["TF_DSV41_PF_WS_FLOOR_GIB"], "3.4")
        self.assertEqual(m["TF_DSV41_GRAPHS_MAX"], "16")
        self.assertEqual(m["TF_DSV41_DRAFT_GRAPHS_MAX"], "32")

        m2 = self.env_map({
            "TF_DSV41_GRAPH_FLOOR_GIB": "4.2", "GRAPH_FLOOR_GIB": "3.8",
            "TF_DSV41_PF_WS_FLOOR_GIB": "3.4", "PF_WS_FLOOR_GIB": "3.2",
            "TF_DSV41_GRAPHS_MAX": "16", "GRAPHS_MAX": "0",
            "TF_DSV41_DRAFT_GRAPHS_MAX": "32", "DRAFT_GRAPHS_MAX": "0",
        })
        self.assertEqual(m2["TF_DSV41_GRAPH_FLOOR_GIB"], "3.8")
        self.assertEqual(m2["TF_DSV41_PF_WS_FLOOR_GIB"], "3.2")
        self.assertEqual(m2["TF_DSV41_GRAPHS_MAX"], "0")
        self.assertEqual(m2["TF_DSV41_DRAFT_GRAPHS_MAX"], "0")

    def test_invalid_runtime_knobs_fail_before_stopping_containers(self):
        for var, bad in [
            ("GRAPH_FLOOR_GIB", "-1"),
            ("PF_WS_FLOOR_GIB", "NaN"),
            ("GRAPHS_MAX", "2147483648"),
            ("PROGRAMS_MAX", "4294967296"),
            ("DRAFT_GRAPHS_MAX", "-1"),
            ("FLOOR_HARD_GIB", "0"),
            ("FLOOR_HARD_GIB", "4.0"),  # > default FLOOR_GIB=3.5
        ]:
            with self.subTest(var=var, bad=bad):
                self.containers("head", NAME)
                self.containers("w1", NAME)
                code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", var: bad})
                self.assertNotEqual(code, 0, out)
                self.assertEqual(self.left("head"), [NAME])
                self.assertEqual(self.left("w1"), [NAME])

    def test_runtime_guardrails_keep_image_hash_and_prepared_state_unchanged(self):
        base_code, base_out = self.bash('image_ident() { echo image-ident; }\necho "$(image_hash)"\nprepared_state')
        self.assertEqual(base_code, 0, base_out)
        mod_code, mod_out = self.bash(
            'image_ident() { echo image-ident; }\necho "$(image_hash)"\nprepared_state',
            {"GRAPH_FLOOR_GIB": "4.0", "PF_WS_FLOOR_GIB": "3.5", "GRAPHS_MAX": "16",
             "PROGRAMS_MAX": "32", "DRAFT_GRAPHS_MAX": "16", "VISION_MALLOC_TUNING": "0",
             "VISION_IDLE_UNLOAD_S": "600"},
        )
        self.assertEqual(mod_code, 0, mod_out)
        self.assertEqual(base_out, mod_out)

    def test_lower_context_warns_only_when_pool_tokens_is_defaulted(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "PREPARE": "0", "CONTEXT": "131072"})
        self.assertEqual(code, 0, out)
        self.assertIn("POOL_TOKENS=1572864", out)
        self.assertIn("POOL_TOKENS=524288", out)

        code2, out2 = self.run_script(["start.sh"], {
            "DRY_RUN": "1", "PREPARE": "0", "CONTEXT": "131072", "POOL_TOKENS": "1572864",
        })
        self.assertEqual(code2, 0, out2)
        self.assertNotIn("To reduce KV memory", out2)
        self.assertNotIn("still POOL_TOKENS=", out2)


class VisionIdleUnload(StartRestart):
    """VISION_IDLE_UNLOAD_S defaults to 60 on worker (0 on head), skips preload when >0, and validates 0..999999."""

    def test_defaults_and_preload_coupling(self):
        code_h, out_h = self.run_script(["start.sh"], {
            "DRY_RUN": "1", "PREPARE": "0", "VISION": "1", "VISION_ON_WORKER": "0",
        })
        self.assertEqual(code_h, 0, out_h)
        self.assertIn("idle_unload_s=0", out_h)
        self.assertIn("preload=1", out_h)

        code_w, out_w = self.run_script(["start.sh"], {
            "DRY_RUN": "1", "PREPARE": "0", "VISION": "1", "VISION_ON_WORKER": "1",
            "FABRIC_PEER": "192.0.2.2",
        })
        self.assertEqual(code_w, 0, out_w)
        self.assertIn("idle_unload_s=60", out_w)
        self.assertIn("preload=0", out_w)

        code_w0, out_w0 = self.run_script(["start.sh"], {
            "DRY_RUN": "1", "PREPARE": "0", "VISION": "1", "VISION_ON_WORKER": "1",
            "FABRIC_PEER": "192.0.2.2", "VISION_IDLE_UNLOAD_S": "0",
        })
        self.assertEqual(code_w0, 0, out_w0)
        self.assertIn("idle_unload_s=0", out_w0)
        self.assertIn("preload=1", out_w0)

    def test_dry_run_and_validation(self):
        for on_worker in ("0", "1"):
            with self.subTest(on_worker=on_worker):
                code, out = self.run_script(["start.sh"], {
                    "DRY_RUN": "1", "PREPARE": "0", "VISION": "1", "VISION_ON_WORKER": on_worker,
                    "FABRIC_PEER": "192.0.2.2", "VISION_IDLE_UNLOAD_S": "600",
                })
                self.assertEqual(code, 0, out)
                self.assertIn("idle_unload_s=600", out)
                self.assertIn("preload=0", out)
        for bad in ("-1", "1000000", "60.5", "abc"):
            with self.subTest(bad=bad):
                code, out = self.run_script(["start.sh", "restart"], {
                    "DRY_RUN": "1", "PREPARE": "0", "VISION": "1", "VISION_IDLE_UNLOAD_S": bad,
                })
                self.assertNotEqual(code, 0, out)
                self.assertIn("VISION_IDLE_UNLOAD_S must be", out)


class MemguardDiagnostics(ScriptTest):
    """memguard.sh logs trigger reason, pre-kill meminfo summary, and failed docker kill codes."""

    def run_guard_once(self, meminfo_text, docker_exit=0, floor="2.0", hold="0.3", hard="1", tag="a"):
        memfile = self.tmp / f"meminfo-{tag}"
        memfile.write_text(meminfo_text)
        log = self.tmp / f"memguard-{tag}.log"
        pidfile = self.tmp / f"memguard-{tag}.pid"
        docker_bin = self.tmp / "bin" / "docker"
        docker_bin.write_text(
            f"#!/bin/sh\necho \"$*\" >> '{self.tmp / 'mg-docker.log'}'\nexit {docker_exit}\n"
        )
        docker_bin.chmod(0o755)
        env = {**self.env, "MEMGUARD_MEMINFO": str(memfile)}
        with subprocess.Popen([BASH, str(self.repo / "scripts/memguard.sh"), "run",
                               NAME, floor, str(log), str(pidfile), hold, hard],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
            try:
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    if log.exists():
                        txt = log.read_text()
                        if ("killed container" in txt or "docker kill exited" in txt) and "meminfo:" in txt:
                            break
                    time.sleep(0.1)
            finally:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        return log.read_text() if log.exists() else ""

    def test_sustained_and_hard_trigger_log_meminfo_and_kill_errors(self):
        low_soft = (
            "MemTotal:       125829120 kB\n"
            "MemFree:          524288 kB\n"
            "MemAvailable:    1572864 kB\n"
            "AnonPages:       4194304 kB\n"
            "SUnreclaim:       524288 kB\n"
        )
        out = self.run_guard_once(low_soft, docker_exit=0, floor="2.0", hold="0.3", hard="1", tag="soft")
        self.assertIn("trigger=sustained", out)
        self.assertIn("killed container " + NAME, out)
        self.assertIn("meminfo:", out)
        self.assertIn("MemAvailable=1536MiB", out)
        self.assertIn("AnonPages=4096MiB", out)

        low_hard = low_soft.replace("1572864", "524288")
        out_hard = self.run_guard_once(low_hard, docker_exit=1, floor="2.0", hold="10", hard="1", tag="hard")
        self.assertIn("trigger=hard", out_hard)
        self.assertIn("docker kill exited 1", out_hard)
        self.assertIn("MemAvailable=512MiB", out_hard)

    def test_failed_kill_retries_immediately_without_five_second_sleep(self):
        low_hard = (
            "MemTotal:       125829120 kB\n"
            "MemFree:          262144 kB\n"
            "MemAvailable:     524288 kB\n"
        )
        memfile = self.tmp / "meminfo-retry"
        memfile.write_text(low_hard)
        log = self.tmp / "memguard-retry.log"
        pidfile = self.tmp / "memguard-retry.pid"
        attempts = self.tmp / "kill-attempts"
        docker_bin = self.tmp / "bin" / "docker"
        docker_bin.write_text(
            f"#!{BASH}\n"
            f"n=$(cat '{attempts}' 2>/dev/null || echo 0)\n"
            f"n=$((n + 1)); echo \"$n\" > '{attempts}'\n"
            "if (( n == 1 )); then exit 1; fi\n"
            "exit 0\n"
        )
        docker_bin.chmod(0o755)
        env = {**self.env, "MEMGUARD_MEMINFO": str(memfile)}
        t0 = time.monotonic()
        with subprocess.Popen([BASH, str(self.repo / "scripts/memguard.sh"), "run",
                               NAME, "2.0", str(log), str(pidfile), "10", "1"],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
            try:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if log.exists() and "killed container " + NAME in log.read_text():
                        break
                    time.sleep(0.05)
                elapsed = time.monotonic() - t0
            finally:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        txt = log.read_text() if log.exists() else ""
        self.assertIn("docker kill exited 1", txt)
        self.assertIn("killed container " + NAME, txt)
        self.assertLess(elapsed, 2.5, f"retry after failed kill took too long: {elapsed:.2f}s\n{txt}")


class ForegroundLifecycle(ScriptTest):
    """start.sh foreground() resists transient SSH/inspect/logs/wait failures and stops cleanly on confirmed exits."""

    def setup_foreground_harness(self):
        self.state_dir = self.tmp / "fg-state"
        self.state_dir.mkdir()
        (self.sim / "image").write_text("")
        # Stateful fake docker supporting scripted inspect/ps/wait/logs/stop behavior per host.
        fake_docker = self.tmp / "bin" / "docker"
        fake_docker.write_text(f"""#!{BASH}
h=${{SIM_HOST:-head}}; d="{self.state_dir}/$h"; mkdir -p "$d"
echo "$h docker $*" >> "{self.sim}/docker.log"
cmd=$1; shift
case "$cmd" in
  image) echo image-ident; exit 0 ;;
  rm) exit 0 ;;
  run)
    echo true > "$d/running"
    echo 0 > "$d/exit_code"
    echo aabbccddeeff001122334455
    exit 0 ;;
  inspect)
    if [[ -f "$d/inspect_fail_once" ]]; then
      rm -f "$d/inspect_fail_once"
      echo "transient inspect error" >&2
      exit 1
    fi
    if [[ -f "$d/inspect_always_fail" ]]; then
      echo "inspect failed" >&2
      exit 1
    fi
    if [[ -f "$d/missing" || ! -f "$d/running" ]]; then
      echo "Error: No such object" >&2
      exit 1
    fi
    running=$(cat "$d/running" 2>/dev/null || echo false)
    code=$(cat "$d/exit_code" 2>/dev/null || echo 0)
    if [[ "$*" == *"ExitCode"* ]]; then
      echo "$running $code"
    else
      echo "$running"
    fi
    exit 0 ;;
  ps)
    if [[ -f "$d/ps_fail" ]]; then exit 1; fi
    if [[ ! -f "$d/missing" && -f "$d/running" ]]; then
      echo "aabbccddeeff001122334455 {NAME}"
      echo "{NAME}"
    fi
    exit 0 ;;
  logs)
    echo "log-stream-started"
    if [[ -f "$d/logs_eof_once" ]]; then
      rm -f "$d/logs_eof_once"
      exit 0
    fi
    while [[ "$(cat "$d/running" 2>/dev/null || echo false)" == true ]]; do sleep 0.05; done
    exit 0 ;;
  wait)
    if [[ -f "$d/wait_fail_once" ]]; then
      rm -f "$d/wait_fail_once"
      exit 1
    fi
    while [[ "$(cat "$d/running" 2>/dev/null || echo false)" == true ]]; do sleep 0.05; done
    cat "$d/exit_code" 2>/dev/null || echo 0
    exit 0 ;;
  stop)
    echo "$h stop $*" >> "{self.state_dir}/stops.log"
    if [[ -f "$d/stop_fail_once" ]]; then
      rm -f "$d/stop_fail_once"
      echo "transient stop failure" >&2
      exit 1
    fi
    echo false > "$d/running"
    exit 0 ;;
esac
exit 0
""")
        fake_docker.chmod(0o755)
        # Keep stop.sh fast & traceable on SIGTERM.
        (self.repo / "stop.sh").write_text(f"#!/usr/bin/env bash\necho stop-sh >> '{self.state_dir}/stops.log'\nexit 0\n")
        (self.repo / "stop.sh").chmod(0o755)
        # Stub detect_links/memavail so foreground() starts immediately without host networking checks.
        with (self.repo / "scripts/nodes.sh").open("a") as f:
            f.write("\ndetect_links() { MASTER_ADDR=127.0.0.1; NODE_DEV=(d d); NODE_HCAS=(h h); NODE_GID=(0 0); LINK_HEAD_ADDR=(127.0.0.1 127.0.0.1); LINK_WORKER_ADDR=('' 127.0.0.2); }\n")

    def spawn_foreground(self, extra=None):
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = str(s.getsockname()[1])
        env = {
            **self.env,
            "PORT": free_port,
            "PREPARE": "0",
            "FOREGROUND": "1",
            "MIN_AVAIL_GIB": "0",
            "FOREGROUND_POLL_S": "0.15",
            "FOREGROUND_CONFIRM_S": "0.15",
            "FOREGROUND_WAIT_POLL_S": "0.1",
            "FOREGROUND_LOG_BACKOFF_S": "0.1",
            **(extra or {}),
        }
        return subprocess.Popen([BASH, "start.sh"], cwd=self.repo, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def wait_running(self, host="head"):
        p = self.state_dir / host / "running"
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if p.exists() and p.read_text().strip() == "true":
                return
            time.sleep(0.05)
        self.fail(f"{host} never marked running")

    def test_transient_ssh_inspect_logs_and_wait_errors_do_not_kill_pair(self):
        self.setup_foreground_harness()
        (self.state_dir / "head").mkdir(parents=True, exist_ok=True)
        (self.state_dir / "w1").mkdir(parents=True, exist_ok=True)
        # Trigger log-stream EOF and transient docker wait failure on head, plus inspect failure on worker while ps still lists it.
        (self.state_dir / "head" / "logs_eof_once").write_text("")
        (self.state_dir / "head" / "wait_fail_once").write_text("")
        (self.state_dir / "w1" / "inspect_always_fail").write_text("")
        p = self.spawn_foreground()
        try:
            self.wait_running("head")
            self.wait_running("w1")
            # Let several poll cycles pass with flaky SSH too; pair must stay up.
            time.sleep(0.45)
            self.flaky("w1")
            time.sleep(0.45)
            self.assertIsNone(p.poll(), "foreground exited prematurely on transient errors")
            self.assertFalse((self.state_dir / "stops.log").exists())
            # Now simulate rank 0 exiting with memguard exit 137 -> must propagate 137 and stop rank 1.
            (self.sim / "flaky").unlink()
            (self.state_dir / "head" / "exit_code").write_text("137\n")
            (self.state_dir / "head" / "running").write_text("false\n")
            out, err = p.communicate(timeout=8)
            self.assertEqual(p.returncode, 137, out + err)
            # Log follower reconnected after the initial EOF.
            self.assertGreaterEqual(out.count("log-stream-started"), 2, out)
            self.assertIn("w1 stop", (self.state_dir / "stops.log").read_text())
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def test_transient_local_inspect_and_stop_failures_do_not_disable_watchdog(self):
        self.setup_foreground_harness()
        (self.state_dir / "head").mkdir(parents=True, exist_ok=True)
        (self.state_dir / "head" / "inspect_fail_once").write_text("")
        (self.state_dir / "head" / "stop_fail_once").write_text("")
        p = self.spawn_foreground()
        try:
            self.wait_running("head")
            self.wait_running("w1")
            # Let a poll pass with local inspect failing once, then stop worker -> watchdog must still stop head (retrying stop once).
            time.sleep(0.35)
            (self.state_dir / "w1" / "running").write_text("false\n")
            out, err = p.communicate(timeout=8)
            self.assertEqual(p.returncode, 1, out + err)
            self.assertIn("failed to stop rank 0", out + err)
            stops = (self.state_dir / "stops.log").read_text()
            self.assertGreaterEqual(stops.count("head stop"), 2, stops)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def test_confirmed_worker_stop_stops_head_and_exits_nonzero(self):
        self.setup_foreground_harness()
        p = self.spawn_foreground()
        try:
            self.wait_running("head")
            self.wait_running("w1")
            (self.state_dir / "w1" / "running").write_text("false\n")
            out, err = p.communicate(timeout=8)
            self.assertEqual(p.returncode, 1, out + err)
            self.assertIn("confirmed stopped", out + err)
            self.assertIn("head stop", (self.state_dir / "stops.log").read_text())
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def test_confirmed_worker_missing_stops_head_and_exits_nonzero(self):
        self.setup_foreground_harness()
        p = self.spawn_foreground()
        try:
            self.wait_running("head")
            self.wait_running("w1")
            (self.state_dir / "w1" / "missing").write_text("")
            out, err = p.communicate(timeout=8)
            self.assertEqual(p.returncode, 1, out + err)
            self.assertIn("confirmed missing", out + err)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def test_sigterm_runs_stop_sh_and_exits_promptly(self):
        self.setup_foreground_harness()
        p = self.spawn_foreground()
        try:
            self.wait_running("head")
            self.wait_running("w1")
            time.sleep(0.25)
            p.send_signal(signal.SIGTERM)
            out, err = p.communicate(timeout=8)
            self.assertEqual(p.returncode, 130, out + err)
            self.assertIn("stop-sh", (self.state_dir / "stops.log").read_text())
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def test_sigterm_during_active_ssh_probe_terminates_probe_promptly(self):
        self.setup_foreground_harness()
        probe_pid_file = self.state_dir / "slow-ssh.pid"
        fake_ssh = self.tmp / "bin" / "ssh"
        fake_ssh.write_text(
            f"#!{BASH}\n"
            "while [[ \"$1\" == -o ]]; do shift 2; done\n"
            "host=$1; shift\n"
            f"if [[ \"$*\" == *State.Running* ]]; then echo $$ > '{probe_pid_file}'; exec sleep 30; fi\n"
            f"mkdir -p \"{self.sim}/home/$host\"\n"
            f"SIM_HOST=$host HOME=\"{self.sim}/home/$host\" exec {BASH} -c \"$*\"\n"
        )
        fake_ssh.chmod(0o755)
        p = self.spawn_foreground({"FOREGROUND_POLL_S": "0.1"})
        try:
            self.wait_running("head")
            self.wait_running("w1")
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not probe_pid_file.exists():
                time.sleep(0.05)
            self.assertTrue(probe_pid_file.exists(), "slow SSH probe never started")
            ssh_pid = int(probe_pid_file.read_text().strip())
            p.send_signal(signal.SIGTERM)
            out, err = p.communicate(timeout=5)
            self.assertEqual(p.returncode, 130, out + err)
            # Confirm the underlying SSH probe process itself was terminated (not orphaned).
            dead = False
            for _ in range(20):
                try:
                    os.kill(ssh_pid, 0)
                except ProcessLookupError:
                    dead = True
                    break
                time.sleep(0.05)
            self.assertTrue(dead, f"SSH probe PID {ssh_pid} survived SIGTERM")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def test_pico_ports_defaults_and_forwarding(self):
        # Default MAX_TOKENS is 262144 (prevents silent 32K thinking truncation).
        out = subprocess.check_output(
            [
                BASH,
                "-c",
                "source ./scripts/config.sh; "
                "tf=(); dsv41_engine_env tf; "
                'printf "MAX=%s\\n" "$MAX_TOKENS"; '
                'printf "%s\\n" "${tf[@]}"',
            ],
            cwd=str(self.repo),
            text=True,
        )
        self.assertIn("MAX=262144", out)
        self.assertIn("TF_DSV41_L2PF_X_MB=9\n", out)

        env2 = dict(os.environ)
        env2.update({"ROCE_EXT_VERBS": "0", "ROCE_INLINE": "512", "L2PF_SKIP_IX": "0", "L2PF_X_MB": "16"})
        out2 = subprocess.check_output(
            [
                BASH,
                "-c",
                "source ./scripts/config.sh; "
                "tf=(); dsv41_engine_env tf; "
                'printf "%s\\n" "${tf[@]}"',
            ],
            cwd=str(self.repo),
            env=env2,
            text=True,
        )
        self.assertIn("TF_TP_ROCE_EXT_VERBS=0", out2)
        self.assertIn("TF_TP_ROCE_INLINE=512", out2)
        self.assertIn("TF_DSV41_L2PF_SKIP_IX=0", out2)
        self.assertIn("TF_DSV41_L2PF_X_MB=16\n", out2)


class VisionStartupFailure(StartRestart):
    """start.sh fails fast with logs and CUDA guidance when dsv41-vision exits early."""

    def setUp(self):
        super().setUp()
        # Use a free closed port so vision_ready() fails immediately without hitting any live service.
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.closed_port = str(s.getsockname()[1])

    def mark_exited(self, host, name, log_text):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        with (d / "exited").open("a") as f:
            f.write(name + "\n")
        (d / f"logs.{name}").write_text(log_text)

    def test_head_vision_exits_early_with_cuda_error_fails_fast(self):
        import time
        self.mark_exited("head", "dsv41-vision", "Traceback:\nRuntimeError: No CUDA GPUs are available\n")
        t0 = time.monotonic()
        code, out = self.run_script(["start.sh"], {
            "PREPARE": "0", "VISION": "1", "VISION_ON_WORKER": "0",
            "VISION_PORT": self.closed_port, "VISION_WAIT": "60",
        })
        elapsed = time.monotonic() - t0
        self.assertNotEqual(code, 0, out)
        self.assertLess(elapsed, 5.0, f"expected fail-fast, took {elapsed:.1f}s: {out}")
        self.assertIn("exited early (code 1)", out)
        self.assertIn("RuntimeError: No CUDA GPUs are available", out)
        self.assertIn("nvidia-ctk", out)

    def test_worker_vision_exits_early_with_cuda_error_fails_fast(self):
        import time
        self.mark_exited("w1", "dsv41-vision", "Traceback:\nRuntimeError: No CUDA GPUs are available\n")
        t0 = time.monotonic()
        code, out = self.run_script(["start.sh"], {
            "PREPARE": "0", "VISION": "1", "VISION_ON_WORKER": "1",
            "VISION_PORT": self.closed_port, "VISION_WAIT": "60",
        })
        elapsed = time.monotonic() - t0
        self.assertNotEqual(code, 0, out)
        self.assertLess(elapsed, 15.0, f"expected fail-fast (not 60s wait), took {elapsed:.1f}s: {out}")
        self.assertIn("dsv41-vision on w1 exited early (code 1)", out)
        self.assertIn("RuntimeError: No CUDA GPUs are available", out)
        self.assertIn("nvidia-ctk", out)

    def test_running_vision_timeout_prints_logs(self):
        d = self.sim / "hosts" / "head"
        d.mkdir(parents=True, exist_ok=True)
        (d / "logs.dsv41-vision").write_text("loading vision weights...\n")
        code, out = self.run_script(["start.sh"], {
            "PREPARE": "0", "VISION": "1", "VISION_ON_WORKER": "0",
            "VISION_PORT": self.closed_port, "VISION_WAIT": "1",
        })
        self.assertNotEqual(code, 0, out)
        self.assertIn("vision sidecar failed health check", out)
        self.assertIn("loading vision weights...", out)


class ToolGrammarAndSampling(StartRestart):
    """TOOL_GRAMMAR and TEMPERATURE/TOP_P/TOP_K/MIN_P forward cleanly and fail fast on invalid values."""

    def test_defaults_keep_tool_grammar_off_and_omit_sampling_flags(self):
        code, out = self.run_script(["start.sh"], {"PREPARE": "0", "DRY_RUN": "1", "VISION": "0"})
        self.assertEqual(code, 0, out)
        self.assertIn("TENSORFOLD_TOOL_GRAMMAR=0", out)
        self.assertIn("TENSORFOLD_TOOL_NONE_GRAMMAR=0", out)
        self.assertIn("TENSORFOLD_TOOL_NAME_ALIAS=0", out)
        for flag in ("--temperature", "--top-p", "--top-k", "--min-p"):
            self.assertNotIn(flag, out)

    def test_tool_grammar_precedence_and_sampling_flags(self):
        code, out = self.run_script(["start.sh"], {
            "PREPARE": "0", "DRY_RUN": "1", "VISION": "0",
            "TENSORFOLD_TOOL_GRAMMAR": "1",
            "TENSORFOLD_TOOL_NAME_ALIAS": "1",
            "TEMPERATURE": "0.6", "TOP_P": "0.95", "TOP_K": "20", "MIN_P": "0.05",
        })
        self.assertEqual(code, 0, out)
        self.assertIn("TENSORFOLD_TOOL_GRAMMAR=1", out)
        self.assertIn("TENSORFOLD_TOOL_NAME_ALIAS=1", out)
        self.assertIn("--temperature 0.6", out)
        self.assertIn("--top-p 0.95", out)
        self.assertIn("--top-k 20", out)
        self.assertIn("--min-p 0.05", out)

        code2, out2 = self.run_script(["start.sh"], {
            "PREPARE": "0", "DRY_RUN": "1", "VISION": "0",
            "TENSORFOLD_TOOL_GRAMMAR": "1", "TOOL_GRAMMAR": "0",
            "TENSORFOLD_TOOL_NAME_ALIAS": "1", "TOOL_NAME_ALIAS": "0",
        })
        self.assertEqual(code2, 0, out2)
        self.assertIn("TENSORFOLD_TOOL_GRAMMAR=0", out2)
        self.assertIn("TENSORFOLD_TOOL_NAME_ALIAS=0", out2)

    def test_tool_none_grammar_precedence(self):
        code, out = self.run_script(["start.sh"], {
            "PREPARE": "0", "DRY_RUN": "1", "VISION": "0",
            "TF_DSV41_TOOL_NONE_GRAMMAR": "1",
        })
        self.assertEqual(code, 0, out)
        self.assertIn("TENSORFOLD_TOOL_NONE_GRAMMAR=1", out)

        code2, out2 = self.run_script(["start.sh"], {
            "PREPARE": "0", "DRY_RUN": "1", "VISION": "0",
            "TF_DSV41_TOOL_NONE_GRAMMAR": "1", "TENSORFOLD_TOOL_NONE_GRAMMAR": "0",
        })
        self.assertEqual(code2, 0, out2)
        self.assertIn("TENSORFOLD_TOOL_NONE_GRAMMAR=0", out2)

        code3, out3 = self.run_script(["start.sh"], {
            "PREPARE": "0", "DRY_RUN": "1", "VISION": "0",
            "TENSORFOLD_TOOL_NONE_GRAMMAR": "0", "TOOL_NONE_GRAMMAR": "1",
        })
        self.assertEqual(code3, 0, out3)
        self.assertIn("TENSORFOLD_TOOL_NONE_GRAMMAR=1", out3)

    def test_invalid_tool_grammar_or_sampling_stops_nothing(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        for extra, msg in [
            ({"TOOL_GRAMMAR": "2"}, "TOOL_GRAMMAR must be 0 or 1"),
            ({"TOOL_NONE_GRAMMAR": "2"}, "TOOL_NONE_GRAMMAR must be 0 or 1"),
            ({"TOOL_NAME_ALIAS": "2"}, "TOOL_NAME_ALIAS must be 0 or 1"),
            ({"TEMPERATURE": "-0.1"}, "TEMPERATURE must be"),
            ({"TEMPERATURE": "abc"}, "TEMPERATURE must be"),
            ({"TOP_P": "0"}, "TOP_P must be"),
            ({"TOP_P": "0.0"}, "TOP_P must be"),
            ({"TOP_P": "1.5"}, "TOP_P must be"),
            ({"TOP_K": "-1"}, "TOP_K must be"),
            ({"TOP_K": "1.5"}, "TOP_K must be"),
            ({"MIN_P": "1.2"}, "MIN_P must be"),
            ({"MIN_P": "-0.1"}, "MIN_P must be"),
        ]:
            with self.subTest(extra=extra):
                code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", **extra})
                self.assertNotEqual(code, 0, out)
                self.assertIn(msg, out)
                self.assertEqual(self.left("head"), [NAME], out)
                self.assertEqual(self.left("w1"), [NAME], out)

class SessionDiskToggle(StartRestart):
    """SESSION_DISK=0 keeps sessions RAM-only without setting TF_DSV41_SESSION_DISK or mounting /sessions."""

    def test_default_enables_session_disk_env_and_mounts(self):
        code, out = self.run_script(["start.sh"], {"PREPARE": "0", "DRY_RUN": "1", "VISION": "0"})
        self.assertEqual(code, 0, out)
        self.assertIn("TF_DSV41_SESSION_DISK=/sessions", out)
        self.assertIn("TF_DSV41_SESSION_DISK_GIB=64", out)
        self.assertIn("TF_DSV41_SESSION_DISK_MIN=1024", out)
        self.assertIn(":/sessions", out)

    def test_zero_omits_session_disk_env_and_mounts_on_both_ranks(self):
        code, out = self.run_script(["start.sh"], {"PREPARE": "0", "DRY_RUN": "1", "VISION": "0", "SESSION_DISK": "0"})
        self.assertEqual(code, 0, out)
        self.assertIn("TF_DSV41_SESSIONS=1", out)
        self.assertIn("TF_DSV41_SESSION_RAM_MIB=256", out)
        self.assertNotIn("TF_DSV41_SESSION_DISK", out)
        self.assertNotIn(":/sessions", out)
        self.assertFalse((self.home / ".cache/dsv41-tensorfold/sessions-model").exists())

    def test_invalid_session_disk_fails_before_stopping_containers(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "SESSION_DISK": "maybe"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("SESSION_DISK must be 0 or 1", out)
        self.assertEqual(self.left("head"), [NAME], out)
        self.assertEqual(self.left("w1"), [NAME], out)

class PreparedKeep(StartRestart):
    """PREPARED_KEEP deletes the prepared weights an older engine left, never the set a rank has loaded."""
    KEYS = ["%064x" % i for i in range(1, 5)]  # oldest first

    def setUp(self):
        super().setUp()
        self.dirs = {"head": self.home / ".cache/dsv41-tensorfold/prepared-model",
                     "w1": self.sim / "home/w1/.cache/dsv41-tensorfold/prepared-model"}
        for i, (host, root) in enumerate(self.dirs.items()):
            for age, name in enumerate(self.KEYS):
                d = root / name / f"rank{i}"
                d.mkdir(parents=True)
                (d / "L0.bin").write_text("x")
                for f in (d / "L0.bin", d, d.parent):
                    os.utime(f, (1000 + age, 1000 + age))
            self.loaded(host, self.KEYS[3])

    def loaded(self, host, key):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        rank = list(self.dirs).index(host)
        (d / f"logs.{NAME}").write_text(f"info: dsv41 load: weights 1 ms; prepared /prepared/{key}/rank{rank}: 44 read\n" if key else "nothing\n")

    def folders(self, host):
        return sorted(p.name for p in self.dirs[host].iterdir())

    def start(self, **extra):
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", **extra})
        self.assertEqual(code, 0, out)
        self.assertIn("is now LIVE", out)
        return out

    def test_default_only_reports(self):
        out = self.start()
        self.assertEqual(out.count("4 sets, one is in use"), 2, out)
        for host in self.dirs:
            self.assertEqual(self.folders(host), self.KEYS)

    def test_one_keeps_only_the_set_in_use_on_both_sparks(self):
        out = self.start(PREPARED_KEEP="1")
        for host in self.dirs:
            self.assertEqual(self.folders(host), self.KEYS[3:], out)
        self.assertIn(f"Prepared weights on w1: removed {self.KEYS[0]}", out)

    def test_an_old_set_in_use_survives_and_the_ranks_may_differ(self):
        self.loaded("head", self.KEYS[0])   # back on an older engine: the oldest folder is the live one
        out = self.start(PREPARED_KEEP="2")
        self.assertEqual(self.folders("head"), [self.KEYS[0], self.KEYS[3]], out)
        self.assertEqual(self.folders("w1"), self.KEYS[2:], out)

    def test_unknown_set_in_use_deletes_nothing(self):
        self.loaded("head", None)
        self.loaded("w1", "f" * 64)   # named in the log, but not in the folder
        out = self.start(PREPARED_KEEP="1")
        for host in self.dirs:
            self.assertEqual(self.folders(host), self.KEYS, out)
        self.assertIn("does not name its prepared weights", out)
        self.assertIn("nothing deleted", out)

    def test_foreign_entries_and_prepared_only_are_left_alone(self):
        root = self.dirs["head"]
        (root / "notes").mkdir()
        (root / ("a" * 64)).mkdir()
        (root / ("a" * 64) / "mine.txt").write_text("not a rank folder")
        (root / ("b" * 64)).symlink_to(self.home)
        self.start(PREPARED_KEEP="1", PREPARED_ONLY="1")
        self.assertEqual(self.folders("w1"), self.KEYS)
        out = self.start(PREPARED_KEEP="1")
        self.assertEqual(self.folders("head"), [self.KEYS[3], "a" * 64, "b" * 64, "notes"], out)
        self.assertTrue((self.home / "model").is_dir())

    def test_bad_values_stop_before_the_live_pair(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        for bad in ("0", "-1", "none"):
            code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "PREPARED_KEEP": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("PREPARED_KEEP must be", out)
        self.assertEqual(self.left("head"), [NAME])


class PreparedOnlyKnobs(StartRestart):
    """PREPARED_ONLY and PREPARED_KEY forwarding, validation, and model_fingerprint fallback (#264)."""

    def env_map(self, extra=None):
        code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
        self.assertEqual(code, 0, out)
        return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)

    def test_default_keeps_prepared_write_and_omits_prepared_only(self):
        m = self.env_map()
        self.assertEqual(m.get("TF_DSV41_PREPARED"), "/prepared")
        self.assertEqual(m.get("TF_DSV41_PREPARED_WRITE"), "1")
        self.assertNotIn("TF_DSV41_PREPARED_ONLY", m)
        self.assertNotIn("TF_DSV41_PREPARED_KEY", m)

    def test_prepared_only_and_key_forward_and_omit_write(self):
        key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        m = self.env_map({"PREPARED_ONLY": "1", "PREPARED_KEY": key})
        self.assertEqual(m.get("TF_DSV41_PREPARED"), "/prepared")
        self.assertEqual(m.get("TF_DSV41_PREPARED_ONLY"), "1")
        self.assertEqual(m.get("TF_DSV41_PREPARED_KEY"), key)
        self.assertNotIn("TF_DSV41_PREPARED_WRITE", m)

    def test_validation_rejects_bad_prepared_only_and_key(self):
        for bad in ("2", "yes", "true", "-1"):
            code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "PREPARED_ONLY": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("PREPARED_ONLY must be 0 or 1", out)
        for bad in ("short", "g" * 64, "0" * 63):
            code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "PREPARED_ONLY": "1", "PREPARED_KEY": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("PREPARED_KEY must be a 64-character hex digest", out)

    def test_model_fingerprint_works_without_index_when_prepared_only(self):
        mdir = self.sim / "model_only_cfg"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "config.json").write_text('{"model_type":"deepseek_v41"}')
        code0, out0 = self.bash("model_fingerprint", {"MODEL_DIR": str(mdir), "PREPARED_ONLY": "0"})
        self.assertEqual(code0, 0, out0)
        self.assertEqual(out0.strip(), "missing")
        code1, out1 = self.bash("model_fingerprint", {"MODEL_DIR": str(mdir), "PREPARED_ONLY": "1"})
        self.assertEqual(code1, 0, out1)
        self.assertRegex(out1.strip(), r"^[0-9a-f]{16}$")

    def test_start_mounts_persistent_digest_cache_on_both_ranks(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        # Both rank 1 (worker) and rank 0 (head) must mount a persistent host dir at
        # /root/.cache/tensorfold/file-digests so 0119's digest index survives container removal.
        self.assertEqual(out.count("/file-digests:/root/.cache/tensorfold/file-digests"), 2, out)
        self.assertIn("$HOME/.cache/dsv41-tensorfold/cache-model/file-digests:/root/.cache/tensorfold/file-digests", out)
        self.assertIn("$HOME/.cache/dsv41-tensorfold/cache-model/file-digests &&", out)
        self.assertTrue((Path(self.env["HOME"]) / ".cache" / "dsv41-tensorfold" / "cache-model" / "file-digests").is_dir())

    def test_session_disk_floor_and_prefill_owe_alone_env_forwarding_and_validation(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "SESSION_DISK_FLOOR_GIB": "12.5", "PREFILL_OWE_ALONE": "0"})
        self.assertEqual(code, 0, out)
        self.assertIn("TF_DSV41_SESSION_DISK_FLOOR_GIB=12.5", out)
        self.assertIn("TF_DSV41_PREFILL_OWE_ALONE=0", out)
        for bad in ("-1", "abc", "17179869184"):   # the last: past the engine's own limit, which stops it at boot
            c, o = self.run_script(["start.sh"], {"DRY_RUN": "1", "SESSION_DISK_FLOOR_GIB": bad})
            self.assertNotEqual(c, 0, o)
            self.assertIn("SESSION_DISK_FLOOR_GIB must be a", o)
        c, o = self.run_script(["start.sh"], {"DRY_RUN": "1", "PREFILL_OWE_ALONE": "2"})
        self.assertNotEqual(c, 0, o)
        self.assertIn("PREFILL_OWE_ALONE must be 0 or 1", o)

    def test_session_async_env_forwarding_and_validation(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertNotIn("TF_DSV41_SESSION_ASYNC", out)   # unset: the engine's own default
        for value in ("0", "1"):
            code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "SESSION_ASYNC": value})
            self.assertEqual(code, 0, out)
            self.assertEqual(out.count(f"TF_DSV41_SESSION_ASYNC={value}"), 2, out)   # both ranks alike
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "SESSION_ASYNC": "2"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("SESSION_ASYNC must be 0 or 1", out)


class LoopGuardKnobs(StartRestart):
    def test_default_omits_loop_guard_flags(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertNotIn("--loop-guard", out)

    def test_loop_guard_and_stop_forward(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "LOOP_GUARD": "1"})
        self.assertEqual(code, 0, out)
        self.assertIn("--loop-guard", out)
        self.assertNotIn("--loop-guard-stop", out)

        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "LOOP_GUARD": "1", "LOOP_GUARD_STOP": "1"})
        self.assertEqual(code, 0, out)
        self.assertIn("--loop-guard --loop-guard-stop", out)

    def test_loop_guard_stop_requires_loop_guard_and_validates(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "LOOP_GUARD": "0", "LOOP_GUARD_STOP": "1"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("LOOP_GUARD_STOP=1 requires LOOP_GUARD=1", out)

        for bad in ("2", "yes"):
            code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "LOOP_GUARD": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("LOOP_GUARD must be 0 or 1", out)

            code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "LOOP_GUARD": "1", "LOOP_GUARD_STOP": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("LOOP_GUARD_STOP must be 0 or 1", out)
class SessionCacheDisk(StartRestart):
    """start.sh keeps the newest session folders on each Spark and deletes older ones, while no rank runs."""
    GIB = 1048576  # KiB
    IDS = ["%016x" % i for i in range(1, 6)]  # oldest first

    def setUp(self):
        super().setUp()
        self.free(500)
        df = self.tmp / "bin" / "df"   # each folder in df_gib counts against the fake disk, as real ones do
        df.write_text(f"""#!{BASH}
[[ ! -e "$SIM/df_broken" ]] || ! grep -q session_cache_trim "/proc/$PPID/cmdline" || exit 1
free=$(cat "$SIM/df_gib"); per=$(cat "$SIM/df_folder_gib" 2>/dev/null || echo 0); n=0
for d in "${{!#}}"/*/; do [[ ! -d "$d" ]] || n=$((n + 1)); done
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "disk 1 1 $(( (free - n * per) * 1048576 )) 1% /"
""")
        df.chmod(0o755)
        self.dirs = {"head": self.home / ".cache/dsv41-tensorfold/sessions-model",
                     "w1": self.sim / "home/w1/.cache/dsv41-tensorfold/sessions-model"}

    def free(self, gib, folder=0):
        (self.sim / "df_gib").write_text(str(gib))
        (self.sim / "df_folder_gib").write_text(str(folder))

    def fill(self, names, rank=None):
        for i, (host, root) in enumerate(self.dirs.items()):
            for age, name in enumerate(names):
                d = root / name / f"rank{i}"
                d.mkdir(parents=True)
                (d / "a.kv").write_text("x")
                for f in (d / "a.kv", d, d.parent):
                    os.utime(f, (1000 + age, 1000 + age))

    def folders(self, host):
        return sorted(p.name for p in self.dirs[host].iterdir())

    def start(self, extra=None, mode="restart"):
        return self.run_script(["start.sh", mode], {"PREPARE": "0", **(extra or {})})

    def test_keeps_the_two_newest_on_both_sparks(self):
        self.fill(self.IDS)
        code, out = self.start()
        self.assertEqual(code, 0, out)
        for host in self.dirs:
            self.assertEqual(self.folders(host), self.IDS[-2:], out)
        self.assertIn(f"Session cache on w1: removed {self.IDS[0]}", out)
        self.assertEqual(sorted(self.launched()), ["head", "w1"], out)

    def test_nothing_to_do_starts_no_container(self):
        self.fill(self.IDS[:2])
        code, out = self.start()
        self.assertEqual(code, 0, out)
        self.assertNotIn("session_cache_trim", (self.sim / "docker.log").read_text())
        self.assertEqual(self.folders("head"), self.IDS[:2])

    def test_short_disk_deletes_more_but_never_the_newest(self):
        # 64 + 8 GiB wanted. 200 GiB without folders of 82 each: two leave 36, one leaves 118
        self.fill(self.IDS[:2])
        self.free(200, 82)
        code, out = self.start()
        self.assertEqual(code, 0, out)
        for host in self.dirs:
            self.assertEqual(self.folders(host), self.IDS[1:2], out)
        self.assertNotIn("free some disk", out)

    def test_full_disk_warns_and_still_starts(self):
        self.fill(self.IDS[:2])
        self.free(90, 30)   # one folder left still leaves only 60 of the 72 GiB wanted
        code, out = self.start()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.folders("head"), self.IDS[1:2], out)
        self.assertEqual(out.count("free some disk or lower SESSION_DISK_GIB"), 2, out)

    def test_unreadable_free_space_deletes_nothing_for_space(self):
        # df answers the first look (short disk), then fails inside the cleanup
        self.fill(self.IDS[:2])
        self.free(200, 82)
        (self.sim / "df_broken").touch()
        code, out = self.start()
        self.assertEqual(code, 0, out)
        for host in self.dirs:
            self.assertEqual(self.folders(host), self.IDS[:2], out)
        self.assertEqual(out.count("cannot read the free space"), 2, out)
        self.assertIn("only 36 GiB free", out)   # the last reading that worked, not 0
        self.assertNotIn("syntax error", out)

    def test_all_keeps_everything(self):
        self.fill(self.IDS)
        code, out = self.start({"SESSION_DISK_KEEP": "all"})
        self.assertEqual(code, 0, out)
        self.assertEqual(self.folders("w1"), self.IDS)

    def test_session_disk_disabled_skips_cleanup(self):
        self.fill(self.IDS)
        code, out = self.start({"SESSION_DISK": "0"})
        self.assertEqual(code, 0, out)
        self.assertNotIn("session_cache_trim", (self.sim / "docker.log").read_text())
        self.assertEqual(self.folders("head"), self.IDS)
        self.assertEqual(self.folders("w1"), self.IDS)

    def test_foreign_entries_are_left_alone(self):
        self.fill(self.IDS[:3])
        root = self.dirs["head"]
        (root / "notes").mkdir()
        (root / "00000000000000aa").mkdir()
        (root / "00000000000000aa" / "mine.txt").write_text("not a rank folder")
        (root / "00000000000000bb").symlink_to(self.home)
        code, out = self.start({"SESSION_DISK_KEEP": "1"})
        self.assertEqual(code, 0, out)
        self.assertEqual(self.folders("head"), [self.IDS[2], "0" * 14 + "aa", "0" * 14 + "bb", "notes"], out)
        self.assertTrue((self.home / "model").is_dir())

    def test_dry_run_and_running_server_delete_nothing(self):
        self.fill(self.IDS)
        code, out = self.start({"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertEqual(self.folders("head"), self.IDS)
        self.stuck("w1")
        for h in self.dirs:
            self.containers(h, NAME)
        code, out = self.start()
        self.assertNotEqual(code, 0, out)
        self.assertEqual(self.folders("w1"), self.IDS)

    def test_settings(self):
        for var, bad in [("SESSION_DISK_KEEP", "0"), ("SESSION_DISK_KEEP", "two"), ("SESSION_DISK_GIB", "80G")]:
            with self.subTest(var=var, bad=bad):
                self.containers("head", NAME)
                code, out = self.start({var: bad})
                self.assertNotEqual(code, 0, out)
                self.assertIn(var, out)
                self.assertEqual(self.left("head"), [NAME])
class EngramX8Knobs(StartRestart):
    def test_opt_in_reaches_both_ranks(self):
        key = "TF_DSV41_ENGRAM_X8"
        for env, value in [({}, None), ({key: "1"}, "1"), ({"ENGRAM_X8": "1"}, "1"),
                           ({key: "1", "ENGRAM_X8": "0"}, "0")]:
            with self.subTest(env=env):
                code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", **env})
                self.assertEqual(code, 0, out)
                self.assertEqual(out.count(key + "="), 0 if value is None else 2, out)
                if value is not None:
                    self.assertEqual(out.count(f"{key}={value}"), 2, out)
    def test_bad_values_stop_before_the_running_pair_does(self):
        for env, said in [({"ENGRAM_X8": "2"}, "ENGRAM_X8 must be 0 or 1, not 2"), ({"TF_DSV41_ENGRAM_X8": "yes"}, "ENGRAM_X8 must be 0 or 1, not yes"),
                          ({"ENGRAM_X8": "1", "ENGRAM_WKV_FP8": "1"}, "set only one of them"), ({"TF_DSV41_ENGRAM_X8": "1", "TF_DSV41_ENGRAM_WKV_FP8": "1"}, "set only one of them")]:
            with self.subTest(env=env):
                code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", **env})
                self.assertIn(said, out)
                self.assertNotIn("TF_DSV41_ENGRAM_X8=", out)
        for env in ({"ENGRAM_WKV_FP8": "1"}, {"ENGRAM_X8": "0", "ENGRAM_WKV_FP8": "1"}, {"ENGRAM_X8": "1", "ENGRAM_WKV_FP8": "0"}):
            with self.subTest(env=env):
                code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", **env})
                self.assertEqual(code, 0, out)


class SharedBf16PlanKnob(StartRestart):
    def test_default_omits_shared_bf16_plan(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertNotIn("TF_DSV41_PLAIN_BF16_SHARED_PLAN", out)

    def test_shared_bf16_plan_forwards_and_validates(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "SHARED_BF16_PLAN": "1"})
        self.assertEqual(code, 0, out)
        self.assertIn("TF_DSV41_PLAIN_BF16_SHARED_PLAN=1", out)

        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "TF_DSV41_PLAIN_BF16_SHARED_PLAN": "1"})
        self.assertEqual(code, 0, out)
        self.assertIn("TF_DSV41_PLAIN_BF16_SHARED_PLAN=1", out)

        for bad in ("2", "yes"):
            code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "SHARED_BF16_PLAN": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("SHARED_BF16_PLAN must be 0 or 1", out)
            code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", "TF_DSV41_PLAIN_BF16_SHARED_PLAN": bad})
            self.assertNotEqual(code, 0, out)
            self.assertIn("SHARED_BF16_PLAN must be 0 or 1", out)


class WarmindKnobs(StartRestart):
    """ROCE_WFE, ROCE_WFE_SPIN, KV_FP4, and DROP_CACHES forward and validate cleanly."""

    def test_defaults_omit_opt_in_knobs(self):
        code, out = self.run_script(["start.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertNotIn("TF_TP_ROCE_WFE=", out)
        self.assertNotIn("TF_TP_ROCE_WFE_SPIN=", out)
        self.assertNotIn("TF_DSV41_KV_FP4=", out)

    def test_opt_in_knobs_forward_to_both_ranks(self):
        code, out = self.run_script(["start.sh"], {
            "DRY_RUN": "1",
            "ROCE_WFE": "1",
            "ROCE_WFE_SPIN": "4096",
            "KV_FP4": "1",
            "DROP_CACHES": "0",
        })
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("TF_TP_ROCE_WFE=1"), 2, out)
        self.assertEqual(out.count("TF_TP_ROCE_WFE_SPIN=4096"), 2, out)
        self.assertEqual(out.count("TF_DSV41_KV_FP4=1"), 2, out)

    def test_invalid_values_fail_before_launch(self):
        for env, expected in (
            ({"ROCE_WFE": "2"}, "ROCE_WFE must be 0 or 1"),
            ({"TF_TP_ROCE_WFE": "yes"}, "ROCE_WFE must be 0 or 1"),
            ({"ROCE_WFE_SPIN": "-5"}, "ROCE_WFE_SPIN must be a non-negative integer"),
            ({"KV_FP4": "yes"}, "KV_FP4 must be 0 or 1"),
            ({"TF_DSV41_KV_FP4": "2"}, "KV_FP4 must be 0 or 1"),
            ({"DROP_CACHES": "always"}, "DROP_CACHES must be auto, 0, or 1"),
        ):
            with self.subTest(env=env):
                code, out = self.run_script(["start.sh"], {"DRY_RUN": "1", **env})
                self.assertNotEqual(code, 0, out)
                self.assertIn(expected, out)

    def test_engram_async_and_kv_pool_estimator(self):
        code, out = self.run_script(["start.sh"], {
            "DRY_RUN": "1",
            "ENGRAM_ASYNC": "1",
            "ENGRAM_IO_LANES": "2",
            "ENGRAM_IO_DEPTH": "1024",
            "ENGRAM_TRACE": "1",
            "KV_FP4": "1",
            "POOL_TOKENS": "2359296",
        })
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("TF_DSV41_ENGRAM_ASYNC=1"), 2, out)
        self.assertEqual(out.count("TF_DSV41_ENGRAM_IO_LANES=2"), 2, out)
        self.assertEqual(out.count("TF_DSV41_ENGRAM_IO_DEPTH=1024"), 2, out)
        self.assertEqual(out.count("TF_DSV41_ENGRAM_TRACE=1"), 2, out)
        self.assertIn("fp4, ~2.83 GiB/rank", out)

        code_w, out_w = self.run_script(["start.sh"], {
            "DRY_RUN": "1",
            "KV_FP4": "1",
            "POOL_TOKENS": "3145728",
        })
        self.assertEqual(code_w, 0, out_w)
        self.assertIn("may leave <5.0 GiB", out_w)

        for env, expected in (
            ({"ENGRAM_ASYNC": "2"}, "ENGRAM_ASYNC must be 0 or 1"),
            ({"ENGRAM_IO_LANES": "9"}, "ENGRAM_IO_LANES must be 1 to 8"),
            ({"ENGRAM_IO_DEPTH": "300"}, "ENGRAM_IO_DEPTH must be"),
        ):
            with self.subTest(env=env):
                c2, o2 = self.run_script(["start.sh"], {"DRY_RUN": "1", **env})
                self.assertNotEqual(c2, 0, o2)
                self.assertIn(expected, o2)


class BusKnobs(StartRestart):
    """BUS_PIECES and BUS_LEAD_US forward their TF_DSV41_ settings to both containers when set; unset sends nothing; a wrong value stops the start."""

    def test_unset_set_wrong_and_both_containers(self):
        run = {"PREPARE": "0", "DRY_RUN": "1", "VISION": "0"}
        for name, on, bad_values in [
            ("BUS_PIECES", "4", ("65", "-1", "on", "4 ")),
            ("BUS_LEAD_US", "18", ("64", "-1", "1.5")),
        ]:
            engine = f"TF_DSV41_{name}"
            for extra, want in [
                ({}, []),
                ({name: ""}, []),
                ({name: on}, [f"{engine}={on}"]),
                ({engine: on}, [f"{engine}={on}"]),
                ({engine: on, name: "0"}, [f"{engine}=0"]),
            ]:
                with self.subTest(extra=extra):
                    code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
                    self.assertEqual(code, 0, out)
                    self.assertEqual([x for x in out.splitlines() if x.startswith(engine + "=")], want)
            code, out = self.run_script(["start.sh"], {**run, name: on})
            self.assertEqual(code, 0, out)
            self.assertEqual(out.count(f"{engine}={on}"), 2, out)
            for bad in bad_values:
                with self.subTest(name=name, bad=bad):
                    code, out = self.run_script(["start.sh"], {**run, name: bad})
                    self.assertNotEqual(code, 0, out)
                    self.assertIn(f"{name} must be", out)


if __name__ == "__main__":
    unittest.main()
