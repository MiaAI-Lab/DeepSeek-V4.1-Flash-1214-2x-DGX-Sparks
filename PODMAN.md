# Podman instead of Docker

The recipe runs under either runtime. Docker stays the default; `CONTAINER_RT=podman` sends every call through podman:
the image build, the two rank containers, the vision sidecar, log handling, the memory guard and the publishing helper.
This recipe uses local weights and packed Engram shards on both Sparks; it does not use NFS.

Tested with podman 6.2.1 (rootless, Ubuntu 24.04), installed from the `sejug/podman` PPA
(`podman 6.2.1-1ppa1~noble1`, `containers-common 1.0.0+common0.70.0~noble1`). Podman 6.1.2 works too;
older 4.x releases lack log rotation and the `--userns=keep-id` helper behavior described below.

## Settings

Put these in `scripts/local.sh` (or export them):

```sh
CONTAINER_RT=podman
CONTAINER_RT_SUDO=0                 # rootless podman as the login user; 1 = sudo -n podman
# RANK_MEMORY_GIB=112               # optional --memory and --memory-swap cap on both ranks
```

- `CONTAINER_RT=docker` (default) is unchanged behaviour.
- `CONTAINER_RT=podman`, `CONTAINER_RT_SUDO=0` runs rootless podman as the login user. This is what the pair needs
  here: weights, Engram shards, assets, sessions and cache are local on each Spark.
- `CONTAINER_RT=podman`, `CONTAINER_RT_SUDO=1` runs rootful podman through passwordless `sudo -n`.

## Differences

1. **Builds need the host network.** Podman's build container has its own network namespace. On a Spark the host
   resolves names through systemd-resolved's `127.0.0.53` stub, which that namespace cannot reach, so the Dockerfile's
   first download fails with a name-resolution error. `scripts/runtime.sh` adds `--network host` to `podman build`
   (`rt_build_net`). Docker's build already uses the host's network.
2. **Image archives use the docker format.** `prepare.sh` copies the image to the worker with `save | load`. Podman's
   default archive is an OCI archive; `rt_save` writes `--format docker-archive` so the stream also loads on a pair
   that is still half on Docker during a migration.
3. **No `--shm-size` with `--ipc=host`.** The ranks use `--ipc=host`; podman refuses the combination, so do not add it.
4. **GPU passthrough uses CDI.** Podman 4.9+ needs the NVIDIA CDI spec (`/etc/cdi/nvidia.yaml`). Verify with:
   `podman run --rm --gpus all nvcr.io/nvidia/pytorch:26.07-py3 nvidia-smi -L`. If the spec is missing:
   `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
5. **No-swap cap.** Set `RANK_MEMORY_GIB` to pass `--memory=<N>g --memory-swap=<N>g` to both ranks. Inside the
   container `/sys/fs/cgroup/memory.swap.max` reads `0`. Rootless podman needs cgroup v2 delegation (the default on
   Ubuntu 24.04).
6. **Logs.** `--log-driver json-file` with `--log-opt max-size` / `max-file` works under podman 6; older 4.x podman
   uses `k8s-file` and does not rotate by size, so leave `LOG_MAX_SIZE` empty there.
7. **Vision sidecar.** The `dsv41-vision` container is started with `--memory=6g`; with `VISION_ON_WORKER=1` it runs
   on the worker over the CX7 address.
8. **Helper containers write as the calling user.** Rootless podman maps container root to the login user, so a bare
   `--user <uid>:<gid>` lands on a subuid and cannot write a bind mount owned by that user. `rt_user_args` in
   `scripts/runtime.sh` adds `--userns=keep-id` with `--user` for podman, so the Engram pack, token map, rope tables
   and Triton assets stay owned by the user running `prepare.sh` and `generate_assets.sh`.
9. **Rootless no-swap cap and linger.** The rank containers run in the user session, so the user needs
   `loginctl enable-linger` on both Sparks or the worker ranks die when the SSH session ends. `RANK_MEMORY_GIB` is the
   no-swap guarantee: equal `--memory` and `--memory-swap` sets `memory.swap.max` to `0` in the container cgroup.

## Moving a pair from Docker to Podman

Podman keeps its own image store, so the image has to be copied once per Spark:

```sh
# on the head, from the Docker store into podman's store
docker save tensorfold-dsv41:dsv41-mul1-tp2-<hash> | podman load

# then let the recipe do the worker: it compares image identities and copies when they differ
CONTAINER_RT=podman ./scripts/prepare.sh
```

With the settings in `local.sh`, plain `./stop.sh` and `./start.sh` use podman. The old Docker container and image
can stay until the podman run has been through a restart; `docker ps` should be empty when the podman ranks are up.

## Checking it

```sh
podman ps --format '{{.Names}} {{.Status}}'     # dsv41-1017-exl3-tf, dsv41-vision, both Sparks
podman inspect -f '{{.State.Running}}' dsv41-1017-exl3-tf
podman image inspect -f '{{index .Config.Labels "tf.hash"}}' tensorfold-dsv41:dsv41-mul1-tp2-<hash>
curl -s localhost:8888/v1/models
```

`DRY_RUN=1 ./start.sh` prints the exact podman command lines for both ranks before anything is started.

## What is not covered

- `scripts/publish-image.sh` pushes with `podman login --authfile` / `podman push`; the registry side is the same.
- The optional systemd unit runs `./start.sh`, which reads the settings. Put `CONTAINER_RT`/`CONTAINER_RT_SUDO` in
  `scripts/local.sh`, not in the unit, so the manual commands and the service agree.
- `scripts/hang-capture.sh` and `scripts/fleet-doctor.py` follow `CONTAINER_RT`. `tools/gpu_validate.sh` is a
  validation harness and still calls `docker`; it is not part of the serving path.
