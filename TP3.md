# DeepSeek-V4.1-Flash-1214 EXL3 2.9bpw — TP3 sobre 3 DGX Spark (EXPERIMENTAL, funcionando)

Estado: **LIVE 2026-12-15/16**, API OpenAI en `http://192.168.10.15:8888/v1`, modelo `DeepSeek-V4.1-Flash-1214`.
Tests: `python3 -I tp3/tests/test_tp3.py` → 11/11 PASS (chat, thinking, streaming, tools, JSON, needle 42k/168k, concurrencia).

## Topología
| rank | nodo | fabric (rail0 / rail1) | heads (o_groups) |
|---|---|---|---|
| 0 (API :8888) | cbb8 `192.168.10.15` | 192.168.100.10 / .100.2 | 24 (3) |
| 1 | 557e `admin@192.168.100.11` | .100.11 / .100.20 | 24 (3) |
| 2 | dgx-spark-02 `spark-2b26@192.168.100.12` | .100.12 / .100.21 | 16 (2) |

Switch MikroTik CRS804-4DDQ, RoCEv2 GID 3, MTU 9000, dual-rail `rocep1s0f1,roceP2p1s0f1`.
NCCL 2.30.7 (`NCCL_IB_QPS_PER_CONNECTION=1` es OBLIGATORIO por spark-02 con driver 580).
~67 GiB de pesos por rank; ~32 GB libres por nodo en serving.

## Qué cambia respecto a la receta TP2 (upstream MiaAI-Lab 1214 2x)
1. **Motor**: `zig/patches-upstream/0075-dsv41-tp3-serving-admission.patch` — `block_admission.serving` /
   `nativePrefill` aceptan world=3 por grupos de salida enteros (64 heads en 8 grupos → 24/24/16; prefill
   no uniforme sobre el core padded de 32 heads). Upstream lo rechazaba ("no exchanges yet").
2. `scripts/config.sh`: `TP=3`, `TAG_BASE=dsv41-mul1-tp3`, `CONTAINER_NAME=dsv41-tp3`,
   `CACHE_ROOT=~/.cache/dsv41-tp3`, `POOL_TOKENS=2097408`, `ENGRAM_WKV_SHARD=0`.
3. `scripts/generate_assets.sh`: enumera AOT needs para ranks `0..TP-1`.
4. `gen-tp3-assets.sh`: AOT Triton de world 3 (needs por rank, compila cubins sm_121 una vez, sync a workers).
5. `start-tp3.sh`: orquesta los 3 ranks (rank 0 local `serve`, ranks 1/2 `follow` por ssh), NCCL env, stop.
   **Default `PARALLEL=1`** (ver abajo).

Imagen: `tensorfold-dsv41:dsv41-mul1-tp3-6a82027d9e1d` = `zig/Dockerfile` (TensorFold `TF_REF` + patches
0001–0075), cargada en los 3 nodos con `docker save | ssh docker load`.

## Datos por nodo (todo bajo `~/.cache/dsv41-tp3/`)
- Modelo: `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (rsync por fabric a 557e y spark-02).
- Engram world 3: `engram-tp3/engram-l*-r<k>of3.bin` + `engram-manifest.json` (~63 GB/rank),
  `tf-dsv41-engram-pack pack <snap> /out --rank <k> --world 3`.
- Assets: `assets/` (en workers) / `assets-…-ctx1048576/` (rank 0), generados con `./gen-tp3-assets.sh`.
- `prepared/` (rank files, se construyen en el primer arranque, ~55 s), `sessions/`, `cache/`.

## Arranque / parada
```bash
cd ~/projects/DeepSeek-V4.1-Flash-1214-3x-DGX-Sparks
# liberar page cache en los 3 nodos si vienen de otro modelo
env -u BASH_ENV ./start-tp3.sh          # ~5,5 min (carga 250–280 s)
./start-tp3.sh stop
```
Antes: cerrar Brave/Hermes GUI en los nodos; 557e puede quedar con ~77 GB retenidos por el driver
tras parar otro modelo → reiniciar 557e. Tomar turno en `~/raidflash/canal/turno.sh` para los 3 nodos.

## Lecciones (importante)
- **`PARALLEL>1` apaga las sesiones** (`cuda_model.zig:403`: "sessions: off with N live slots"), o sea no
  hay reutilización de prefijo entre peticiones: un agente (Hermes) con 240k tokens de historial re-hace
  prefill completo cada turno → TTFT ~145 s, ~9 tok/s efectivos aunque el decode vaya a 75 tok/s.
  `PARALLEL=1` las mantiene. `TF_DSV41_SESSION_SLOTS=1` las abre con varios slots pero el motor dice
  que no está probado en hardware.
- **Verificado con PARALLEL=1 (2026-12-16 00:22)**: turno 2 de una conversación de 37k tok → `cached=37472`,
  TTFT 18,1 s → 0,34 s. Prosa sin thinking: 1185 tok a 54,9 tok/s de decode (aceptación de drafts 539/1073).
- Cambiar `CONTEXT` obliga a regenerar assets (`assets-…-ctx<N>`); `PARALLEL` no.
- Medidas (PARALLEL=2): decode ~75 tok/s single stream, prefill ~1,9–2,1k tok/s (42k–168k), TTFT 0,14 s corto.
- 2026-12-15 21:50 cbb8 se congeló en el primer arranque TP3 (no fue OOM: 37 GB libres en ese segundo;
  lo más probable cuelgue GPU/escritorio, Brave abierto). El relanzamiento sin Brave fue limpio.

## 2026-12-16: arreglos y pendientes
- Producción real (Hermes, 239k tok de historial): `cached=237632`, TTFT 1,8 s, respuesta en 5,6 s (antes 157 s).
- Hermes (cbb8 y 557e): apunta a este servidor, `context_length: 1000000`, **compactación reactivada**
  (`compression.enabled: true`, `threshold: 0.25` ≈ 250k tok, como el 0.50 de 524k que tenía antes del
  "400fix"). Entra en vigor al reiniciar cada gateway (`hermes gateway restart`; no se cortaron sesiones vivas).
- 557e: borrada `~/.cache/dsv41-tensorfold` (copia TP2, 295 GB) → disco 100% → 94%. **Ya no hay vuelta
  rápida al TP2** (habría que re-preparar rank 1 en 557e).
- `SESSION_SLOTS` (nuevo knob en `scripts/config.sh`, default 0) → `TF_DSV41_SESSION_SLOTS`.
  Prueba en ventana, un comando: `tp3/ventana-session-slots.sh` (PARALLEL=2 + SESSION_SLOTS=1, corre
  `test_tp3.py` + `test_session_slots.py` [3 conversaciones intercaladas con códigos distintos, fuerza
  store/restore]; si falla algo vuelve solo a PARALLEL=1).
- Arranque automático: `tp3-autostart.sh` + `systemd/dsv41-tp3.service`, instalado en
  `~/.config/systemd/user/` **pero deshabilitado** (toma las GPUs de los 3 nodos al arrancar; activar con
  `systemctl --user enable dsv41-tp3`). Espera a que los workers respondan y haya ≥100 GiB libres por nodo.
- Pendientes que requieren trabajo de motor o decisión: prefill ~2k tok/s y 7 variantes x3gm rechazadas por
  shared mem del GB10 (sm_121, 101376 B); reparto 24/24/16 (spark-02 ocioso ~1/3); API sin key (poner una
  rompe a los clientes LAN sin key); visión apagada; spark-02 driver 580 (decisión: no actualizar);
  `COMM_BACKEND=roce` sin medir en TP3.

## 2026-12-16 09:50: PARALLEL=6 + SESSION_SLOTS=1 (nuevo default)
Pedido del usuario (3 chats de Hermes hacían cola en 1 slot). Motor: "slots: 6 live, sessions on (every slot)",
cargó en 330 s, ~79 GB activos en rank 0. `test_session_slots.py ... 8` (8 conversaciones > 6 slots, fuerza
store/restore): 32/32 PASS, sin cruces de código entre conversaciones, turnos >1 con cached ~22,4k de 22,5k
y 0,3–2 s. Logs /home/admin/tp3-dsv41/logs/p6-20261216-0944.
