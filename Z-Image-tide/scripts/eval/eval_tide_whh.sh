#!/usr/bin/env bash
# ============================================================
# TIDE 评估：对 mask 和生成图分别做实例分割，计算 AP 等指标
# ============================================================
# Usage:
#   bash scripts/eval/eval_tide_whh.sh                    # 自动检测 GPU，默认数据目录
#   bash scripts/eval/eval_tide_whh.sh /path/to/data      # 指定数据目录
#   bash scripts/eval/eval_tide_whh.sh /path/to/data 2    # 指定数据目录 + GPU 数
#   bash scripts/eval/eval_tide_whh.sh /path/to/data 2 "4,5"  # 指定 GPU 编号
#   bash scripts/eval/eval_tide_whh.sh /path/to/data 1 "0" 0 4 0  # 只处理第 0/4 片，不算指标
#
# 输出: <DATA_DIR>/eval/metrics/metrics.jsonl
# ============================================================
set -euo pipefail

PROJECT_ROOT="/instrument/micro_img/users/wanghuihan/code/Z-Image"

# ---- 激活环境 ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/torch22

# ---- 参数 ----
DATA_DIR="${1:-${PROJECT_ROOT}/data_samples_zimage}"
DATA_DIR="$(readlink -f "${DATA_DIR}")"
DATA_NAME="$(basename "${DATA_DIR}")"

# ---- GPU 配置（自动检测 / 手动指定）----
if [ -z "${2:-}" ]; then
    NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
else
    NUM_GPUS="${2}"
fi

if [ -z "${3:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        GPU_LIST="${CUDA_VISIBLE_DEVICES}"
    else
        GPU_LIST=$(seq -s ',' 0 $((NUM_GPUS - 1)))
    fi
else
    GPU_LIST="${3}"
fi

# ---- 分片配置（用于多任务并行补分割）----
SHARD_ID="${4:-${SHARD_ID:-0}}"
NUM_SHARDS="${5:-${NUM_SHARDS:-1}}"
RUN_METRICS="${6:-${RUN_METRICS:-auto}}"

if ! [[ "${SHARD_ID}" =~ ^[0-9]+$ && "${NUM_SHARDS}" =~ ^[0-9]+$ ]]; then
    echo "❌ SHARD_ID/NUM_SHARDS 必须是非负整数: SHARD_ID=${SHARD_ID}, NUM_SHARDS=${NUM_SHARDS}" >&2
    exit 1
fi
if [ "${NUM_SHARDS}" -lt 1 ] || [ "${SHARD_ID}" -ge "${NUM_SHARDS}" ]; then
    echo "❌ 分片参数非法: SHARD_ID=${SHARD_ID}, NUM_SHARDS=${NUM_SHARDS}" >&2
    exit 1
fi

if [ "${RUN_METRICS}" = "auto" ]; then
    RUN_METRICS=1
fi
if [ "${RUN_METRICS}" != "0" ] && [ "${RUN_METRICS}" != "1" ]; then
    echo "❌ RUN_METRICS 只能是 auto/0/1，当前: ${RUN_METRICS}" >&2
    exit 1
fi

if [ -n "${3:-}" ] || [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
fi
export PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---- 路径 ----
EVAL_DIR="${DATA_DIR}/eval"
MASK="${DATA_DIR}/gen_tide_mask"
GEN="${DATA_DIR}/gen_tide_image"
MASK_SEG="${EVAL_DIR}/seg_mask"
GEN_SEG="${EVAL_DIR}/seg_image"
MASK_TAG="TAG_mask_${DATA_NAME}"
GEN_TAG="TAG_gen_${DATA_NAME}"
UNIAMS="${PROJECT_ROOT}/src_seg/uni-aims_microseg_eval"
EVAL_SCRIPTS="${PROJECT_ROOT}/src_seg/eval_scripts"
LMDB_CACHE_DIR="${EVAL_DIR}/lmdb_cache"
LOG_DIR="${PROJECT_ROOT}/logs"
FILTER_IOU_GT="${FILTER_IOU_GT:-0.9}"
FILTERED_DATA_DIR="${FILTERED_DATA_DIR:-${DATA_DIR}_iou_gt_${FILTER_IOU_GT}_symlink}"
METRICS_ENV="${METRICS_ENV:-/instrument/micro_img/users/wanghuihan/envs/zimage}"
METRICS_PYTHON="${METRICS_ENV}/bin/python"
METRICS_ACCELERATE="${METRICS_ENV}/bin/accelerate"
CPU_WORKERS="${CPU_WORKERS:-$(python -c 'import os; print(min(64, max(4, (os.cpu_count() or 8) * 2)))')}"
export CPU_WORKERS

mkdir -p "${LMDB_CACHE_DIR}" "${LOG_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHARD_LABEL="all"
if [ "${NUM_SHARDS}" -gt 1 ]; then
    SHARD_LABEL="shard${SHARD_ID}of${NUM_SHARDS}"
fi
LOG_SUFFIX="${TIMESTAMP}"
if [ "${SHARD_LABEL}" != "all" ]; then
    LOG_SUFFIX="${TIMESTAMP}_${SHARD_LABEL}"
fi
MAIN_LOG="${LOG_DIR}/eval_${LOG_SUFFIX}.log"
exec > >(tee -a "${MAIN_LOG}") 2>&1

if [[ ! -d "${MASK}" ]]; then echo "❌ mask 目录不存在: ${MASK}"; exit 1; fi
if [[ ! -d "${GEN}"  ]]; then echo "❌ gen 目录不存在: ${GEN}";  exit 1; fi

BATCH_PER_GPU=16
SEG_BATCH=$((BATCH_PER_GPU * NUM_GPUS))

# ============================================================
# 进度显示工具
# ============================================================
PIPELINE_START=$(date +%s)

_elapsed() {
    local e=$(( $(date +%s) - PIPELINE_START ))
    printf "%02d:%02d" $((e/60)) $((e%60))
}

_bar() {
    local done=$1 total=$2 width=30
    local filled=$((done * width / total))
    local empty=$((width - filled))
    printf "["
    printf '%0.s█' $(seq 1 $filled 2>/dev/null) || true
    printf '%0.s░' $(seq 1 $empty  2>/dev/null) || true
    printf "] %d/%d" "$done" "$total"
}

_normalize_log_stream() {
    python -c 'import sys
stream = sys.stdin.buffer
read_chunk = getattr(stream, "read1", stream.read)
for chunk in iter(lambda: read_chunk(4096), b""):
    sys.stdout.buffer.write(chunk.replace(b"\r", b"\n"))
    sys.stdout.buffer.flush()'
}

PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-30}"

TOTAL_STEPS=5
if [ "${RUN_METRICS}" -eq 0 ]; then
    TOTAL_STEPS=2
fi
CUR=0

step_start() {
    CUR=$((CUR + 1))
    printf "\n\033[1;36m┌─ [Step %d/%d] %s  $(_bar $CUR $TOTAL_STEPS)  elapsed $(_elapsed)\033[0m\n" \
        "${CUR}" "${TOTAL_STEPS}" "$1"
}

step_ok() {
    printf "\033[1;32m└─ ✔ %s  ($(_elapsed))\033[0m\n" "$1"
}

step_err() {
    printf "\033[1;31m└─ ✘ %s  ($(_elapsed))  → 详细日志: %s\033[0m\n" "$1" "$2"
}

# 实时事件监控：从详细日志转发结构化 [progress] 行到主日志。
_monitor_progress_log() {
    local logfile="$1" label="$2" pid="$3"
    python -u - "${logfile}" "${label}" "${pid}" "${PROGRESS_INTERVAL}" <<'PY'
import os
import sys
import time

path = sys.argv[1]
label = sys.argv[2]
pid = int(sys.argv[3])
interval = max(1, int(float(sys.argv[4])))
offset = 0
last_heartbeat = 0.0
start_time = time.time()

def alive():
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def drain():
    global offset
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
        offset = f.tell()
    for line in data.decode("utf-8", "ignore").splitlines():
        if "[progress]" in line:
            print(line, flush=True)

while alive():
    drain()
    now = time.time()
    if now - last_heartbeat >= interval:
        print(f"[progress][{label}] alive elapsed={int(now - start_time)}s detail_log={path}", flush=True)
        last_heartbeat = now
    time.sleep(2)
drain()
PY
}

# 分割产物监控：按实际生成的 JSON 数量计算进度、速率和 ETA。
_monitor_seg_outputs() {
    local root="$1" out="$2" label="$3" pid="$4" shard_mode="${5:-normal}"
    python -u - "${root}" "${out}" "${label}" "${pid}" "${SHARD_ID}" "${NUM_SHARDS}" "${PROGRESS_INTERVAL}" "${shard_mode}" <<'PY'
import os
import sys
import time
import zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root = Path(sys.argv[1])
out = Path(sys.argv[2])
label = sys.argv[3]
pid = int(sys.argv[4])
shard_id = int(sys.argv[5])
num_shards = int(sys.argv[6])
interval = max(1, int(float(sys.argv[7])))
shard_mode = sys.argv[8]
workers = max(1, int(os.environ.get("CPU_WORKERS", "16")))
image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

def alive():
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def fmt_seconds(seconds):
    if seconds is None:
        return "unknown"
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"

def in_shard(path):
    if shard_mode == "pre_sharded":
        return True
    if num_shards <= 1:
        return True
    rel = path.relative_to(root).as_posix().encode("utf-8")
    return zlib.crc32(rel) % num_shards == shard_id

expected = [
    p for p in sorted(root.rglob("*")) if p.is_file()
    and p.suffix.lower() in image_exts and in_shard(p)
]
total = len(expected)
start = time.time()
last_done = -1

def is_done(path):
    rel = path.relative_to(root).with_suffix(".json")
    js = out / rel
    try:
        return js.is_file() and js.stat().st_size > 0
    except OSError:
        return False

def count_done():
    if not expected:
        return 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return sum(1 for ok in ex.map(is_done, expected) if ok)

print(f"[progress][{label}] total={total} root={root} output={out}", flush=True)
while alive():
    done = count_done()
    elapsed = time.time() - start
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and done < total else (0 if done >= total else None)
    pct = (done / total * 100.0) if total else 100.0
    if done != last_done or int(elapsed) % max(interval, 1) < 2:
        print(
            f"[progress][{label}] done={done}/{total} pct={pct:.2f}% "
            f"rate={rate:.2f}/s elapsed={fmt_seconds(elapsed)} eta={fmt_seconds(eta)}",
            flush=True,
        )
        last_done = done
    time.sleep(interval)

done = count_done()
elapsed = time.time() - start
rate = done / elapsed if elapsed > 0 else 0.0
pct = (done / total * 100.0) if total else 100.0
print(
    f"[progress][{label}] final done={done}/{total} pct={pct:.2f}% "
    f"rate={rate:.2f}/s elapsed={fmt_seconds(elapsed)} eta=00m00s",
    flush=True,
)
PY
}

_kill_monitor() {
    local pid="$1"
    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
}

seg_done() {
    local root="$1" out="$2" label="$3"
    local shard_mode="${4:-normal}"
    python - "$root" "$out" "$label" "$SHARD_ID" "$NUM_SHARDS" "$shard_mode" <<'PY'
import os
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(sys.argv[1])
out = Path(sys.argv[2])
label = sys.argv[3]
shard_id = int(sys.argv[4])
num_shards = int(sys.argv[5])
shard_mode = sys.argv[6]
workers = max(1, int(os.environ.get("CPU_WORKERS", "16")))
image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

all_expected = []
for img in sorted(root.rglob("*")) if root.exists() else []:
    if img.is_file() and img.suffix.lower() in image_exts:
        all_expected.append(img)

def shard_for(path):
    if shard_mode == "pre_sharded":
        return shard_id
    rel = path.relative_to(root).as_posix().encode("utf-8")
    return zlib.crc32(rel) % num_shards

expected = [img for img in all_expected if shard_for(img) == shard_id]

def missing_rel(img):
    rel = img.relative_to(root).with_suffix(".json")
    js = out / rel
    try:
        if not js.is_file() or js.stat().st_size == 0:
            return rel
    except OSError:
        return rel
    return None

with ThreadPoolExecutor(max_workers=workers) as ex:
    missing = [rel for rel in ex.map(missing_rel, expected) if rel is not None]

done = len(expected) > 0 and not missing
print(
    f"[seg-check] {label}: shard={shard_id}/{num_shards} "
    f"total={len(all_expected)} expected={len(expected)} "
    f"done={len(expected) - len(missing)} missing={len(missing)}"
)
if missing:
    preview = ", ".join(str(x) for x in missing[:5])
    print(f"[seg-check] {label}: missing examples: {preview}")
sys.exit(0 if done else 1)
PY
}

prepare_missing_subset() {
    local root="$1" out="$2" subset="$3" label="$4"
    python - "$root" "$out" "$subset" "$label" "$SHARD_ID" "$NUM_SHARDS" <<'PY'
import os
import shutil
import sys
import zlib
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(sys.argv[1])
out = Path(sys.argv[2])
subset = Path(sys.argv[3])
label = sys.argv[4]
shard_id = int(sys.argv[5])
num_shards = int(sys.argv[6])
workers = max(1, int(os.environ.get("CPU_WORKERS", "16")))
image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

all_expected = []
for img in sorted(root.rglob("*")) if root.exists() else []:
    if img.is_file() and img.suffix.lower() in image_exts:
        all_expected.append(img)

def shard_for(path):
    rel = path.relative_to(root).as_posix().encode("utf-8")
    return zlib.crc32(rel) % num_shards

expected = [img for img in all_expected if shard_for(img) == shard_id]

def missing_img(img):
    rel = img.relative_to(root)
    js = out / rel.with_suffix(".json")
    try:
        if not js.is_file() or js.stat().st_size == 0:
            return img
    except OSError:
        return img
    return None

with ThreadPoolExecutor(max_workers=workers) as ex:
    missing = [img for img in ex.map(missing_img, expected) if img is not None]

done = len(expected) > 0 and not missing
print(
    f"[seg-check] {label}: shard={shard_id}/{num_shards} "
    f"total={len(all_expected)} expected={len(expected)} "
    f"done={len(expected) - len(missing)} missing={len(missing)}"
)
if not all_expected:
    print(f"[seg-check] {label}: no images found under {root}", file=sys.stderr)
    sys.exit(2)
if not expected:
    print(f"[seg-check] {label}: this shard has no assigned images")
    sys.exit(0)
if done:
    sys.exit(0)

if subset.exists():
    shutil.rmtree(subset)

subset.mkdir(parents=True, exist_ok=True)
missing_hash = hashlib.sha1(
    "\n".join(img.relative_to(root).as_posix() for img in missing).encode("utf-8")
).hexdigest()[:16]
(subset / ".missing_hash").write_text(missing_hash + "\n", encoding="utf-8")

for img in missing:
    rel = img.relative_to(root)
    dst = subset / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(img, dst)

preview = ", ".join(str(x.relative_to(root)) for x in missing[:5])
print(f"[seg-check] {label}: prepared missing subset at {subset}")
print(f"[seg-check] {label}: missing hash: {missing_hash}")
print(f"[seg-check] {label}: missing examples: {preview}")
sys.exit(1)
PY
}

missing_hash_for() {
    local subset="$1"
    if [ -f "${subset}/.missing_hash" ]; then
        local hash_value
        IFS= read -r hash_value < "${subset}/.missing_hash"
        printf "%s" "${hash_value}"
    else
        printf "%s" "${LOG_SUFFIX}"
    fi
}

stable_missing_subset_for() {
    local side="$1"
    local hash_value="$2"
    printf "%s/missing_cache/%s_%s_%s" "${EVAL_DIR}" "${side}" "${SHARD_LABEL}" "${hash_value}"
}

activate_stable_missing_subset() {
    local temp_subset="$1"
    local side="$2"
    local hash_value="$3"
    local stable_subset
    stable_subset="$(stable_missing_subset_for "${side}" "${hash_value}")"
    if [ "${temp_subset}" != "${stable_subset}" ]; then
        mkdir -p "$(dirname "${stable_subset}")"
        if [ ! -e "${stable_subset}" ]; then
            mv "${temp_subset}" "${stable_subset}"
        else
            rm -rf "${temp_subset}"
        fi
    fi
    printf "%s" "${stable_subset}"
}

# 运行分割 + 子进度条
run_seg_tracked() {
    local ROOT="$1" TAG="$2" OUT="$3" NGPU="$4" GPUS="$5" BATCH="$6" LOGFILE="$7" LABEL="$8"
    local SHARD_MODE="${9:-normal}"

    mkdir -p "${LMDB_CACHE_DIR}/${TAG}"
    (
        set -o pipefail
        CUDA_VISIBLE_DEVICES="${GPUS}" python -u train_net.py \
            --eval-only --num-gpus "${NGPU}" \
            --config-file "${UNIAMS}/configs/infer.yaml" \
            DATASETS.TRAIN='[]' \
            SEM_SCENARIO.ROOT="${ROOT}" SEM_SCENARIO.TAG="${TAG}" \
            SEM_SCENARIO.LMDB_PATH="${LMDB_CACHE_DIR}" \
            OUTPUT_DIR="${OUT}" TEST.BATCH_SIZE_TOTAL="${BATCH}" \
            "${SEG_FAST_OPTS[@]}" \
            2>&1 | _normalize_log_stream > "${LOGFILE}"
    ) &
    local SEG_PID=$!

    _monitor_seg_outputs "${ROOT}" "${OUT}" "${LABEL}" "${SEG_PID}" "${SHARD_MODE}" &
    local MON_SEG_PID=$!
    _monitor_progress_log "${LOGFILE}" "${LABEL}:detail" "${SEG_PID}" &
    local MON_LOG_PID=$!

    local rc=0
    wait ${SEG_PID} || rc=$?
    _kill_monitor ${MON_SEG_PID}
    _kill_monitor ${MON_LOG_PID}
    return ${rc}
}

link_filtered_shard() {
    local metrics_file="$1"
    local filtered_dir="$2"
    local label="$3"
    local filter_iou_gt="$4"

    python - "${metrics_file}" "${GEN}" "${MASK}" "${MASK_SEG}" "${filtered_dir}" "${label}" "${filter_iou_gt}" <<'PY'
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

metrics_file = Path(sys.argv[1])
gen_root = Path(sys.argv[2])
mask_root = Path(sys.argv[3])
seg_mask_root = Path(sys.argv[4])
filtered_dir = Path(sys.argv[5])
label = sys.argv[6]
filter_iou_gt = sys.argv[7]
workers = max(1, int(os.environ.get("CPU_WORKERS", "16")))

image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
if not metrics_file.is_file():
    raise SystemExit(f"filtered metrics file not found: {metrics_file}")

def fmt_seconds(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"

def progress(stage, done, total, start_time, extra=""):
    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and done < total else 0
    pct = (done / total * 100.0) if total else 100.0
    suffix = f" {extra}" if extra else ""
    print(
        f"[progress][filter:{stage}] done={done}/{total} pct={pct:.2f}% "
        f"rate={rate:.2f}/s elapsed={fmt_seconds(elapsed)} eta={fmt_seconds(eta)}{suffix}",
        flush=True,
    )

entries = []
seen = set()
with metrics_file.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        rel_json = obj["file_name"]
        if rel_json in seen:
            continue
        seen.add(rel_json)
        entries.append(obj)

def iter_image_files(root):
    if not root.exists():
        return []
    roots = []
    files = []
    for child in sorted(root.iterdir()):
        if child.is_dir():
            roots.append(child)
        elif child.is_file() and child.suffix.lower() in image_exts:
            files.append(child)

    def collect(base):
        return [
            p for p in base.rglob("*")
            if p.is_file() and p.suffix.lower() in image_exts
        ]

    if roots:
        with ThreadPoolExecutor(max_workers=min(workers, len(roots))) as ex:
            for part in ex.map(collect, roots):
                files.extend(part)
    return sorted(files, key=lambda p: p.as_posix())

def build_image_map(root):
    mapping = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in image_exts:
            mapping[p.relative_to(root).with_suffix(".json").as_posix()] = p
    return mapping

with ThreadPoolExecutor(max_workers=min(workers, 2)) as ex:
    fut_gen = ex.submit(build_image_map, gen_root)
    fut_mask = ex.submit(build_image_map, mask_root)
    image_maps = {
        "gen_tide_image": fut_gen.result(),
        "gen_tide_mask": fut_mask.result(),
    }

created = {"gen_tide_image": 0, "gen_tide_mask": 0, "seg_mask": 0}
existing = {"gen_tide_image": 0, "gen_tide_mask": 0, "seg_mask": 0}
missing = {"gen_tide_image": [], "gen_tide_mask": [], "seg_mask": []}
conflicts = {"gen_tide_image": [], "gen_tide_mask": [], "seg_mask": []}
skipped_empty_seg_mask = []

def ensure_symlink(src, dst, key, rel_for_report):
    if not src.is_file() or src.stat().st_size == 0:
        missing[key].append(rel_for_report)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        try:
            if dst.is_symlink() and dst.resolve() == src.resolve():
                existing[key] += 1
                return
        except OSError:
            pass
        conflicts[key].append(rel_for_report)
        return
    os.symlink(src, dst)
    created[key] += 1

def seg_mask_has_polygon(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    for shape in data.get("shapes", []):
        pts = shape.get("points") or []
        if shape.get("shape_type") == "polygon" and len(pts) > 2:
            return True
    return False

def keep_entry(obj):
    rel_json = obj["file_name"]
    rel = Path(rel_json)
    seg_mask_src = seg_mask_root / rel
    return obj if seg_mask_has_polygon(seg_mask_src) else rel_json

kept_entries = []
filter_start = time.time()
with ThreadPoolExecutor(max_workers=workers) as ex:
    for i, result in enumerate(ex.map(keep_entry, entries), 1):
        if isinstance(result, dict):
            kept_entries.append(result)
        else:
            skipped_empty_seg_mask.append(result)
        if i == 1 or i % 1000 == 0 or i == len(entries):
            progress("empty-seg-filter", i, len(entries), filter_start, extra=f"kept={len(kept_entries)}")

link_start = time.time()
for link_idx, obj in enumerate(kept_entries, 1):
    rel_json = obj["file_name"]
    rel = Path(rel_json)
    seg_mask_src = seg_mask_root / rel
    for key, src_map in image_maps.items():
        src = src_map.get(rel_json)
        if src is None:
            missing[key].append(rel_json)
            continue
        rel_img = src.relative_to(gen_root if key == "gen_tide_image" else mask_root)
        ensure_symlink(src, filtered_dir / key / rel_img, key, rel_img.as_posix())

    ensure_symlink(seg_mask_src, filtered_dir / "seg_mask" / rel, "seg_mask", rel_json)
    if link_idx == 1 or link_idx % 1000 == 0 or link_idx == len(kept_entries):
        progress("symlink", link_idx, len(kept_entries), link_start)

metrics_out = filtered_dir / "eval" / "metrics"
metrics_out.mkdir(parents=True, exist_ok=True)
manifest = metrics_out / f"metrics_iou_gt_{filter_iou_gt}_{label}.jsonl"
with manifest.open("w", encoding="utf-8") as f:
    for obj in kept_entries:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

if label == "all":
    compat_manifest = metrics_out / f"metrics_iou_gt_{filter_iou_gt}.jsonl"
    if not compat_manifest.exists() and not compat_manifest.is_symlink():
        os.symlink(manifest.name, compat_manifest)

source_metrics_link = metrics_out / f"source_{metrics_file.name}"
if not source_metrics_link.exists() and not source_metrics_link.is_symlink():
    os.symlink(metrics_file, source_metrics_link)

summary = {
    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "source_metrics": str(metrics_file),
    "filter": f"iou > {filter_iou_gt}",
    "shard": label,
    "source_entries": len(entries),
    "unique_entries": len(kept_entries),
    "skipped_empty_seg_mask": len(skipped_empty_seg_mask),
    "symlinks": {k: created[k] + existing[k] for k in created},
    "created": created,
    "existing": existing,
    "missing": {k: len(v) for k, v in missing.items()},
    "conflicts": {k: len(v) for k, v in conflicts.items()},
    "missing_examples": {k: v[:10] for k, v in missing.items() if v},
    "conflict_examples": {k: v[:10] for k, v in conflicts.items() if v},
    "skipped_empty_seg_mask_examples": skipped_empty_seg_mask[:10],
    "filtered_metrics": str(manifest),
}
summary_path = filtered_dir / f"filter_summary_{label}.json"
with summary_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps(summary, ensure_ascii=False, indent=2))
if any(missing.values()) or any(conflicts.values()):
    raise SystemExit(1)
PY
}

generate_ignore_mask_shard() {
    local metrics_file="$1"
    local filtered_dir="$2"
    local source_ignore_dir="$3"

    "${METRICS_PYTHON}" - "${metrics_file}" "${MASK_SEG}" "${GEN_SEG}" "${source_ignore_dir}" "${filtered_dir}/seg_ignore_mask" <<'PY'
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

metrics_file = Path(sys.argv[1])
mask_seg = Path(sys.argv[2])
gen_seg = Path(sys.argv[3])
source_out_root = Path(sys.argv[4])
link_out_root = Path(sys.argv[5])
workers = max(1, int(os.environ.get("CPU_WORKERS", str(min(32, os.cpu_count() or 8)))))

if not metrics_file.is_file():
    raise SystemExit(f"filtered metrics file not found: {metrics_file}")

def fmt_seconds(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"

def progress(done, total, start_time, counts):
    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and done < total else 0
    pct = (done / total * 100.0) if total else 100.0
    print(
        f"[progress][ignore-mask] done={done}/{total} pct={pct:.2f}% "
        f"rate={rate:.2f}/s elapsed={fmt_seconds(elapsed)} eta={fmt_seconds(eta)} "
        f"created={counts['done']} skipped={counts['skip']} missing={counts['missing']} failed={counts['write_failed']}",
        flush=True,
    )

rels = []
seen = set()
with metrics_file.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rel = json.loads(line)["file_name"]
        if rel not in seen:
            seen.add(rel)
            rels.append(rel)

def json_to_instance_mask(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    h = int(data["imageHeight"])
    w = int(data["imageWidth"])
    mask = np.zeros((h, w), dtype=np.int32)
    inst_id = 1
    for shape in data.get("shapes", []):
        pts = shape.get("points") or []
        if shape.get("shape_type") == "polygon" and len(pts) > 2:
            cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32)], color=inst_id)
            inst_id += 1
    return mask

def make_ignore(gt, pred):
    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids > 0]
    if gt_ids.size == 0:
        return np.zeros(gt.shape, dtype=np.uint8)

    pred_ids = np.unique(pred)
    pred_ids = pred_ids[pred_ids > 0]
    if pred_ids.size == 0:
        return (gt > 0).astype(np.uint8)

    gt_compact = np.zeros_like(gt, dtype=np.int32)
    pred_compact = np.zeros_like(pred, dtype=np.int32)
    gt_fg = gt > 0
    pred_fg = pred > 0
    gt_compact[gt_fg] = np.searchsorted(gt_ids, gt[gt_fg]) + 1
    pred_compact[pred_fg] = np.searchsorted(pred_ids, pred[pred_fg]) + 1

    g = int(gt_ids.size)
    p = int(pred_ids.size)
    pair_index = gt_compact.astype(np.int64) * (p + 1) + pred_compact.astype(np.int64)
    pair_hist = np.bincount(
        pair_index.reshape(-1), minlength=(g + 1) * (p + 1)
    ).reshape(g + 1, p + 1)

    inter = pair_hist[1:, 1:].astype(np.float64)
    gt_area = np.bincount(gt_compact.reshape(-1), minlength=g + 1)[1:].astype(np.float64)
    pred_area = np.bincount(pred_compact.reshape(-1), minlength=p + 1)[1:].astype(np.float64)
    union = gt_area[:, None] + pred_area[None, :] - inter
    iou = (inter + 1e-7) / (union + 1e-7)
    unmatched = iou.max(axis=1) < 0.5

    unmatched_map = np.zeros(g + 1, dtype=np.uint8)
    unmatched_map[1:] = unmatched.astype(np.uint8)
    return unmatched_map[gt_compact]

def process(rel_s):
    rel = Path(rel_s)
    gt_json = mask_seg / rel
    pred_json = gen_seg / rel
    out_path = source_out_root / rel.with_suffix(".png")
    link_path = link_out_root / rel.with_suffix(".png")
    if out_path.is_file() and out_path.stat().st_size > 0:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(out_path, link_path)
        return "skip", rel_s
    if not gt_json.is_file() or not pred_json.is_file():
        return "missing", rel_s

    gt = json_to_instance_mask(gt_json)
    pred = json_to_instance_mask(pred_json)
    if gt.shape != pred.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    ignore = make_ignore(gt, pred)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), ignore * 255)
    if ok:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(out_path, link_path)
    return ("done" if ok else "write_failed"), rel_s

counts = {"done": 0, "skip": 0, "missing": 0, "write_failed": 0}
examples = {"missing": [], "write_failed": []}
ignore_start = time.time()
with ProcessPoolExecutor(max_workers=workers) as ex:
    futures = [ex.submit(process, rel) for rel in rels]
    for i, fut in enumerate(as_completed(futures), 1):
        status, rel = fut.result()
        counts[status] = counts.get(status, 0) + 1
        if status in examples and len(examples[status]) < 10:
            examples[status].append(rel)
        if i == 1 or i % 1000 == 0 or i == len(futures):
            progress(i, len(futures), ignore_start, counts)

print(json.dumps({"total": len(rels), "counts": counts, "examples": examples}, ensure_ascii=False, indent=2))
if counts["missing"] or counts["write_failed"]:
    raise SystemExit(1)
PY
}

# ============================================================
# 配置概览
# ============================================================
MODE="串行"
[ "${NUM_GPUS}" -ge 2 ] && MODE="并行 (mask/gen 拆分，mask $((NUM_GPUS/2)) 卡 / gen $((NUM_GPUS - NUM_GPUS/2)) 卡)"

cat <<BANNER

$(printf '\033[1;33m')╔══════════════════════════════════════════╗
║        TIDE Evaluation Pipeline          ║
╠══════════════════════════════════════════╣$(printf '\033[0m')
  GPUs      : ${NUM_GPUS} (${GPU_LIST})
  分割模式  : ${MODE}
  数据目录  : ${DATA_DIR}
  分片      : ${SHARD_ID}/${NUM_SHARDS} (RUN_METRICS=${RUN_METRICS})
  seg batch : ${SEG_BATCH} (${BATCH_PER_GPU}/gpu × ${NUM_GPUS})
  CPU workers: ${CPU_WORKERS}
  输出目录  : ${EVAL_DIR}
  日志目录  : ${LOG_DIR}/
$(printf '\033[1;33m')╚══════════════════════════════════════════╝$(printf '\033[0m')

BANNER

export PYTHONPATH="${PROJECT_ROOT}/src_seg/particle-recognition:${PYTHONPATH:-}"
cd "${UNIAMS}"

SEG_FAST_OPTS=(
    MODEL.TILE_PARAMS.TILE_BATCHSIZE=4
    TEST.AUTOCAST.ENABLED=true
)

# ============================================================
# Step 1 & 2 : 实例分割（mask + gen）
# ============================================================
MASK_LOG="${LOG_DIR}/seg_mask_${LOG_SUFFIX}.log"
GEN_LOG="${LOG_DIR}/seg_gen_${LOG_SUFFIX}.log"
MISSING_ROOT="${EVAL_DIR}/missing_${LOG_SUFFIX}"

MASK_DONE=0
GEN_DONE=0
MASK_RUN_ROOT="${MASK}"
GEN_RUN_ROOT="${GEN}"
MASK_RUN_TAG="${MASK_TAG}"
GEN_RUN_TAG="${GEN_TAG}"
MASK_RUN_SHARD_MODE="normal"
GEN_RUN_SHARD_MODE="normal"

if prepare_missing_subset "${MASK}" "${MASK_SEG}" "${MISSING_ROOT}/mask" "mask"; then
    MASK_DONE=1
else
    RC=$?
    if [ "${RC}" -eq 1 ]; then
        MASK_DONE=0
        MASK_MISSING_HASH="$(missing_hash_for "${MISSING_ROOT}/mask")"
        MASK_RUN_ROOT="$(activate_stable_missing_subset "${MISSING_ROOT}/mask" "mask" "${MASK_MISSING_HASH}")"
        MASK_RUN_TAG="${MASK_TAG}_missing_${SHARD_LABEL}_${MASK_MISSING_HASH}"
        MASK_RUN_SHARD_MODE="pre_sharded"
    else
        step_err "mask 分割检查失败" "${MASK_SEG}"; exit 1
    fi
fi

if prepare_missing_subset "${GEN}" "${GEN_SEG}" "${MISSING_ROOT}/gen" "gen"; then
    GEN_DONE=1
else
    RC=$?
    if [ "${RC}" -eq 1 ]; then
        GEN_DONE=0
        GEN_MISSING_HASH="$(missing_hash_for "${MISSING_ROOT}/gen")"
        GEN_RUN_ROOT="$(activate_stable_missing_subset "${MISSING_ROOT}/gen" "gen" "${GEN_MISSING_HASH}")"
        GEN_RUN_TAG="${GEN_TAG}_missing_${SHARD_LABEL}_${GEN_MISSING_HASH}"
        GEN_RUN_SHARD_MODE="pre_sharded"
    else
        step_err "gen 分割检查失败" "${GEN_SEG}"; exit 1
    fi
fi

if [ "${MASK_DONE}" -eq 1 ] && [ "${GEN_DONE}" -eq 1 ]; then
    step_start "检查分割结果"
    step_ok "mask/gen 分割结果已完整，跳过分割"
    CUR=$((CUR + 1))
elif [ "${NUM_GPUS}" -ge 2 ] && [ "${MASK_DONE}" -eq 0 ] && [ "${GEN_DONE}" -eq 0 ]; then
    # ---- 并行模式 ----
    HALF=$((NUM_GPUS / 2))
    IFS=',' read -r -a GPU_ARRAY <<< "${GPU_LIST}"
    if [ "${#GPU_ARRAY[@]}" -lt "${NUM_GPUS}" ]; then
        echo "❌ GPU_LIST 数量少于 NUM_GPUS: NUM_GPUS=${NUM_GPUS}, GPU_LIST=${GPU_LIST}" >&2
        exit 1
    fi
    GPUS_A=""
    for ((i = 0; i < HALF; i++)); do
        if [ -z "${GPUS_A}" ]; then
            GPUS_A="${GPU_ARRAY[$i]}"
        else
            GPUS_A="${GPUS_A},${GPU_ARRAY[$i]}"
        fi
    done
    GPUS_B=""
    for ((i = HALF; i < NUM_GPUS; i++)); do
        if [ -z "${GPUS_B}" ]; then
            GPUS_B="${GPU_ARRAY[$i]}"
        else
            GPUS_B="${GPUS_B},${GPU_ARRAY[$i]}"
        fi
    done
    BATCH_A=$((BATCH_PER_GPU * HALF))
    BATCH_B=$((BATCH_PER_GPU * (NUM_GPUS - HALF)))

    step_start "分割 mask + gen 并行 mask GPU ${GPUS_A} gen GPU ${GPUS_B}"
    CUR=$((CUR + 1))

    mkdir -p "${LMDB_CACHE_DIR}/${MASK_RUN_TAG}" "${LMDB_CACHE_DIR}/${GEN_RUN_TAG}"

    (
        set -o pipefail
        CUDA_VISIBLE_DEVICES="${GPUS_A}" python -u train_net.py \
            --eval-only --num-gpus "${HALF}" \
            --config-file "${UNIAMS}/configs/infer.yaml" \
            DATASETS.TRAIN='[]' \
            SEM_SCENARIO.ROOT="${MASK_RUN_ROOT}" SEM_SCENARIO.TAG="${MASK_RUN_TAG}" \
            SEM_SCENARIO.LMDB_PATH="${LMDB_CACHE_DIR}" \
            OUTPUT_DIR="${MASK_SEG}" TEST.BATCH_SIZE_TOTAL="${BATCH_A}" \
            "${SEG_FAST_OPTS[@]}" \
            2>&1 | _normalize_log_stream > "${MASK_LOG}"
    ) &
    PID_MASK=$!

    (
        set -o pipefail
        CUDA_VISIBLE_DEVICES="${GPUS_B}" python -u train_net.py \
            --eval-only --num-gpus "$((NUM_GPUS - HALF))" \
            --config-file "${UNIAMS}/configs/infer.yaml" \
            DATASETS.TRAIN='[]' \
            SEM_SCENARIO.ROOT="${GEN_RUN_ROOT}" SEM_SCENARIO.TAG="${GEN_RUN_TAG}" \
            SEM_SCENARIO.LMDB_PATH="${LMDB_CACHE_DIR}" \
            OUTPUT_DIR="${GEN_SEG}" TEST.BATCH_SIZE_TOTAL="${BATCH_B}" \
            "${SEG_FAST_OPTS[@]}" \
            2>&1 | _normalize_log_stream > "${GEN_LOG}"
    ) &
    PID_GEN=$!

    _monitor_seg_outputs "${MASK_RUN_ROOT}" "${MASK_SEG}" "mask" "${PID_MASK}" "${MASK_RUN_SHARD_MODE}" &
    MON_MASK_SEG=$!
    _monitor_progress_log "${MASK_LOG}" "mask:detail" "${PID_MASK}" &
    MON_MASK_LOG=$!
    _monitor_seg_outputs "${GEN_RUN_ROOT}" "${GEN_SEG}" "gen" "${PID_GEN}" "${GEN_RUN_SHARD_MODE}" &
    MON_GEN_SEG=$!
    _monitor_progress_log "${GEN_LOG}" "gen:detail" "${PID_GEN}" &
    MON_GEN_LOG=$!

    FAIL=0
    wait ${PID_MASK} || FAIL=1
    wait ${PID_GEN}  || FAIL=$((FAIL + 2))
    _kill_monitor ${MON_MASK_SEG}
    _kill_monitor ${MON_MASK_LOG}
    _kill_monitor ${MON_GEN_SEG}
    _kill_monitor ${MON_GEN_LOG}

    case ${FAIL} in
        0)
            if seg_done "${MASK_RUN_ROOT}" "${MASK_SEG}" "mask" "${MASK_RUN_SHARD_MODE}" && seg_done "${GEN_RUN_ROOT}" "${GEN_SEG}" "gen" "${GEN_RUN_SHARD_MODE}"; then
                step_ok "mask + gen 分割均完成"
            else
                step_err "分割输出不完整" "${LOG_DIR}/"; exit 1
            fi
            ;;
        1) step_err "mask 分割失败" "${MASK_LOG}"; exit 1 ;;
        2) step_err "gen 分割失败"  "${GEN_LOG}";  exit 1 ;;
        *) step_err "mask & gen 均失败" "${LOG_DIR}/"; exit 1 ;;
    esac
else
    # ---- 串行补跑模式：已完整的一侧跳过，缺失的一侧用当前 GPU 配置补跑 ----
    if [ "${MASK_DONE}" -eq 1 ]; then
        step_start "检查 mask 分割结果"
        step_ok "mask 分割结果已完整，跳过"
    else
        step_start "分割 mask (uni-aims)"
        if run_seg_tracked "${MASK_RUN_ROOT}" "${MASK_RUN_TAG}" "${MASK_SEG}" "${NUM_GPUS}" "${GPU_LIST}" "${SEG_BATCH}" "${MASK_LOG}" "mask" "${MASK_RUN_SHARD_MODE}"; then
            if seg_done "${MASK_RUN_ROOT}" "${MASK_SEG}" "mask" "${MASK_RUN_SHARD_MODE}"; then
                step_ok "mask 分割完成"
            else
                step_err "mask 分割输出不完整" "${MASK_LOG}"; exit 1
            fi
        else
            step_err "mask 分割" "${MASK_LOG}"; exit 1
        fi
    fi

    if [ "${GEN_DONE}" -eq 1 ]; then
        step_start "检查 gen image 分割结果"
        step_ok "gen image 分割结果已完整，跳过"
    else
        step_start "分割 gen image (uni-aims)"
        if run_seg_tracked "${GEN_RUN_ROOT}" "${GEN_RUN_TAG}" "${GEN_SEG}" "${NUM_GPUS}" "${GPU_LIST}" "${SEG_BATCH}" "${GEN_LOG}" "gen" "${GEN_RUN_SHARD_MODE}"; then
            if seg_done "${GEN_RUN_ROOT}" "${GEN_SEG}" "gen" "${GEN_RUN_SHARD_MODE}"; then
                step_ok "gen 分割完成"
            else
                step_err "gen 分割输出不完整" "${GEN_LOG}"; exit 1
            fi
        else
            step_err "gen 分割" "${GEN_LOG}"; exit 1
        fi
    fi
fi

# ============================================================
# Step 3 : 计算 AP / IoU / Dice 指标
# ============================================================
if [ "${RUN_METRICS}" -eq 1 ]; then
    step_start "计算 AP / IoU / Dice 指标 ${NUM_GPUS} GPU"
    METRIC_LOG="${LOG_DIR}/eval_metrics_${LOG_SUFFIX}.log"
    METRICS_PY_BIN="${METRICS_PYTHON}"
    METRICS_ACCELERATE_BIN="${METRICS_ACCELERATE}"
    if [ ! -x "${METRICS_PY_BIN}" ]; then
        METRICS_PY_BIN="python"
    fi
    if [ ! -x "${METRICS_ACCELERATE_BIN}" ]; then
        METRICS_ACCELERATE_BIN="accelerate"
    fi

    (
        set -o pipefail
        if [ "${NUM_GPUS}" -gt 1 ]; then
            "${METRICS_ACCELERATE_BIN}" launch --num_processes "${NUM_GPUS}" \
                "${EVAL_SCRIPTS}/eval_tide_ap.py" \
                --mask_dir "${MASK_SEG}" --gen_dir "${GEN_SEG}" --output_dir "${EVAL_DIR}/metrics" \
                --source_dir "${GEN}" --shard_id "${SHARD_ID}" --num_shards "${NUM_SHARDS}" \
                --filter_iou_gt "${FILTER_IOU_GT}" --num_workers "${CPU_WORKERS}" --pair_workers "${CPU_WORKERS}"
        else
            "${METRICS_PY_BIN}" "${EVAL_SCRIPTS}/eval_tide_ap.py" \
                --mask_dir "${MASK_SEG}" --gen_dir "${GEN_SEG}" --output_dir "${EVAL_DIR}/metrics" \
                --source_dir "${GEN}" --shard_id "${SHARD_ID}" --num_shards "${NUM_SHARDS}" \
                --filter_iou_gt "${FILTER_IOU_GT}" --num_workers "${CPU_WORKERS}" --pair_workers "${CPU_WORKERS}"
        fi 2>&1 | _normalize_log_stream > "${METRIC_LOG}"
    ) &
    EVAL_PID=$!

    _monitor_progress_log "${METRIC_LOG}" "metrics" "${EVAL_PID}" &
    MON_EVAL=$!

    EVAL_RC=0
    wait ${EVAL_PID} || EVAL_RC=$?
    _kill_monitor ${MON_EVAL}

    if [ ${EVAL_RC} -eq 0 ]; then
        step_ok "指标计算完成"
    else
        step_err "指标计算" "${METRIC_LOG}"; exit 1
    fi

    if [ "${NUM_SHARDS}" -gt 1 ]; then
        FILTERED_METRICS_FILE="${EVAL_DIR}/metrics/metrics_iou_gt_${FILTER_IOU_GT}_${SHARD_LABEL}.jsonl"
    else
        FILTERED_METRICS_FILE="${EVAL_DIR}/metrics/metrics_iou_gt_${FILTER_IOU_GT}.jsonl"
    fi

    step_start "构建 IoU>${FILTER_IOU_GT} 过滤软链接数据集"
    FILTER_LINK_LOG="${LOG_DIR}/filter_links_${LOG_SUFFIX}.log"
    (
        set -o pipefail
        link_filtered_shard "${FILTERED_METRICS_FILE}" "${FILTERED_DATA_DIR}" "${SHARD_LABEL}" "${FILTER_IOU_GT}" \
            2>&1 | _normalize_log_stream > "${FILTER_LINK_LOG}"
    ) &
    FILTER_PID=$!
    _monitor_progress_log "${FILTER_LINK_LOG}" "filter" "${FILTER_PID}" &
    MON_FILTER=$!
    FILTER_RC=0
    wait ${FILTER_PID} || FILTER_RC=$?
    _kill_monitor ${MON_FILTER}
    if [ ${FILTER_RC} -eq 0 ]; then
        step_ok "过滤软链接完成: ${FILTERED_DATA_DIR}"
    else
        step_err "过滤软链接" "${FILTER_LINK_LOG}"; exit 1
    fi
    FILTERED_MANIFEST_FILE="${FILTERED_DATA_DIR}/eval/metrics/metrics_iou_gt_${FILTER_IOU_GT}_${SHARD_LABEL}.jsonl"

    step_start "生成 ignore mask"
    IGNORE_LOG="${LOG_DIR}/seg_ignore_mask_${LOG_SUFFIX}.log"
    (
        set -o pipefail
        generate_ignore_mask_shard "${FILTERED_MANIFEST_FILE}" "${FILTERED_DATA_DIR}" "${EVAL_DIR}/seg_ignore_mask" \
            2>&1 | _normalize_log_stream > "${IGNORE_LOG}"
    ) &
    IGNORE_PID=$!
    _monitor_progress_log "${IGNORE_LOG}" "ignore-mask" "${IGNORE_PID}" &
    MON_IGNORE=$!
    IGNORE_RC=0
    wait ${IGNORE_PID} || IGNORE_RC=$?
    _kill_monitor ${MON_IGNORE}
    if [ ${IGNORE_RC} -eq 0 ]; then
        step_ok "ignore mask 完成: ${EVAL_DIR}/seg_ignore_mask → ${FILTERED_DATA_DIR}/seg_ignore_mask"
    else
        step_err "ignore mask" "${IGNORE_LOG}"; exit 1
    fi
else
    printf "\n\033[1;36mℹ RUN_METRICS=0：本次只补分割，不计算指标。\033[0m\n"
fi

# ============================================================
# 总结
# ============================================================
TOTAL_SEC=$(( $(date +%s) - PIPELINE_START ))
printf "\n\033[1;32m╔══════════════════════════════════════════╗\033[0m\n"
printf "\033[1;32m║  ✔ Pipeline 完成!  总耗时 %02d:%02d           ║\033[0m\n" \
    $((TOTAL_SEC/60)) $((TOTAL_SEC%60))
printf "\033[1;32m╠══════════════════════════════════════════╣\033[0m\n"
echo   "  metrics  : ${EVAL_DIR}/metrics/metrics.jsonl"
if [ "${NUM_SHARDS}" -gt 1 ]; then
    echo "  shard指标: ${EVAL_DIR}/metrics/metrics_${SHARD_LABEL}.jsonl"
    echo "  IoU筛选 : ${EVAL_DIR}/metrics/metrics_iou_gt_${FILTER_IOU_GT}_${SHARD_LABEL}.jsonl"
fi
if [ "${RUN_METRICS}" -eq 1 ]; then
    echo "  过滤目录 : ${FILTERED_DATA_DIR}"
    echo "  ignore  : ${EVAL_DIR}/seg_ignore_mask (linked to ${FILTERED_DATA_DIR}/seg_ignore_mask)"
fi
echo   "  主日志   : ${MAIN_LOG}"
echo   "  详细日志 : ${MASK_LOG}, ${GEN_LOG}"
printf "\033[1;32m╚══════════════════════════════════════════╝\033[0m\n\n"
