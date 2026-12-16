#!/bin/sh
# StrataMix P1.2 reproducible benchmark sweep: prefill 512/4096/32768 and decode 128.
#
# One process per prefill length, so a failure at a large context does not lose the smaller rows and each row
# has its own `strata.bench.v1` JSON record. P1.3's per-layer/device trace is opt-in with `--trace` (or
# STRATA_TRACE=1): it inserts a device sync around every layer, so traced throughput is diagnostic only.
#
# Examples:
#   bench/run.sh --model model.gguf --backend cuda --device 0,1
#   bench/run.sh --model model.gguf --backend hip --device 0 --out target/p1-bench/hip-rx9070xt
#   bench/run.sh --model model.gguf --device 0:hip --label hip-rx9070xt
#   bench/run.sh --model model.gguf --backend cuda --device 0:cuda,1:cuda --trace
#   bench/run.sh --model model.gguf --device 0:hip,1:cuda   # mixed HIP+CUDA spec (P3.1; not measured on hardware)
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
MODEL=
BACKEND=cuda
DEVICE=
DEVICE_SET=0
PP=512,4096,32768
TG=128
REPS=3
CTX=
OUT=
LABEL=
BIN=${STRATA_BIN:-$ROOT/target/release/rustingstrata} # repository-local target (see docs/BUILD-PATH.md)
TRACE=${STRATA_TRACE:-0}

usage() {
    cat <<'EOF'
usage: bench/run.sh --model MODEL.gguf [options]

Runs `rustingstrata bench` for prefill lengths 512,4096,32768 and decode 128.
  --model PATH       GGUF model (required)
  --backend NAME     default backend for bare entries: cuda (default), hip, or vulkan
  --device LIST      comma-separated entries INDEX or INDEX:BACKEND, such as 0, 0:hip,
                     0,1, 0:cuda,1:cuda or 0:hip,1:cuda (default: 0; a bare index inherits --backend;
                     HIP accepts one device per list; a mixed split may name one hip entry)
  --pp LIST          prefill lengths (default: 512,4096,32768)
  --tg N             decode tokens (default: 128)
  --reps N           repetitions per row (default: 3)
  --ctx N            context size (default: max prefill + tg)
  --out DIR          output directory (default: target/p1-bench/<label or backend-device>)
  --label NAME       subdirectory label under target/p1-bench
  --bin PATH         rustingstrata binary (default: $STRATA_BIN or target/release/rustingstrata)
  --trace            also write strata.trace.v1 per-layer/device traces (slows the run)
  --help             show this help
EOF
}

while [ $# -gt 0 ]; do
    case $1 in
        --model) [ $# -ge 2 ] || { echo "bench/run.sh: --model needs a value" >&2; exit 2; }; MODEL=$2; shift 2 ;;
        --model=*) MODEL=${1#*=}; shift ;;
        --backend) [ $# -ge 2 ] || { echo "bench/run.sh: --backend needs a value" >&2; exit 2; }; BACKEND=$2; shift 2 ;;
        --backend=*) BACKEND=${1#*=}; shift ;;
        --device) [ $# -ge 2 ] || { echo "bench/run.sh: --device needs a value" >&2; exit 2; }; DEVICE=$2; DEVICE_SET=1; shift 2 ;;
        --device=*) DEVICE=${1#*=}; DEVICE_SET=1; shift ;;
        --pp) [ $# -ge 2 ] || { echo "bench/run.sh: --pp needs a value" >&2; exit 2; }; PP=$2; shift 2 ;;
        --pp=*) PP=${1#*=}; shift ;;
        --tg) [ $# -ge 2 ] || { echo "bench/run.sh: --tg needs a value" >&2; exit 2; }; TG=$2; shift 2 ;;
        --tg=*) TG=${1#*=}; shift ;;
        --reps) [ $# -ge 2 ] || { echo "bench/run.sh: --reps needs a value" >&2; exit 2; }; REPS=$2; shift 2 ;;
        --reps=*) REPS=${1#*=}; shift ;;
        --ctx) [ $# -ge 2 ] || { echo "bench/run.sh: --ctx needs a value" >&2; exit 2; }; CTX=$2; shift 2 ;;
        --ctx=*) CTX=${1#*=}; shift ;;
        --out) [ $# -ge 2 ] || { echo "bench/run.sh: --out needs a value" >&2; exit 2; }; OUT=$2; shift 2 ;;
        --out=*) OUT=${1#*=}; shift ;;
        --label) [ $# -ge 2 ] || { echo "bench/run.sh: --label needs a value" >&2; exit 2; }; LABEL=$2; shift 2 ;;
        --label=*) LABEL=${1#*=}; shift ;;
        --bin) [ $# -ge 2 ] || { echo "bench/run.sh: --bin needs a value" >&2; exit 2; }; BIN=$2; shift 2 ;;
        --bin=*) BIN=${1#*=}; shift ;;
        --trace) TRACE=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "bench/run.sh: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[ -n "$MODEL" ] || { echo "bench/run.sh: --model is required" >&2; usage >&2; exit 2; }
[ -f "$MODEL" ] || { echo "bench/run.sh: no such model: $MODEL" >&2; exit 1; }
case $BACKEND in
    cuda|hip|vulkan) ;;
    *) echo "bench/run.sh: --backend must be cuda, hip, or vulkan (got '$BACKEND')" >&2; exit 2 ;;
esac
case $TRACE in 0|1) ;; *) echo "bench/run.sh: STRATA_TRACE must be 0 or 1" >&2; exit 2 ;; esac
case $TG in ''|*[!0-9]*) echo "bench/run.sh: --tg must be a positive integer" >&2; exit 2 ;; esac
case $REPS in ''|*[!0-9]*) echo "bench/run.sh: --reps must be a positive integer" >&2; exit 2 ;; esac
[ "$TG" -gt 0 ] && [ "$REPS" -gt 0 ] || { echo "bench/run.sh: --tg and --reps must be positive" >&2; exit 2; }
[ -n "$PP" ] || { echo "bench/run.sh: --pp must not be empty" >&2; exit 2; }

# Parse and validate the prefill list; remember its maximum for the default context.
MAX_PP=0
OLD_IFS=$IFS
IFS=,
for p in $PP; do
    IFS=$OLD_IFS
    case $p in ''|*[!0-9]*) echo "bench/run.sh: invalid prefill length '$p' in --pp '$PP'" >&2; exit 2 ;; esac
    [ "$p" -gt 0 ] || { echo "bench/run.sh: prefill length must be positive" >&2; exit 2; }
    if [ "$p" -gt "$MAX_PP" ]; then MAX_PP=$p; fi
    IFS=,
done
IFS=$OLD_IFS

if [ "$DEVICE_SET" -eq 0 ]; then
    case $BACKEND in
        cuda|hip|vulkan) DEVICE=0 ;;
    esac
fi
if [ -n "$DEVICE" ]; then
    case $DEVICE in
        *[!0-9a-zA-Z:,]*) echo "bench/run.sh: --device must be comma-separated INDEX or INDEX:BACKEND entries (got '$DEVICE')" >&2; exit 2 ;;
        ,*|*,|*,,*) echo "bench/run.sh: --device has an empty entry: '$DEVICE'" >&2; exit 2 ;;
    esac
    NDEV=0
    NHIP=0
    OLD_IFS=$IFS
    IFS=,
    for entry in $DEVICE; do
        IFS=$OLD_IFS
        case $entry in
            ''|*[!0-9a-zA-Z:]*) echo "bench/run.sh: invalid --device entry '$entry' in '$DEVICE'" >&2; exit 2 ;;
        esac
        idx=${entry%%:*}
        rest=${entry#*:}
        case $idx in ''|*[!0-9]*) echo "bench/run.sh: invalid GPU index in --device entry '$entry'" >&2; exit 2 ;; esac
        if [ "$idx" = "$entry" ]; then
            kind=
        else
            kind=$rest
            case $kind in cuda|hip|vulkan) ;; *) echo "bench/run.sh: unknown backend '$kind' in --device entry '$entry' (cuda, vulkan or hip)" >&2; exit 2 ;; esac
        fi
        resolved=${kind:-$BACKEND}
        if [ "$resolved" = hip ]; then NHIP=$((NHIP + 1)); fi
        NDEV=$((NDEV + 1))
        IFS=,
    done
    IFS=$OLD_IFS
    if [ "$NDEV" -gt 1 ] && [ "$NHIP" -gt 1 ]; then
        echo "bench/run.sh: the hip backend runs one device; a split needs at most one hip entry (such as 0:hip,1:cuda) (got '$DEVICE')" >&2
        exit 2
    fi
fi

if [ -z "$CTX" ]; then
    CTX=$((MAX_PP + TG))
fi
case $CTX in ''|*[!0-9]*) echo "bench/run.sh: --ctx must be a positive integer" >&2; exit 2 ;; esac
[ "$CTX" -gt 0 ] || { echo "bench/run.sh: --ctx must be positive" >&2; exit 2; }

if [ ! -f "$BIN" ] && [ -f "$BIN.exe" ]; then BIN=$BIN.exe; fi
[ -f "$BIN" ] || { echo "bench/run.sh: binary not found: $BIN (build with: cargo build --release --locked)" >&2; exit 1; }
[ -x "$BIN" ] || { echo "bench/run.sh: binary is not executable: $BIN" >&2; exit 1; }

if [ -z "$OUT" ]; then
    if [ -n "$LABEL" ]; then
        SLUG=$LABEL
    else
        SLUG=$BACKEND-${DEVICE:-default}
    fi
    SLUG=$(printf '%s' "$SLUG" | sed 's/[^A-Za-z0-9._-]/_/g')
    OUT=$ROOT/target/p1-bench/$SLUG
fi
mkdir -p "$OUT"
CMDS=$OUT/commands.txt
SUMMARY=$OUT/summary.tsv
: > "$CMDS"
printf 'pp\texit\tjson_schema\ttrace_schema\tlog\n' > "$SUMMARY"

validate_json() {
    f=$1
    if command -v jq >/dev/null 2>&1; then
        jq -e . "$f" >/dev/null 2>&1
        return $?
    fi
    if command -v python3 >/dev/null 2>&1; then
        python3 -c 'import json,sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$f" >/dev/null 2>&1
        return $?
    fi
    if command -v python >/dev/null 2>&1; then
        python -c 'import json,sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$f" >/dev/null 2>&1
        return $?
    fi
    echo "bench/run.sh: warning: jq/python not found; cannot validate $f" >&2
    return 0
}

TOTAL=0
FAIL=0
IFS=,
for p in $PP; do
    IFS=$OLD_IFS
    TOTAL=$((TOTAL + 1))
    JSON=$OUT/pp-$p.json
    TRACE_FILE=$OUT/pp-$p.trace.json
    LOG=$OUT/pp-$p.log
    rm -f "$JSON" "$TRACE_FILE"

    set -- bench --model "$MODEL" --gpu --backend "$BACKEND" --pp "$p" --tg "$TG" --reps "$REPS" --ctx "$CTX" --json-out "$JSON"
    if [ -n "$DEVICE" ]; then set -- "$@" --device "$DEVICE"; fi
    if [ "$TRACE" = 1 ]; then set -- "$@" --trace-json "$TRACE_FILE"; fi
    {
        printf '%s' "$BIN"
        for arg in "$@"; do printf ' %s' "$arg"; done
        printf '\n'
    } >> "$CMDS"

    set +e
    "$BIN" "$@" >"$LOG" 2>&1
    rc=$?
    set -e

    json_schema=missing
    trace_schema=missing
    row_failed=0
    if [ "$rc" -ne 0 ]; then
        row_failed=1
    fi
    if [ -s "$JSON" ]; then
        if validate_json "$JSON" && grep -q '"schema"[[:space:]]*:[[:space:]]*"strata.bench.v1"' "$JSON"; then
            json_schema=ok
        else
            json_schema=invalid
            row_failed=1
        fi
    else
        row_failed=1
    fi
    if [ "$TRACE" = 1 ]; then
        if [ -s "$TRACE_FILE" ]; then
            if validate_json "$TRACE_FILE" && grep -q '"schema"[[:space:]]*:[[:space:]]*"strata.trace.v1"' "$TRACE_FILE"; then
                trace_schema=ok
            else
                trace_schema=invalid
                row_failed=1
            fi
        else
            row_failed=1
        fi
    fi

    printf '%s\t%s\t%s\t%s\t%s\n' "$p" "$rc" "$json_schema" "$trace_schema" "$(basename "$LOG")" >> "$SUMMARY"
    if [ "$row_failed" -eq 0 ]; then
        echo "bench/run.sh: pp=$p tg=$TG ok"
    else
        FAIL=$((FAIL + 1))
        echo "bench/run.sh: pp=$p tg=$TG FAILED (exit $rc, json=$json_schema, trace=$trace_schema); see $LOG" >&2
    fi
    IFS=,
done
IFS=$OLD_IFS

echo "bench/run.sh: backend=$BACKEND device=${DEVICE:-default} model=$(basename "$MODEL") -> $OUT"
echo "bench/run.sh: $((TOTAL - FAIL))/$TOTAL row(s) ok; manifest $SUMMARY"
if [ "$FAIL" -ne 0 ]; then
    exit 1
fi
