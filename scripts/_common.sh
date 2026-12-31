# Shared by the scripts in this folder (sourced, not run): Python environment, key check, start of an episode.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

setup_env() {
    # .venv with the exact versions of requirements.txt; built on first use, rebuilt when requirements.txt changes
    if ! cmp -s requirements.txt .venv/requirements.installed; then
        local py=python3
        command -v python3.13 >/dev/null 2>&1 && py=python3.13
        "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
            echo "Python 3.11 or newer is needed (3.13 recommended); found: $("$py" --version 2>&1)" >&2; exit 1; }
        echo "Installing dependencies into .venv ..."
        "$py" -m venv .venv
        .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
        cp requirements.txt .venv/requirements.installed
    fi
    PY=.venv/bin/python
}

# need_key PROVIDER VARIABLE DOTENV_NAME: stop before anything is started when the credentials are missing
need_key() {
    if [ "$1" = bedrock ]; then need_aws; return; fi
    if [ -z "${!2:-}" ] && ! grep -qE "^[[:space:]]*$3[[:space:]]*=[[:space:]]*[^[:space:]]" .env 2>/dev/null; then
        echo "No API key: copy .env.example to .env and fill in $3, or export $2." >&2
        exit 1
    fi
}

# Amazon Bedrock: the AWS_... lines of .env are exported (variables already set win), then the usual AWS lookup is asked.
# With both kinds of credentials in .env the access key is used (boto3 alone would take the Bedrock API key).
need_aws() {
    local line name value both=
    if [ -f .env ]; then
        if grep -qE '^[[:space:]]*AWS_ACCESS_KEY_ID[[:space:]]*=[[:space:]]*[^[:space:]]' .env; then both=1; fi
        while IFS= read -r line || [ -n "$line" ]; do
            [[ $line =~ ^[[:space:]]*(AWS_[A-Z0-9_]+)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
            name=${BASH_REMATCH[1]} value=${BASH_REMATCH[2]}
            if [ -n "$both" ] && [ "$name" = AWS_BEARER_TOKEN_BEDROCK ]; then continue; fi
            value=${value%$'\r'}; value=${value%"${value##*[![:space:]]}"}
            value=${value#[\"\']}; value=${value%[\"\']}
            if [ -n "$value" ] && [ -z "${!name:-}" ]; then export "$name=$value"; fi
        done < .env
    fi
    [ -n "${AWS_BEARER_TOKEN_BEDROCK:-}" ] || "$PY" -c 'import boto3, sys; sys.exit(boto3.Session().get_credentials() is None)' || {
        echo "No AWS credentials: fill in AWS_BEARER_TOKEN_BEDROCK in .env, or set up the AWS CLI (aws configure)." >&2
        exit 1; }
}

# episode PACKAGE ARGS...: one episode. The simulator file check needs a git clone; without one it is skipped.
episode() {
    local package=$1; shift
    if [ "$(git rev-parse --show-prefix 2>/dev/null || echo none)" != "" ]; then
        echo "note: not a git clone, simulator file check skipped"
        set -- "$@" --no-selfcheck
    fi
    export PYTHONHASHSEED=0              # eval restarts itself without it, and a stop signal would miss the restarted run
    ${BACKGROUND:+exec} "$PY" -m "$package.eval" run "$@"
}

# Ctrl-C or a stop signal during several repeats: each one writes its row and ends, nothing goes on in the background
stop_all() {
    trap '' INT TERM HUP
    echo "stopping all repeats ..." >&2
    kill -TERM "${PIDS[@]}" 2>/dev/null || true
    wait "${PIDS[@]}" || true
    sleep 1
    kill "${READERS[@]}" 2>/dev/null || true
    rm -r "$PIPES"
    exit 130
}

# full_run PACKAGE CONFIG NAME [options]: 3 full episodes of world 39 at the same time, no spending cap.  The 3 have the
# same world and run seed and differ only in the repeat number (r0, r1, r2 in the folder names).
# --repeats N: N episodes instead of 3.  --rep K: only repeat K.  --replay-from (resume) is always one episode.
# Other options go to eval and come last, so they win (e.g. --world 40, --horizon 3, --out DIR).
full_run() {
    local package=$1 config=$2 name=$3; shift 3
    local repeats=3 one= out=results/$name
    local -a args; args=(--out "$out")
    while [ $# -gt 0 ]; do
        case $1 in
            --repeats) repeats=${2:-}; shift; [ $# -eq 0 ] || shift; continue ;;
            --repeats=*) repeats=${1#*=}; shift; continue ;;
            --rep|--rep=*|--repl*) one=1 ;;
            --out) out=${2:-} ;;
            --out=*) out=${1#*=} ;;
        esac
        args+=("$1"); shift
    done
    [[ $repeats =~ ^[1-9][0-9]*$ ]] || { echo "--repeats needs a whole number of 1 or more" >&2; exit 2; }
    if [ -n "$one" ]; then repeats=1; fi

    setup_env
    local model provider var dotenv
    read -r model provider var dotenv < <("$PY" -c 'import json, sys; m = json.load(open(sys.argv[1]))["model"]; print(m["id"], m.get("provider", "anthropic"), m.get("api_key_env", "-"), m.get("api_key_dotenv", "-"))' "$config")
    need_key "$provider" "$var" "$dotenv"
    echo "$(date '+%F %T') start: $name ($package, $model), $repeats episode(s); output in $out"
    set -- "$package" --world 39 --model "$model" --params "$config" "${args[@]}"
    if [ "$repeats" -eq 1 ]; then episode "$@"; return; fi

    local k pid failed=0 before=0
    if [ -f "$out/episodes.jsonl" ]; then before=$(wc -l < "$out/episodes.jsonl"); fi
    PIDS=() READERS=() PIPES=$(mktemp -d "${TMPDIR:-/tmp}/repeats.XXXXXX")
    trap stop_all INT TERM HUP
    for ((k = 0; k < repeats; k++)); do
        mkfifo "$PIPES/$k"               # the output of repeat k, shown with [rk] in front
        while IFS= read -r line; do echo "[r$k] $line"; done < "$PIPES/$k" &
        READERS+=($!)
        BACKGROUND=1 episode "$@" --rep "$k" > "$PIPES/$k" 2>&1 &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || failed=$((failed + 1)); done
    wait "${READERS[@]}"
    trap - INT TERM HUP
    rm -r "$PIPES"
    "$PY" - "$out/episodes.jsonl" "$before" <<'EOF'
import json, os, sys
path, before = sys.argv[1], int(sys.argv[2])
rows = [json.loads(x) for x in open(path, encoding='utf-8')][before:] if os.path.exists(path) else []
rows.sort(key=lambda r: r['rep'])
for r in rows:
    print('r%d  %s, stopped: %s, %s days, score %s, $%.2f' % (r['rep'], r['status'], r['stopped'], r['days_run'],
          'none' if r['score'] is None else format(r['score'], ',.0f'), r['usd'] or 0))
good = [r['score'] for r in rows if r['status'] == 'ok']
if good:
    print('mean score of %d finished: %s' % (len(good), format(sum(good) / len(good), ',.0f')))
EOF
    if [ "$failed" -gt 0 ]; then echo "$failed of $repeats episodes failed (see the lines above)" >&2; return 1; fi
}
