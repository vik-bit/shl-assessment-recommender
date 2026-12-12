#!/usr/bin/env bash
#
# validate_submission.sh: pre-submission check for the SHL recommender assignment.
#
# Verifies your repository against CONTRACT.md: static repo checks, docker build,
# container startup with injected env vars, /health, and the shape of POST /chat.
#
# It NEVER calls an LLM. The container is started with a dummy API key and an
# unreachable OPENAI_BASE_URL, and /chat only receives malformed requests that
# a correct server rejects before reaching any model. Passing this script means
# your submission is *evaluable*, not that it is *good*.
#
# Requires: bash, docker, curl, jq

set -uo pipefail

# ---------------------------------------------------------------- settings ---
CONTAINER_PORT="${CONTAINER_PORT:-8937}"   # deliberately not 8000: catches hardcoded ports
HOST_PORT="${HOST_PORT:-}"                 # random free port if empty
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-120}"    # seconds, per CONTRACT.md
CHAT_TIMEOUT=30                            # seconds, per CONTRACT.md
MEMORY_LIMIT="${MEMORY_LIMIT:-4g}"
CPU_LIMIT="${CPU_LIMIT:-2}"
MAX_IMAGE_GB="${MAX_IMAGE_GB:-5}"
PLATFORM="linux/amd64"

DUMMY_KEY="dummy-key-for-validation-only"
DUMMY_BASE_URL="http://127.0.0.1:9/v1"     # port 9 (discard): connection refused immediately

EXPECTED_ENV_KEYS="OPENAI_API_KEY OPENAI_BASE_URL PORT"

# Retrieval stack, per CONTRACT.md section 5
EMBEDDING_MODEL="text-embedding-3-small"
EMBEDDING_MAX_DIM=1536   # text-embedding-3-small default; the dimensions parameter may shorten it
MAX_INDEX_MB=50
BUILD_INDEX_SCRIPT="scripts/build_index.py"

# -------------------------------------------------------------------- args ---
REPO_DIR=""
BASE_URL=""
KEEP=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --repo DIR    Repository to check (default: git root of the current directory)
  --url URL     Skip docker build/run and check an already-running server,
                e.g. --url http://localhost:8000
                Start that server with a DUMMY OPENAI_API_KEY so that nothing
                can ever reach a real model.
  --keep        Keep the container and image after the run (for debugging)
  -h, --help    Show this help

Environment overrides:
  CONTAINER_PORT (default 8937)  HOST_PORT (default random)
  HEALTH_TIMEOUT (default 120)   MEMORY_LIMIT (default 4g)  CPU_LIMIT (default 2)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO_DIR="${2:-}"; shift 2 ;;
    --url)  BASE_URL="${2:-}"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$REPO_DIR" ]; then
  REPO_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
fi
REPO_DIR="$(cd "$REPO_DIR" 2>/dev/null && pwd)" || { echo "Repo dir not found" >&2; exit 2; }
BASE_URL="${BASE_URL%/}"

# ------------------------------------------------------------------ output ---
if [ -t 1 ]; then
  C_RED=$'\033[31m'; C_GRN=$'\033[32m'; C_YEL=$'\033[33m'; C_DIM=$'\033[2m'; C_BLD=$'\033[1m'; C_RST=$'\033[0m'
else
  C_RED=""; C_GRN=""; C_YEL=""; C_DIM=""; C_BLD=""; C_RST=""
fi

N_PASS=0; N_FAIL=0; N_WARN=0
pass()    { N_PASS=$((N_PASS+1)); echo "  ${C_GRN}PASS${C_RST}  $*"; }
fail()    { N_FAIL=$((N_FAIL+1)); echo "  ${C_RED}FAIL${C_RST}  $*"; }
warn()    { N_WARN=$((N_WARN+1)); echo "  ${C_YEL}WARN${C_RST}  $*"; }
info()    { echo "  ${C_DIM}info${C_RST}  $*"; }
detail()  { sed 's/^/        | /'; }
section() { echo; echo "${C_BLD}== $* ==${C_RST}"; }

LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/validate_submission.XXXXXX")"
TAG="validate-$(date +%s)-$$"
IMAGE="shl-submission-check:${TAG}"
CONTAINER="shl-submission-check-${TAG}"
STARTED_CONTAINER=0
BUILT_IMAGE=0

cleanup() {
  if [ "$KEEP" -eq 0 ]; then
    [ "$STARTED_CONTAINER" -eq 1 ] && docker rm -f "$CONTAINER" >/dev/null 2>&1
    [ "$BUILT_IMAGE" -eq 1 ] && docker rmi -f "$IMAGE" >/dev/null 2>&1
  fi
}
trap cleanup EXIT
trap 'echo; echo "Interrupted."; exit 130' INT TERM

summary_and_exit() {
  section "Summary"
  echo "  ${C_GRN}${N_PASS} passed${C_RST}, ${C_RED}${N_FAIL} failed${C_RST}, ${C_YEL}${N_WARN} warnings${C_RST}"
  echo "  Logs: $LOG_DIR"
  if [ "$KEEP" -eq 1 ] && [ "$STARTED_CONTAINER" -eq 1 ]; then
    echo "  Kept container: $CONTAINER   image: $IMAGE"
  fi
  echo
  if [ "$N_FAIL" -gt 0 ]; then
    echo "  ${C_RED}${C_BLD}NOT READY${C_RST}: fix the failures above before submitting."
    exit 1
  fi
  echo "  ${C_GRN}${C_BLD}READY${C_RST}: your submission meets the infrastructure contract."
  echo "  ${C_DIM}(This does not evaluate recommendation quality.)${C_RST}"
  exit 0
}

# --------------------------------------------------------------- tooling -----
section "Prerequisites"
need() { command -v "$1" >/dev/null 2>&1 || { fail "'$1' is not installed ($2)"; return 1; }; }
TOOLS_OK=1; DOCKER_OK=1
need curl "required" || TOOLS_OK=0
need jq   "required: https://jqlang.github.io/jq/download/" || TOOLS_OK=0
[ "$TOOLS_OK" -eq 1 ] || summary_and_exit
pass "curl and jq available"
if [ -z "$BASE_URL" ]; then
  if ! need docker "required: https://docs.docker.com/get-docker/"; then
    DOCKER_OK=0
  elif ! docker info >/dev/null 2>&1; then
    fail "docker is installed but the daemon is not reachable (is Docker running? permissions?)"
    DOCKER_OK=0
  else
    pass "docker daemon reachable"
  fi
fi
info "repo: $REPO_DIR"

# ---------------------------------------------------------- static checks ----
section "Repository"

if [ -f "$REPO_DIR/Dockerfile" ]; then
  pass "Dockerfile present at repo root"
else
  fail "Dockerfile missing at repo root"
fi

ENV_EXAMPLE="$REPO_DIR/.env.example"
if [ ! -f "$ENV_EXAMPLE" ]; then
  fail ".env.example missing at repo root"
else
  found_keys="$(grep -E '^[[:space:]]*(export[[:space:]]+)?[A-Za-z_][A-Za-z0-9_]*[[:space:]]*=' "$ENV_EXAMPLE" \
               | sed -E 's/^[[:space:]]*(export[[:space:]]+)?//; s/[[:space:]]*=.*$//' | sort -u | tr '\n' ' ')"
  missing=""; extra=""
  for k in $EXPECTED_ENV_KEYS; do
    case " $found_keys " in *" $k "*) ;; *) missing="$missing $k" ;; esac
  done
  for k in $found_keys; do
    case " $EXPECTED_ENV_KEYS " in *" $k "*) ;; *) extra="$extra $k" ;; esac
  done
  if [ -z "$missing" ] && [ -z "$extra" ]; then
    pass ".env.example declares exactly: $EXPECTED_ENV_KEYS"
  else
    [ -n "$missing" ] && fail ".env.example is missing:$missing"
    [ -n "$extra" ]   && fail ".env.example has variables we will not provide:$extra"
  fi
  if grep -qE '^[[:space:]]*(export[[:space:]]+)?OPENAI_API_KEY[[:space:]]*=[[:space:]]*["'\'']?[A-Za-z0-9_-]{16,}' "$ENV_EXAMPLE"; then
    fail ".env.example contains what looks like a real OPENAI_API_KEY; leave it empty"
  fi
fi

if git -C "$REPO_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  tracked_env="$(git -C "$REPO_DIR" ls-files | grep -E '(^|/)\.env$' || true)"
  if [ -n "$tracked_env" ]; then
    fail ".env is committed to git (remove it and rotate the key):"
    echo "$tracked_env" | detail
  else
    pass "no .env file tracked by git"
  fi
  # Report file:line only, never the matched secret itself.
  secret_hits="$(git -C "$REPO_DIR" grep -nIE 'sk-(proj-|ant-)?[A-Za-z0-9_-]{20,}' 2>/dev/null \
                 | cut -d: -f1,2 || true)"
  if [ -n "$secret_hits" ]; then
    fail "possible API keys in tracked files (file:line):"
    echo "$secret_hits" | head -20 | detail
  else
    pass "no API keys found in tracked files"
  fi
  untracked_needed="$(git -C "$REPO_DIR" ls-files --others --exclude-standard -- Dockerfile .env.example 2>/dev/null || true)"
  if [ -n "$untracked_needed" ]; then
    warn "not committed yet (we only see what is pushed):"
    echo "$untracked_needed" | detail
  fi
  if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    warn "working tree has uncommitted changes; this run checks local files, we evaluate what is pushed"
  fi
else
  warn "not a git repository; skipped git checks (we will clone your repo, so commit and push)"
fi

if [ -f "$REPO_DIR/.dockerignore" ] && grep -qE '^[[:space:]]*/?\.env[[:space:]]*$' "$REPO_DIR/.dockerignore"; then
  pass ".dockerignore excludes .env"
else
  warn ".dockerignore does not exclude .env; a local .env could be baked into your image"
fi

# ------------------------------------------------------- retrieval stack -----
# CONTRACT.md section 5: embedded Chroma + text-embedding-3-small, optional committed index.
section "Retrieval stack (Chroma + $EMBEDDING_MODEL)"

IS_GIT=0
git -C "$REPO_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1 && IS_GIT=1

# Files we will see after cloning (tracked files), or everything outside venvs if not a git repo.
repo_files() {
  if [ "$IS_GIT" -eq 1 ]; then
    git -C "$REPO_DIR" ls-files
  else
    (cd "$REPO_DIR" && find . -type f \
       -not -path './.git/*' -not -path './.venv/*' -not -path './venv/*' \
       -not -path './node_modules/*' -not -path '*/__pycache__/*' | sed 's|^\./||')
  fi
}
# py_grep ERE -> "file:line" for matches in Python source files (never prints the matched text).
py_grep() {
  if [ "$IS_GIT" -eq 1 ]; then
    git -C "$REPO_DIR" grep -nIE "$1" -- '*.py' 2>/dev/null | cut -d: -f1,2
  else
    (cd "$REPO_DIR" && grep -rnIE --include='*.py' --exclude-dir=.venv --exclude-dir=venv \
       --exclude-dir=.git --exclude-dir=node_modules "$1" . 2>/dev/null | sed 's|^\./||' | cut -d: -f1,2)
  fi
}

ALL_FILES="$(repo_files)"
DEP_FILES="$(echo "$ALL_FILES" | grep -E '(^|/)(requirements[^/]*\.txt|pyproject\.toml|Pipfile|setup\.py|setup\.cfg)$' || true)"
LOCK_FILES="$(echo "$ALL_FILES" | grep -E '(^|/)(uv\.lock|poetry\.lock|Pipfile\.lock)$' || true)"
dep_grep() { # ERE -> matching "file:line" across dependency files (case-insensitive)
  [ -n "$DEP_FILES" ] || return 0
  echo "$DEP_FILES" | while IFS= read -r f; do
    grep -niE "$1" "$REPO_DIR/$f" 2>/dev/null | cut -d: -f1 | sed "s|^|$f:|"
  done
}

# Vector search is optional. Chroma rules apply only if the submission uses Chroma; other stores and
# local embedding models are never allowed.
CHROMA_INDEX_FILES="$(echo "$ALL_FILES" | grep -E '(^|/)chroma\.sqlite3$' || true)"
USES_CHROMA=0
if [ -n "$(dep_grep '(^|["'\'' ,\[])chromadb(-client)?([^a-z0-9_-]|$)')" ] \
   || [ -n "$(py_grep '^[[:space:]]*(import|from)[[:space:]]+chromadb([[:space:].]|$)')" ] \
   || [ -n "$CHROMA_INDEX_FILES" ]; then
  USES_CHROMA=1
fi

# 1. no other vector stores or local embedding models
OTHER_VS_DEPS='(^|["'\'' ,\[])(faiss(-cpu|-gpu)?|pinecone(-client)?|qdrant-client|weaviate-client|lancedb|pymilvus|milvus-lite|pgvector|hnswlib|annoy|usearch|sentence-transformers|fastembed)([^a-z0-9_-]|$)'
OTHER_VS_IMPORTS='^[[:space:]]*(import|from)[[:space:]]+(faiss|pinecone|qdrant_client|weaviate|lancedb|pymilvus|pgvector|hnswlib|annoy|usearch|sentence_transformers|fastembed)([[:space:].]|$)'
hits="$( { dep_grep "$OTHER_VS_DEPS"; py_grep "$OTHER_VS_IMPORTS"; } | sort -u)"
if [ -n "$hits" ]; then
  fail "vector stores other than Chroma and local embedding models are not allowed (file:line):"
  echo "$hits" | head -20 | detail
else
  pass "no vector store other than Chroma and no local embedding model"
fi

# 2. embeddings, if any: only our model, never Chroma's built-in embedder
hits="$(py_grep 'DefaultEmbeddingFunction|ONNXMiniLM|SentenceTransformerEmbeddingFunction|HuggingFaceEmbeddingFunction')"
if [ -n "$hits" ]; then
  fail "Chroma's built-in/local embedding functions are not allowed; use $EMBEDDING_MODEL via OPENAI_BASE_URL (file:line):"
  echo "$hits" | head -10 | detail
fi
hits="$(py_grep 'text-embedding-3-large|text-embedding-ada-002')"
if [ -n "$hits" ]; then
  fail "only $EMBEDDING_MODEL is allowed for embeddings (file:line):"
  echo "$hits" | head -10 | detail
fi

if [ "$USES_CHROMA" -eq 0 ]; then
  info "Chroma not used: no vector search, which is fine (Chroma checks skipped)"
else
  # 3. chromadb declared and pinned
  if [ -n "$(dep_grep '(^|["'\'' ,\[])chromadb-client([^a-z0-9_-]|$)')" ]; then
    fail "'chromadb-client' is the HTTP-only client; use the full 'chromadb' package in embedded mode"
  fi
  if [ -z "$(dep_grep '(^|["'\'' ,\[])chromadb([^a-z0-9_-]|$)')" ]; then
    fail "Chroma is used but chromadb is not declared in requirements.txt or pyproject.toml"
  elif [ -n "$(dep_grep '(^|["'\'' ,\[])chromadb[[:space:]]*==[[:space:]]*[0-9]')" ]; then
    pass "chromadb declared with an exact version pin"
  elif [ -n "$LOCK_FILES" ] && grep -qiE '^name = "chromadb"' $(echo "$LOCK_FILES" | sed "s|^|$REPO_DIR/|") 2>/dev/null; then
    pass "chromadb declared and pinned by a lock file"
  else
    fail "chromadb is not pinned to an exact version (use chromadb==X.Y.Z)"
  fi

  # 4. embedded client only
  hits="$(py_grep '(^|[^A-Za-z0-9_])(Async)?HttpClient\(|(^|[^A-Za-z0-9_])CloudClient\(')"
  if [ -n "$hits" ]; then
    fail "Chroma must run embedded; HttpClient/AsyncHttpClient/CloudClient found (file:line):"
    echo "$hits" | head -10 | detail
  fi
  if [ -n "$(py_grep 'PersistentClient\(|EphemeralClient\(|chromadb\.Client\(')" ]; then
    pass "embedded Chroma client found (PersistentClient / EphemeralClient)"
  else
    fail "no embedded Chroma client found in Python code (chromadb.PersistentClient or chromadb.EphemeralClient)"
  fi

  if [ -n "$(py_grep "$EMBEDDING_MODEL")" ]; then
    pass "$EMBEDDING_MODEL referenced in code"
  else
    warn "$EMBEDDING_MODEL not found in Python code; embeddings must use exactly this model"
  fi

  # 5. telemetry off
  if [ -n "$(py_grep 'anonymized_telemetry[[:space:]]*=[[:space:]]*False')" ] \
     || grep -qiE 'ANONYMIZED_TELEMETRY[= ]+"?false' "$REPO_DIR/Dockerfile" 2>/dev/null; then
    pass "Chroma telemetry disabled"
  else
    warn "Chroma telemetry not disabled; use Settings(anonymized_telemetry=False)"
  fi
fi

# 6. committed index (optional): see CONTRACT.md section 5, option A
INDEX_DIR=""
index_files="$CHROMA_INDEX_FILES"
n_index="$(echo "$index_files" | grep -c . || true)"
if [ "$n_index" -eq 0 ]; then
  if [ "$USES_CHROMA" -eq 1 ]; then
    info "no committed Chroma index: your service must build it at startup (option B)"
    info "this validator has no working LLM, so /health must come up even if that build fails"
  fi
elif [ "$n_index" -gt 1 ]; then
  fail "more than one committed Chroma index; commit exactly one PersistentClient directory:"
  echo "$index_files" | detail
else
  INDEX_DIR="$(dirname "$index_files")"
  info "committed Chroma index: $INDEX_DIR/"

  # whole directory committed?
  if [ "$IS_GIT" -eq 1 ]; then
    not_tracked="$(git -C "$REPO_DIR" ls-files --others -- "$INDEX_DIR" 2>/dev/null || true)"
    if [ -n "$not_tracked" ]; then
      fail "files in the index directory are not committed (check .gitignore; we clone your repo):"
      echo "$not_tracked" | head -10 | detail
    else
      pass "whole index directory is committed"
    fi
  fi

  # size
  total=0
  while IFS= read -r f; do
    [ -f "$REPO_DIR/$f" ] && total=$(( total + $(wc -c < "$REPO_DIR/$f") ))
  done <<EOF
$(echo "$ALL_FILES" | grep -E "^$(printf '%s' "$INDEX_DIR" | sed 's/[.[\*^$]/\\&/g')/" || true)
EOF
  size_mb="$(awk -v b="$total" 'BEGIN{printf "%.1f", b/1024/1024}')"
  if [ "$total" -gt $(( MAX_INDEX_MB * 1024 * 1024 )) ]; then
    fail "index directory is ${size_mb} MB (limit ${MAX_INDEX_MB} MB)"
  else
    pass "index directory is ${size_mb} MB"
  fi

  # embedding model and dimensions: declared in collection metadata vs. Chroma's stored dimension
  meta() { echo "IFNULL((SELECT COALESCE(m.str_value, CAST(m.int_value AS TEXT)) FROM collection_metadata m WHERE m.collection_id = c.id AND m.key = '$1'),'')"; }
  count_in() { echo "(SELECT COUNT(*) FROM embeddings e JOIN segments s ON s.id = e.segment_id ${1:-} WHERE s.collection = c.id ${2:-})"; }
  IDX_SQL="SELECT c.name, IFNULL(c.dimension,''), $(meta embedding_model), $(meta embedding_dimensions), $(count_in), $(count_in "JOIN embedding_metadata em ON em.id = e.id" "AND em.key = 'chroma:document'") FROM collections c;"
  idx_db="$REPO_DIR/$index_files"
  if command -v sqlite3 >/dev/null 2>&1; then
    collections="$(sqlite3 -readonly -separator '|' "$idx_db" "$IDX_SQL" 2>/dev/null)"; rc=$?
  elif command -v python3 >/dev/null 2>&1; then
    collections="$(python3 -I -c '
import sqlite3, sys
db = sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True)
for row in db.execute(sys.argv[2]):
    print("|".join(str(v) for v in row))
' "$idx_db" "$IDX_SQL" 2>/dev/null)"; rc=$?
  else
    collections=""; rc=127
  fi
  if [ "$rc" -eq 127 ]; then
    warn "install sqlite3 or python3 to check the index's embedding model and dimensions"
  elif [ "$rc" -ne 0 ] || [ -z "$collections" ]; then
    fail "could not read any collection from $index_files (is it a complete Chroma directory?)"
  else
    bad=0
    while IFS='|' read -r cname cdim cmodel cdecl crecords cdocs; do
      [ -n "$cname" ] || continue
      if [ "${crecords:-0}" -eq 0 ]; then
        fail "collection '$cname' is empty in the committed index"; bad=1
      elif [ "${cdocs:-0}" -ne "$crecords" ]; then
        fail "collection '$cname': only ${cdocs:-0} of $crecords records store their embedded text as the document (documents=...)"; bad=1
      fi
      if ! [[ "$cdecl" =~ ^[0-9]+$ ]]; then
        fail "collection '$cname' metadata embedding_dimensions is '${cdecl:-missing}' (expected an integer, e.g. $EMBEDDING_MAX_DIM)"; bad=1
      elif [ "$cdecl" != "$cdim" ]; then
        fail "collection '$cname' declares embedding_dimensions=$cdecl but stores ${cdim:-unknown}-dimensional vectors"; bad=1
      elif [ "$cdim" -lt 1 ] || [ "$cdim" -gt "$EMBEDDING_MAX_DIM" ]; then
        fail "collection '$cname' has $cdim dimensions; $EMBEDDING_MODEL supports 1 to $EMBEDDING_MAX_DIM"; bad=1
      fi
      if [ "$cmodel" != "$EMBEDDING_MODEL" ]; then
        fail "collection '$cname' metadata embedding_model is '${cmodel:-missing}' (expected \"$EMBEDDING_MODEL\")"; bad=1
      fi
    done <<EOF
$collections
EOF
    [ "$bad" -eq 0 ] && pass "collections declare $EMBEDDING_MODEL, store documents, and their dimensions match: $(echo "$collections" | cut -d'|' -f1,2 | tr '|' '=' | paste -sd ' ' -)"
  fi

  # rebuild script
  if echo "$ALL_FILES" | grep -qx "$BUILD_INDEX_SCRIPT"; then
    pass "$BUILD_INDEX_SCRIPT present to rebuild the committed index"
  else
    fail "a committed index needs $BUILD_INDEX_SCRIPT that rebuilds it from the catalog"
  fi
fi

# ----------------------------------------------------------- docker phase ----
if [ -z "$BASE_URL" ]; then
  if [ ! -f "$REPO_DIR/Dockerfile" ] || [ "$DOCKER_OK" -ne 1 ]; then
    info "skipping docker build and runtime checks (see failures above)"
    summary_and_exit
  fi

  section "Docker build ($PLATFORM)"
  info "building $IMAGE (log: $LOG_DIR/build.log)"
  t0=$(date +%s)
  if docker build --platform "$PLATFORM" -t "$IMAGE" "$REPO_DIR" >"$LOG_DIR/build.log" 2>&1; then
    BUILT_IMAGE=1
    pass "image built in $(( $(date +%s) - t0 ))s"
  else
    fail "docker build failed after $(( $(date +%s) - t0 ))s; last lines:"
    tail -25 "$LOG_DIR/build.log" | detail
    summary_and_exit
  fi
  size_bytes="$(docker image inspect -f '{{.Size}}' "$IMAGE" 2>/dev/null || echo 0)"
  size_gb="$(awk -v b="$size_bytes" 'BEGIN{printf "%.2f", b/1024/1024/1024}')"
  if awk -v s="$size_gb" -v m="$MAX_IMAGE_GB" 'BEGIN{exit !(s>m)}'; then
    warn "image is ${size_gb} GB (limit ${MAX_IMAGE_GB} GB)"
  else
    pass "image size ${size_gb} GB"
  fi
  if [ -n "$INDEX_DIR" ]; then
    in_image="$(docker run --rm --platform "$PLATFORM" --entrypoint find "$IMAGE" / -xdev -name chroma.sqlite3 2>/dev/null | head -5)"
    if [ -n "$in_image" ]; then
      pass "committed Chroma index is in the image ($(echo "$in_image" | head -1))"
    elif docker run --rm --platform "$PLATFORM" --entrypoint find "$IMAGE" --version >/dev/null 2>&1; then
      fail "committed Chroma index ($INDEX_DIR/) is not in the image; check .dockerignore and your COPY lines"
    else
      warn "could not look inside the image ('find' not available); make sure $INDEX_DIR/ is copied in"
    fi
  fi

  section "Container startup"
  if [ -z "$HOST_PORT" ]; then
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      HOST_PORT=$(( 20000 + RANDOM % 20000 ))
      curl -s -o /dev/null --max-time 1 "http://127.0.0.1:$HOST_PORT" 2>/dev/null || break
    done
  fi
  BASE_URL="http://127.0.0.1:$HOST_PORT"
  info "PORT=$CONTAINER_PORT inside container, mapped to $BASE_URL"
  info "OPENAI_API_KEY=<dummy>, OPENAI_BASE_URL=$DUMMY_BASE_URL (no LLM is reachable)"
  if docker run -d --name "$CONTAINER" --platform "$PLATFORM" \
        -e OPENAI_API_KEY="$DUMMY_KEY" \
        -e OPENAI_BASE_URL="$DUMMY_BASE_URL" \
        -e PORT="$CONTAINER_PORT" \
        -p "127.0.0.1:$HOST_PORT:$CONTAINER_PORT" \
        --memory "$MEMORY_LIMIT" --cpus "$CPU_LIMIT" \
        "$IMAGE" >"$LOG_DIR/run.log" 2>&1; then
    STARTED_CONTAINER=1
    pass "container started (limits: $CPU_LIMIT CPU, $MEMORY_LIMIT RAM)"
  else
    fail "docker run failed:"
    tail -10 "$LOG_DIR/run.log" | detail
    summary_and_exit
  fi
fi

container_running() {
  [ "$STARTED_CONTAINER" -eq 1 ] || return 0
  [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = "true" ]
}
dump_container_logs() {
  [ "$STARTED_CONTAINER" -eq 1 ] || return 0
  docker logs "$CONTAINER" >"$LOG_DIR/container.log" 2>&1
  echo "        container logs (last 25 lines; full: $LOG_DIR/container.log):"
  tail -25 "$LOG_DIR/container.log" | detail
}

# ------------------------------------------------------------- HTTP phase ----
# req METHOD PATH [BODY]  -> sets HTTP_CODE, HTTP_TIME, HTTP_BODY (file)
REQ_N=0
req() {
  REQ_N=$((REQ_N+1))
  HTTP_BODY="$LOG_DIR/resp_${REQ_N}.txt"
  local out
  if [ $# -ge 3 ]; then
    out="$(curl -s -X "$1" -H 'Content-Type: application/json' --data-binary "$3" \
           -o "$HTTP_BODY" -w '%{http_code} %{time_total}' --max-time $((CHAT_TIMEOUT+5)) "$BASE_URL$2" 2>/dev/null)"
  else
    out="$(curl -s -X "$1" -o "$HTTP_BODY" -w '%{http_code} %{time_total}' \
           --max-time $((CHAT_TIMEOUT+5)) "$BASE_URL$2" 2>/dev/null)"
  fi
  HTTP_CODE="${out%% *}"; HTTP_TIME="${out##* }"
  [ -n "$HTTP_CODE" ] || HTTP_CODE="000"
  [ -n "$HTTP_TIME" ] || HTTP_TIME="0"
}
slow() { awk -v t="$HTTP_TIME" -v m="$CHAT_TIMEOUT" 'BEGIN{exit !(t>m)}'; }
is_4xx() { case "$1" in 4??) return 0 ;; *) return 1 ;; esac; }

section "GET /health"
if [ "$STARTED_CONTAINER" -eq 1 ]; then limit="$HEALTH_TIMEOUT"; else limit=10; fi
t0=$(date +%s); healthy=0
while :; do
  if ! container_running; then
    fail "container exited during startup (exit code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER" 2>/dev/null))"
    dump_container_logs
    summary_and_exit
  fi
  req GET /health
  [ "$HTTP_CODE" = "200" ] && { healthy=1; break; }
  [ $(( $(date +%s) - t0 )) -ge "$limit" ] && break
  sleep 2
done
elapsed=$(( $(date +%s) - t0 ))

if [ "$healthy" -ne 1 ]; then
  fail "/health did not return 200 within ${limit}s (last status: $HTTP_CODE)"
  if [ "$STARTED_CONTAINER" -eq 1 ]; then
    echo "        Is the server listening on 0.0.0.0:\$PORT (here PORT=$CONTAINER_PORT)? A hardcoded 8000 fails this."
    echo "        Does startup depend on reaching the LLM? This check runs with a dummy key and no reachable LLM."
    dump_container_logs
  fi
  summary_and_exit
fi
pass "/health returned 200 after ~${elapsed}s"
if jq -e '.status == "ok"' "$HTTP_BODY" >/dev/null 2>&1; then
  pass '/health body has {"status": "ok"}'
  if ! jq -e 'keys == ["status"]' "$HTTP_BODY" >/dev/null 2>&1; then
    warn '/health body has keys besides "status" (allowed, but the spec is {"status": "ok"})'
  fi
else
  fail '/health body must be JSON {"status": "ok"}; got:'
  head -c 300 "$HTTP_BODY" | detail; echo
fi

section "POST /chat (contract shape, no LLM calls)"
req GET /chat
case "$HTTP_CODE" in
  405) pass "/chat route exists and does not accept GET (405)" ;;
  404) fail "/chat route not found (404); it must be POST /chat at the root path" ;;
  *)   warn "GET /chat returned $HTTP_CODE (expected 405 Method Not Allowed for a POST-only route)" ;;
esac

# Each of these should be rejected by request validation before any handler logic runs.
check_malformed() { # label body
  req POST /chat "$2"
  if is_4xx "$HTTP_CODE"; then
    pass "malformed request ($1) rejected with $HTTP_CODE"
  elif [ "$HTTP_CODE" = "000" ]; then
    fail "malformed request ($1): no response (timeout or connection dropped)"
  else
    warn "malformed request ($1) returned $HTTP_CODE; a 4xx is recommended (validate the request body)"
  fi
  if slow; then fail "response took ${HTTP_TIME}s (limit ${CHAT_TIMEOUT}s)"; fi
}
check_malformed "invalid JSON"              '{"messages": [ not json'
check_malformed "missing 'messages'"        '{}'
check_malformed "'messages' is not a list"  '{"messages": "hello"}'

if ! container_running; then
  fail "container crashed while handling requests"
  dump_container_logs
  summary_and_exit
fi
req GET /health
if [ "$HTTP_CODE" = "200" ]; then
  pass "service still healthy after malformed requests"
else
  fail "service unhealthy after malformed requests (/health -> $HTTP_CODE)"
  dump_container_logs
fi

# ----------------------------------------------------- OpenAPI (advisory) ----
section "OpenAPI schema (advisory)"
req GET /openapi.json
if [ "$HTTP_CODE" != "200" ] || ! jq -e '.paths' "$HTTP_BODY" >/dev/null 2>&1; then
  info "/openapi.json not available; skipping static schema checks"
  info "the response schema in CONTRACT.md section 4 is still mandatory"
else
  SPEC="$HTTP_BODY"
  # $ref resolver (handles pydantic v1 allOf-wrapping too).
  JQ_DEFS='. as $root
    | def r: if type == "object" and has("$ref") then
                 (.["$ref"] | ltrimstr("#/") | split("/")) as $p | $root | getpath($p) | r
             elif type == "object" and has("allOf") and (.allOf | length) == 1 then .allOf[0] | r
             else . end;'

  jq -e '.paths["/health"].get' "$SPEC" >/dev/null 2>&1 \
    && pass "GET /health documented" || warn "GET /health not found in OpenAPI paths"
  if ! jq -e '.paths["/chat"].post' "$SPEC" >/dev/null 2>&1; then
    warn "POST /chat not found in OpenAPI paths"
  else
    pass "POST /chat documented"

    req_props="$(jq -r "$JQ_DEFS"' .paths["/chat"].post.requestBody.content["application/json"].schema // {} | r
                 | (.properties // {}) | keys | join(" ")' "$SPEC" 2>/dev/null)"
    case " $req_props " in
      *" messages "*) pass "request body has 'messages'" ;;
      *) warn "request schema does not declare 'messages' (found: ${req_props:-none})" ;;
    esac

    resp_props="$(jq -r "$JQ_DEFS"' .paths["/chat"].post.responses["200"].content["application/json"].schema // {} | r
                  | (.properties // {}) | keys | join(" ")' "$SPEC" 2>/dev/null)"
    if [ -z "$resp_props" ]; then
      warn "no response model declared for /chat; cannot check the response shape statically"
      echo "        (declare one, e.g. @app.post(\"/chat\", response_model=ChatResponse))"
    else
      if [ "$resp_props" = "end_of_conversation recommendations reply" ]; then
        pass "response has exactly: reply, recommendations, end_of_conversation"
      else
        warn "response properties are [$resp_props]; expected exactly [end_of_conversation recommendations reply]"
      fi
      rec_nullable="$(jq -r "$JQ_DEFS"' .paths["/chat"].post.responses["200"].content["application/json"].schema | r
                     | .properties.recommendations // {} | r
                     | ((.anyOf // .oneOf // []) | map(r) | any(.type == "null")) or (.nullable == true)' "$SPEC" 2>/dev/null)"
      [ "$rec_nullable" = "true" ] && warn "'recommendations' is nullable; it must always be an array ([] when empty)"
      item_props="$(jq -r "$JQ_DEFS"' .paths["/chat"].post.responses["200"].content["application/json"].schema | r
                   | .properties.recommendations // {} | r
                   | ([.] + (.anyOf // .oneOf // []) | map(r) | map(select(.type == "array")) | .[0].items // {}) | r
                   | (.properties // {}) | keys | join(" ")' "$SPEC" 2>/dev/null)"
      if [ "$item_props" = "name test_type url" ]; then
        pass "recommendation items have exactly: name, url, test_type"
      elif [ -n "$item_props" ]; then
        warn "recommendation item properties are [$item_props]; expected exactly [name test_type url]"
      fi
    fi
  fi
fi

if [ "$STARTED_CONTAINER" -eq 1 ]; then
  docker logs "$CONTAINER" >"$LOG_DIR/container.log" 2>&1
fi

summary_and_exit
