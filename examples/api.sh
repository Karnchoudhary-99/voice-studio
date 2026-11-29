#!/usr/bin/env bash
# Curl tour of the Voice Cloning Studio HTTP API.
#
# 1. In one terminal, start the server:
#      voice-studio serve --port 8000
# 2. In another, run this script:
#      bash examples/api.sh
#
# It uses the bundled sample WAVs in examples/samples/ and prints one
# line per endpoint. Base64 helpers: `base64 -w0` (GNU) or `base64 -b0`
# (macOS) — the script picks whichever works.
set -euo pipefail

BASE="${BASE_URL:-http://127.0.0.1:8000}"
SAMPLES="$(cd "$(dirname "$0")/samples" && pwd)"

if base64 -w0 /dev/null >/dev/null 2>&1; then B64="base64 -w0"; else B64="base64 -b0"; fi

echo "== GET /health =="
curl -s "$BASE/health"; echo

echo "== POST /v1/analyze =="
REF_B64="$($B64 "$SAMPLES/speaker-a-1.wav")"
PROFILE="$(curl -s -X POST "$BASE/v1/analyze" \
  -H 'Content-Type: application/json' \
  -d "{\"wav_base64\": \"$REF_B64\", \"name\": \"alice\"}")"
echo "$PROFILE" | python3 -c "import json,sys; d=json.load(sys.stdin); print('alice:', round(d['profile']['mean_f0']), 'Hz,', d['n_frames'], 'frames')"

echo "== POST /v1/voices (save alice) =="
curl -s -X POST "$BASE/v1/voices" \
  -H 'Content-Type: application/json' \
  -d "{\"profile\": $(echo "$PROFILE" | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['profile']))"), \"tags\": [\"demo\"]}" \
  | python3 -c "import json,sys; print('saved:', json.load(sys.stdin)['voice']['profile']['name'])"

echo "== GET /v1/voices =="
curl -s "$BASE/v1/voices" | python3 -c "import json,sys; print('voices:', [v['name'] for v in json.load(sys.stdin)['voices']])"

echo "== POST /v1/speak =="
curl -s -X POST "$BASE/v1/speak" \
  -H 'Content-Type: application/json' \
  -d '{"voice": "alice", "text": "Hello from Mars."}' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print('spoke', d['n_words'], 'words,', round(d['duration_s'], 1), 's, similarity', round(d['similarity'], 3))"

echo "== DELETE /v1/voices/alice =="
curl -s -X DELETE "$BASE/v1/voices/alice"; echo
