#!/usr/bin/env bash
# Docker のイメージを起動して、API の基本の動き（状態・認証・検索・回答）を確かめる。
# Start the Docker image and check the API: health, auth, search and ask.
#   bash scripts/docker_smoke_test.sh shirube:latest
#   DOCKER_NETWORK=host bash scripts/docker_smoke_test.sh shirube:latest   # ポートの公開が使えない環境
set -euo pipefail
IMAGE="${1:-shirube:latest}"
TOKEN="smoke-test-token"
NAME="shirube-smoke-$$"
BASE="http://127.0.0.1:8000"
if [ "${DOCKER_NETWORK:-}" = "host" ]; then NET=(--network host); else NET=(-p 8000:8000); fi

docker run -d --name "$NAME" "${NET[@]}" -e SHIRUBE_API_TOKEN="$TOKEN" "$IMAGE" >/dev/null
cleanup() { status=$?; if [ $status -ne 0 ]; then docker logs "$NAME" 2>&1 | tail -30; fi; docker rm -f "$NAME" >/dev/null 2>&1 || true; exit $status; }
trap cleanup EXIT

for _ in $(seq 1 60); do curl -sf "$BASE/health" >/dev/null && break; sleep 1; done

echo "== GET /health"
curl -sf "$BASE/health" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d); assert d['status']=='ok' and d['documents']==10 and d['chunks']==77"

echo "== POST /search without token -> 401"
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$BASE/search" -H "Content-Type: application/json" -d '{"query":"テレワーク"}')
echo "$code"; [ "$code" = "401" ]

echo "== POST /search"
curl -sf -X POST "$BASE/search" -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query":"テレワークは週に何日までできますか？"}' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); ids=[h['section_id'] for h in d['hits'][:3]]; print(ids); assert 'remote-work:a3' in ids"

echo "== POST /ask"
curl -sf -X POST "$BASE/ask" -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"大阪出張のホテル代はいくらまで出ますか？一般社員です。"}' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); c=[x['chunk_id'] for x in d['citations']]; print(d['answerable'], d['generator'], d['grounding']['ok'], c); assert d['answerable'] and d['grounding']['ok'] and 'travel:a6' in c"

echo "Docker smoke test: OK"
