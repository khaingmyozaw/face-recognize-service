# Face Recognition Service

A **stateless** face-recognition microservice for self-hosted, per-project deployment.
It detects faces, embeds them, and compares vectors. It does **not** store faces, embeddings,
or a user database. A caller such as Laravel keeps the vectors and sends them back when it
wants a 1:1 check ("does this face match the enrolled person?") or a 1:N search.

- **Framework:** FastAPI + Uvicorn (Python 3.12)
- **Runtime:** ONNX Runtime
- **Default model:** InsightFace `buffalo_l` (512-dim). The library is MIT. The `buffalo_l`
  weights are non-commercial, which is acceptable for this deployment.
- **Auth:** `X-API-Key`, one full-access key plus optional scoped keys
- **Deployment:** Docker / Docker Compose

Embeddings are tagged with `model_id` and `model_version`. Do not compare vectors produced
by different models. When either value changes, re-enroll.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Endpoints](#endpoints)
3. [Quickstart (Docker)](#quickstart-docker)
4. [Releases](#releases)
5. [Local development](#local-development)
6. [Configuration reference](#configuration-reference)
7. [API keys and scopes](#api-keys-and-scopes)
8. [Quality gate](#quality-gate)
9. [Liveness](#liveness)
10. [Rate limits](#rate-limits)
11. [Audit log and metrics](#audit-log-and-metrics)
12. [Threshold guidance](#threshold-guidance)
13. [Laravel integration](#laravel-integration)
14. [Video pipeline](#video-pipeline)
15. [Testing](#testing)

---

## Architecture

```
+----------------+   HTTPS + X-API-Key   +----------------------+
|  Laravel API   | --------------------> |  FaceRecService      |
|  (owns DB)     | <-------------------- |  (stateless FastAPI) |
+----------------+   JSON responses      +----------------------+
       |                                          |
       | stores {user_id, embedding[], model_id}  | buffalo_l ONNX
       v                                          | detection + recognition only
+----------------+                          +----------------+
|  MySQL/Postgres|                          |  ./models cache|
+----------------+                          +----------------+
```

There is no database, no pgvector, and no face-vector store in this process.
`POST /v1/compare` scores two vectors the caller already has.
`POST /v1/verify` embeds one image and scores it against one stored vector.
`POST /v1/identify` does the same against a candidate list the caller sends
on that request. Nothing is kept after the response.

The engine is swappable behind `FaceEngineProtocol` (`analyze` + `info`).
The built-in engine is InsightFace. `FACE_ENGINE` must be `insightface`; any
other name fails at startup rather than silently loading a different model.
Set `MODEL_ID` / `MODEL_VERSION` to pin the id callers store, or leave them
empty and the service derives them from the recognition ONNX file.

Only the `detection` and `recognition` modules are loaded. Age, gender, and the
extra landmark networks are not, which keeps memory and startup smaller. Those
response fields stay in the schema and are null. Run **one** uvicorn worker
(`WORKERS=1`). Each worker would load another copy of the model, and rate-limit
counters are in-process. Concurrency is threads on one ONNX Runtime session,
which is safe for concurrent `Run` calls. `ORT_INTRA_OP_THREADS` defaults to 1
so several requests can run together without each one taking every CPU.

---

## Endpoints

`GET /health` and `GET /metrics` are public. Everything else requires `X-API-Key`.

| Method | Path                    | Scope      | Purpose                                              |
| ------ | ----------------------- | ---------- | ---------------------------------------------------- |
| GET    | `/health`               | public     | Liveness + readiness                                 |
| GET    | `/metrics`              | public     | Prometheus scrape                                    |
| GET    | `/v1/info`              | any key    | Model, quality, liveness, and rate-limit config      |
| POST   | `/v1/detect`            | `detect`   | Detect faces (no embedding, no quality gate)         |
| POST   | `/v1/embed`             | `embed`    | Embedding of the primary face                        |
| POST   | `/v1/compare`           | `compare`  | Cosine similarity of two embeddings                  |
| POST   | `/v1/compare/images`    | `compare`  | Cosine similarity of two images                      |
| POST   | `/v1/verify`            | `verify`   | 1:1 — image vs one stored embedding                  |
| POST   | `/v1/identify`          | `identify` | 1:N — image vs candidate embeddings                  |
| POST   | `/v1/video/enroll`      | `video` or `embed` | One embedding aggregated from a short clip  |
| POST   | `/v1/video/identify`    | `video` or `identify` | 1:N from a short clip                     |

Image endpoints accept either:

- `multipart/form-data` with a `file` field, or
- `application/json` with `image_base64`.

Video enroll accepts multipart `file` or JSON `video_base64`. Video identify is JSON
because it also needs `candidates`. Containers: `mp4`, `mov`, `m4v`, `webm`, `mkv`, `avi`.

Successful embed / verify / identify / video responses include `model_id` (and, where a
new vector is produced, `model_version`), plus `quality` and `liveness`. Compare of two
vectors echoes `model_id` when both sides declare the same one, and returns
`400 model_mismatch` when they differ. Verify and identify do the same when a stored
vector's `model_id` does not match the loaded model. Omitting `model_id` is still
accepted so existing v1 clients keep working.

Error envelope (unchanged):

```json
{
  "error": {
    "code": "quality_rejected",
    "message": "Face image failed quality checks.",
    "details": { "reasons": ["too_blurry"] }
  }
}
```

`429` responses also send `Retry-After`. Every response sends `X-Request-ID`
(the inbound value when it is a short token, otherwise a generated one).

Schemas: `GET /docs` or `GET /redoc`.

---

## Quickstart (Docker)

```bash
cp .env.example .env
# Set a strong API_KEY (openssl rand -hex 32)

docker compose up -d --build
# The first build downloads buffalo_l (~326 MB) into the image.
# Runtime loads detection + recognition only.

curl http://localhost:8088/health
```

```bash
curl -X POST http://localhost:8088/v1/embed \
  -H "X-API-Key: $API_KEY" \
  -F "file=@/path/to/face.jpg"
```

Store `embedding`, `model_id`, and `model_version` from that response.
Send them back to `/v1/verify` with the next photo.

`docker compose up -d --build` builds this checkout. To run a published release
instead, set `FACE_REC_VERSION` as described in [Releases](#releases).

---

## Releases

The service release (`0.2.0`, from `pyproject.toml` and `app/__init__.py`) is
separate from the API path. `/v1` is the HTTP API version. Shipping `0.2.0` or
`0.3.0` does not change client URLs.

Pushing a `v*` tag runs the Release workflow: lint, pytest, a Docker build, a
push to `ghcr.io/khaingmyozaw/face-rec-service`, and a GitHub Release with
generated notes. A stable tag `v0.2.0` is published as `0.2.0`, `0.2`, and
`latest`. A prerelease tag such as `v0.3.0-rc.1` is published only as
`0.3.0-rc.1` and is marked as a prerelease. It does not move `0.3` or `latest`.

The tag text, `pyproject.toml`, and `app/__init__.py` must be the same version.
`v0.2.0` requires `0.2.0` in both files.

### Cut a release

1. Bump `version` in `pyproject.toml` and `__version__` in `app/__init__.py`.
2. Commit that change.
3. Tag the commit and push the tag:

```bash
git tag v0.2.0
git push origin v0.2.0
```

You can also run the workflow by hand: Actions → Release → Run workflow, and
pass an existing tag such as `v0.2.0`. The workflow file has to be on the
commit you select as "Use workflow from".

### Switch the running version

`docker-compose.yml` takes the image from the environment, so the file stays
as it is:

```bash
FACE_REC_VERSION=0.2.0 docker compose pull
FACE_REC_VERSION=0.2.0 docker compose up -d
```

`0.1.0` and `0.2.0` switch the same way. Put `FACE_REC_VERSION=0.2.0` in `.env`
if you want Compose to keep that choice. `latest` follows the newest stable
release. `FACE_REC_IMAGE` overrides the repository (no tag).

Build this checkout instead of pulling:

```bash
docker compose up -d --build
```

That image is still tagged
`${FACE_REC_IMAGE:-ghcr.io/khaingmyozaw/face-rec-service}:${FACE_REC_VERSION:-latest}`.

The first push creates the GHCR package. New packages are often private. To
pull without a login, open the package on GitHub, set visibility to public,
and confirm it is linked to this repository. Otherwise `docker login ghcr.io`
on the server with a token that has `read:packages`. The workflow itself uses
`GITHUB_TOKEN`; no extra Actions secret is required.

---

## Local development

Requires Python 3.12+.

```bash
make install-dev       # venv, runtime + dev deps, headless OpenCV
cp .env.example .env   # set API_KEY
make download-models   # buffalo_l into ./models
make dev               # uvicorn --reload

make test              # pytest, no model weights (FakeFaceEngine)
make lint              # ruff
```

GitHub Actions runs the same lint and pytest steps. The workflow does not
download model weights.

---

## Configuration reference

See [`.env.example`](.env.example) for the full list and comments.

| Variable | Default | Notes |
| -------- | ------- | ----- |
| `API_KEY` | required | Full-access key, name `default` |
| `API_KEYS` | empty | JSON list of extra scoped keys |
| `HOST` / `PORT` | `0.0.0.0` / `8088` | Bind address |
| `WORKERS` | `1` | Keep at 1 |
| `LOG_LEVEL` | `INFO` | Python log level |
| `CORS_ORIGINS` | `*` | Comma-separated, or `*` |
| `FACE_ENGINE` | `insightface` | Only supported engine |
| `MODEL_NAME` | `buffalo_l` | InsightFace pack |
| `MODEL_ID` / `MODEL_VERSION` | derived | Pin these to freeze the id callers store |
| `MODEL_ROOT` | `./models` | ONNX cache |
| `MODEL_MODULES` | `detection,recognition` | Must include `detection` |
| `DET_SIZE` | `640,640` | Detector input `W,H` |
| `ORT_PROVIDERS` | `CPUExecutionProvider` | Provider list |
| `ORT_INTRA_OP_THREADS` | `1` | Threads per session |
| `CTX_ID` | `-1` | `-1` CPU, `0+` GPU index |
| `MIN_FACE_CONFIDENCE` | `0.5` | Drop detections below this |
| `MATCH_THRESHOLD` | `0.40` | Cosine threshold for `is_match` |
| `QUALITY_*` | see `.env.example` | Gate before embed / verify |
| `LIVENESS_MODE` | `off` | `off`, `observe`, `enforce` |
| `LIVENESS_CHECKER` | `passive` | `passive` or `stub` |
| `RATE_LIMIT_PER_KEY` | `120` | Requests per window per key. `0` disables |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Window for the key limiter |
| `VERIFY_SUBJECT_LIMIT` | `10` | Verify attempts per subject id |
| `VERIFY_SUBJECT_WINDOW_SECONDS` | `300` | Window for that limiter |
| `MAX_IMAGE_MB` | `10` | Upload cap |
| `MAX_IDENTIFY_CANDIDATES` | `10000` | Cap on `/v1/identify` |
| `MAX_VIDEO_MB` | `50` | Video upload cap |
| `VIDEO_SAMPLE_FPS` | `1.0` | Frames sampled per second of source |
| `VIDEO_MAX_FRAMES` | `32` | Hard cap per video request |
| `VIDEO_MIN_FRAMES_WITH_FACE` | `1` | Frames that must contain a usable face |

`GET /metrics` is unauthenticated. Do not publish it on the open internet.
`/health` is the container healthcheck.

---

## API keys and scopes

`API_KEY` is hashed with SHA-256 at comparison time and matched with
`hmac.compare_digest`. Every configured key is checked, including keys after
a match, so timing does not reveal which key succeeded. The raw secret is not
written to logs.

`API_KEYS` adds more keys without replacing `API_KEY`:

```json
[
  {"name": "enroll", "key": "replace-with-32-plus-random-chars", "scopes": ["embed", "detect", "video"]},
  {"name": "gate", "key_sha256": "<64 hex chars of sha256>", "scopes": ["verify"]}
]
```

Use exactly one of `key` or `key_sha256`. A missing scope returns `403`.
An unknown key returns `401`. Key names are what the audit log records.

Scopes: `info`, `detect`, `embed`, `compare`, `verify`, `identify`, `video`, `*`.
`/v1/info` is available to any valid key. Video enroll accepts `video` or `embed`.
Video identify accepts `video` or `identify`.

---

## Quality gate

Before an embedding is returned or compared, the service checks:

| Reason | Meaning |
| ------ | ------- |
| `too_few_faces` / `too_many_faces` | Face count outside `QUALITY_MIN_FACES` / `QUALITY_MAX_FACES` (`0` max = unlimited) |
| `face_too_small` | Shorter side of the box is below `QUALITY_MIN_FACE_PX` |
| `low_det_score` | Detector score below `QUALITY_MIN_DET_SCORE` |
| `too_blurry` | Laplacian variance of the crop below `QUALITY_MIN_BLUR` |
| `too_dark` / `too_bright` | Mean brightness outside the configured window |
| `face_out_of_frame` | The box does not overlap the image |
| `pose_unavailable` | Fewer than 5 landmarks while pose checks are on |
| `roll_too_high` / `yaw_too_high` / `pitch_too_high` | Head pose outside the gate |

Failures are `422` with code `quality_rejected` and the full reason list.
`QUALITY_ENABLED=false` still fills `quality` on the response but does not reject.
`/v1/detect` does not run the gate.

For Face ID, set `QUALITY_MAX_FACES=1` so a photo with two people is rejected
instead of silently using the largest face. The default is unlimited so the
existing `strategy` query on `/v1/embed` (`largest` or `highest_score`) still works.

---

## Liveness

`LivenessChecker` is the plug-in (`assess(image, face) -> (live, score, reason)`).

- `off` — checker is not called. Responses report `liveness.mode = "off"` and `live: null`. This is the default, so existing clients are not rejected.
- `observe` — checker runs. A failure is logged as a JSON `liveness_observe` line and the request still succeeds.
- `enforce` — a failure is `422` `liveness_failed`.

`passive` scores high-frequency energy in the face crop. It is a hook, not a
certified presentation-attack detector. `stub` always returns live and exists
so the mode wiring can be turned on before a real model is installed. To use
your own model, implement the protocol and set
`app.state.liveness_checker_override`, or extend `build_liveness_checker`.

---

## Rate limits

Counters live in memory and reset on restart.

- Every authenticated request counts against `RATE_LIMIT_PER_KEY` for that key name.
- `POST /v1/verify` also counts `subject_id` when the caller sends one
  (`VERIFY_SUBJECT_LIMIT` per `VERIFY_SUBJECT_WINDOW_SECONDS`).
  Subjects are limited independently. The id is not written to the audit log.

`429` body code is `rate_limited`, with `Retry-After` and `details.retry_after`.
`/health` and `/metrics` are not limited. A limit of `0` turns that limiter off.

---

## Audit log and metrics

Audit lines go to stdout as one JSON object each. They include `request_id`,
`key_name`, `endpoint`, `decision`, `score`, `model_id`, `latency_ms`, and
`status`. They do not include images, embeddings, API keys, or subject ids.
`/health` and `/metrics` are not audited.

```json
{"event":"audit","request_id":"req-1","key_name":"default","endpoint":"POST /v1/verify","decision":"match","score":0.82,"model_id":"buffalo_l:w600k_r50","latency_ms":40.2,"status":200}
```

`decision` is `match` / `no_match` for verify, identify, and compare; `embedded`
for embed; `quality_rejected`, `liveness_failed`, `rate_limited`, and the HTTP
error code otherwise. Observe-mode liveness failures add a second line with
`"event":"liveness_observe"` and do not change the HTTP status.

`GET /metrics` exposes:

- `facerec_http_requests_total` — method, path, status
- `facerec_http_request_duration_seconds` — method, path
- `facerec_decisions_total` — endpoint, decision

---

## Threshold guidance

**Match (cosine, buffalo_l).** Unrelated faces often land near 0.15–0.30.
The same person in decent light is often 0.45–0.75. The default `0.40` is a
starting point. Raise it to about 0.45–0.55 when a false accept is expensive.
Lower it to about 0.30–0.35 when a false reject is expensive. `/compare`,
`/verify`, and `/identify` accept a per-call `threshold`. Build a labelled set
of your own users and sweep FAR/FRR before locking a value. Always store
`model_id` with the vector and send it on later calls.

**Quality.** Defaults reject blank, tiny, dark, or badly tilted crops and let a
normal selfie through.

- Face ID kiosk: `QUALITY_MAX_FACES=1`, `QUALITY_MIN_FACE_PX=80`, `QUALITY_MIN_BLUR` around 80 after you measure a good capture and a blurry one (`quality.blur` is on the success payload).
- `QUALITY_MIN_BLUR=8` only rejects near-empty frames. It is not a sharpness target for a camera.
- Roll default is 25 degrees. Yaw and pitch are ratios from the five detector points, not calibrated Euler angles. Loosen `QUALITY_MAX_YAW` / `QUALITY_MAX_PITCH` if your camera is low or off to the side.

**Liveness.** Leave `off` until you have looked at `observe` logs on real
traffic. `enforce` will reject flat crops with the passive checker, including
some legitimate soft photos. Swap in a real anti-spoof model before you enforce.

---

## Laravel integration

### 1. Shared secret

```dotenv
FACE_REC_URL=http://face-rec:8088
FACE_REC_API_KEY=<same value as API_KEY, or a scoped key>
```

Use a key whose scopes are only what that app needs (`embed` on the enroll
path, `verify` on the login path).

### 2. HTTP client

```php
use Illuminate\Support\Facades\Http;

class FaceRecService
{
    public function __construct(
        private string $baseUrl,
        private string $apiKey,
    ) {}

    public function embed(string $filePath): array
    {
        return Http::withHeaders(['X-API-Key' => $this->apiKey])
            ->attach('file', fopen($filePath, 'r'), basename($filePath))
            ->post("{$this->baseUrl}/v1/embed")
            ->throw()
            ->json();
    }

    public function verify(string $imageBase64, array $embedding, string $modelId, string $subjectId): array
    {
        return Http::withHeaders(['X-API-Key' => $this->apiKey])
            ->post("{$this->baseUrl}/v1/verify", [
                'image_base64' => $imageBase64,
                'embedding'    => $embedding,
                'model_id'     => $modelId,
                'subject_id'   => $subjectId,
            ])
            ->throw()
            ->json();
    }
}
```

Treat `422` with `quality_rejected` or `liveness_failed` as "ask for another
photo", and `429` as "back off for `Retry-After` seconds". A `model_mismatch`
means the stored vector came from a different model and must be re-enrolled.

### 3. Suggested table

```php
Schema::create('face_embeddings', function (Blueprint $table) {
    $table->id();
    $table->foreignId('user_id')->constrained()->cascadeOnDelete();
    $table->json('embedding');                 // from /v1/embed or /v1/video/enroll
    $table->string('model_id');                // required before you compare
    $table->string('model_version')->nullable();
    $table->unsignedInteger('embedding_dim')->default(512);
    $table->float('det_score');
    $table->timestamps();

    $table->index(['user_id', 'model_id']);
});
```

### 4. Flows

1. **Enroll.** Photo → `POST /v1/embed` → store `embedding`, `model_id`, `model_version`, `det_score`.
2. **Verify (Face ID).** Load that user's vector → `POST /v1/verify` with `model_id` and `subject_id`. Trust `is_match`.
3. **Identify.** Load the candidate set for the gate or tenant → `POST /v1/identify`. Use `best_match.user_id` when `is_match` is true.

The candidate list is whatever you choose to send. This service does not query your database.

---

## Video pipeline

`/v1/video/*` is for a short clip of one person (about 3–10 seconds).

1. The upload is buffered to a temp file and opened with OpenCV.
2. Up to `VIDEO_MAX_FRAMES` frames are taken at `VIDEO_SAMPLE_FPS`.
3. Each frame is embedded. Frames that fail the quality gate are dropped.
4. The remaining L2-normalized embeddings are averaged and normalized again.

Store a video enrollment the same way as `/v1/embed`, including `model_id`.
If every frame with a face fails quality, the response is `quality_rejected`
rather than a weak embedding. If no frame has a face, it is `no_faces_in_video`.

Per-request `sample_fps` and `max_frames` overrides are supported. Lower the
sample rate when the clip barely moves. Raise `VIDEO_MIN_FRAMES_WITH_FACE`
when a single lucky frame is not enough.

---

## Postman

[`postman/`](postman/) still has the v1 collection. New response fields are
additive. Import `FaceRecService.postman_collection.json` and
`local.postman_environment.json`, then set `apiKey` to your `API_KEY`.

---

## Testing

```bash
make test
```

Tests inject `FakeFaceEngine` and do not need ONNX weights. CI runs
`ruff check app tests scripts` and `pytest` on Python 3.12.

Covered here: quality reasons, liveness modes, scoped keys (including hashed
compare), per-key and per-subject rate limits, the audit JSON shape, Prometheus
metrics, `model_id` mismatch, and concurrent embed calls.

---

## License

Copyright — internal service. InsightFace model packs have their own license.
`buffalo_l` is non-commercial. Add a project license before public distribution.
