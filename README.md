# Face Recognition Service

A **stateless** face-recognition microservice designed to sit alongside a Laravel backend.
It only performs computer-vision work — detecting faces, extracting embeddings, and computing
similarity scores. Persistence of embeddings and the user-face mapping is the responsibility
of the Laravel side.

- **Framework:** FastAPI + Uvicorn (Python 3.12+)
- **Models:** InsightFace `buffalo_l` (512-dim) via ONNX Runtime
- **Auth:** static `X-API-Key` header (shared secret between Laravel and this service)
- **Deployment:** Docker / Docker Compose (multi-stage build, model baked in)

---

## Table of Contents

1. [Architecture](#architecture)
2. [Endpoints](#endpoints)
3. [Quickstart (Docker)](#quickstart-docker)
4. [Local development](#local-development)
5. [Postman](#postman)
6. [Configuration reference](#configuration-reference)
7. [Laravel integration](#laravel-integration)
8. [Threshold tuning](#threshold-tuning)
9. [Testing](#testing)
10. [Roadmap](#roadmap)

---

## Architecture

```
+----------------+   HTTPS + X-API-Key   +----------------------+
|  Laravel API   | --------------------> |  FaceRecService      |
|  (owns DB)     | <-------------------- |  (stateless FastAPI) |
+----------------+   JSON responses      +----------------------+
       |                                          |
       | stores {user_id, embedding[]} in DB      | loads buffalo_l ONNX
       v                                          v
+----------------+                          +----------------+
|  MySQL/Postgres|                          |  ./models cache|
+----------------+                          +----------------+
```

Laravel is the source of truth. This service is a stateless compute layer.

---

## Endpoints

All endpoints (except `GET /health`) require the `X-API-Key` header.

| Method | Path                    | Purpose                                                    |
| ------ | ----------------------- | ---------------------------------------------------------- |
| GET    | `/health`               | Liveness + readiness (public)                              |
| GET    | `/v1/info`              | Model + service configuration                              |
| POST   | `/v1/detect`            | Detect all faces in an image (no embedding)                |
| POST   | `/v1/embed`             | Return the embedding of the primary face                   |
| POST   | `/v1/compare`           | Cosine similarity between two embeddings                   |
| POST   | `/v1/compare/images`    | Cosine similarity between two images                       |
| POST   | `/v1/verify`            | 1:1 match: image vs. stored embedding                      |
| POST   | `/v1/identify`          | 1:N match: image vs. candidate embeddings (returns top-K)  |
| POST   | `/v1/video/enroll`      | 501 stub (planned)                                         |
| POST   | `/v1/video/identify`    | 501 stub (planned)                                         |

Every image-accepting endpoint accepts **either**:

- `multipart/form-data` with a `file` field (recommended for `/detect` and `/embed`), **or**
- `application/json` with an `image_base64` field (recommended for `/verify`, `/identify`,
  `/compare/images`).

Error responses follow a consistent envelope:

```json
{
  "error": {
    "code": "no_face_detected",
    "message": "No face detected in the image.",
    "details": {}
  }
}
```

Full request/response schemas are available at `GET /docs` (Swagger UI) or `GET /redoc`.

---

## Quickstart (Docker)

```bash
cp .env.example .env
# Edit .env and set a strong API_KEY (e.g. `openssl rand -hex 32`)

docker compose up -d --build
# The first build downloads the buffalo_l ONNX model (~275 MB) into the image.

curl http://localhost:8088/health
```

Smoke-test an embedding call:

```bash
curl -X POST http://localhost:8088/v1/embed \
  -H "X-API-Key: $API_KEY" \
  -F "file=@/path/to/face.jpg"
```

---

## Local development

Requires Python 3.12+.

```bash
make install-dev       # creates .venv and installs runtime + dev deps
cp .env.example .env   # fill in API_KEY
make download-models   # pre-fetch buffalo_l into ./models (~275 MB)
make dev               # uvicorn with --reload

# In another terminal
make test
make lint
```

---

## Postman

Import the collection and local environment from [`postman/`](postman/):

| File | Purpose |
| ---- | ------- |
| [`FaceRecService.postman_collection.json`](postman/FaceRecService.postman_collection.json) | All endpoints (Meta, Face, Video stubs) |
| [`local.postman_environment.json`](postman/local.postman_environment.json) | `baseUrl` + `apiKey` for local Docker / `make dev` |

1. In Postman: **Import** → select both files.
2. Select the **FaceRecService Local** environment.
3. Set `apiKey` to the same value as your `.env` `API_KEY`.
4. For multipart requests (`Detect`, `Embed`), attach an image to the `file` field.
5. For JSON body requests, paste a base64-encoded image (or real embedding vectors from `/v1/embed`).

Collection-level auth sends `X-API-Key: {{apiKey}}` on every request except `GET /health`.

---

## Configuration reference

All configuration is env-driven. See [`.env.example`](.env.example) for the full list.

| Variable                  | Default                | Notes                                                   |
| ------------------------- | ---------------------- | ------------------------------------------------------- |
| `API_KEY`                 | **required**           | Shared secret sent in `X-API-Key`                       |
| `HOST` / `PORT`           | `0.0.0.0` / `8088`     | Uvicorn bind address                                    |
| `WORKERS`                 | `1`                    | Uvicorn worker count                                    |
| `LOG_LEVEL`               | `INFO`                 | `DEBUG`, `INFO`, `WARNING`, `ERROR`                     |
| `CORS_ORIGINS`            | `*`                    | Comma-separated origin list, or `*`                     |
| `MODEL_NAME`              | `buffalo_l`            | InsightFace model pack                                  |
| `MODEL_ROOT`              | `./models`             | ONNX cache path                                         |
| `DET_SIZE`                | `640,640`              | Detector input size (`W,H`)                             |
| `ORT_PROVIDERS`           | `CPUExecutionProvider` | Comma-separated ONNX Runtime providers                  |
| `CTX_ID`                  | `-1`                   | `-1` = CPU, `0+` = GPU device index                     |
| `MIN_FACE_CONFIDENCE`     | `0.5`                  | Discard detections below this score                     |
| `MATCH_THRESHOLD`         | `0.40`                 | Cosine-similarity threshold for `is_match`              |
| `MAX_IMAGE_MB`            | `10`                   | Reject images larger than this                          |
| `MAX_IDENTIFY_CANDIDATES` | `10000`                | Cap on candidate list length in `/v1/identify`          |

---

## Laravel integration

### 1. Configure a shared secret

In your Laravel `.env`:

```dotenv
FACE_REC_URL=http://face-rec:8088
FACE_REC_API_KEY=<same value as the service's API_KEY>
```

### 2. Simple HTTP client

```php
// app/Services/FaceRecService.php
use Illuminate\Support\Facades\Http;

class FaceRecService
{
    public function __construct(
        private string $baseUrl,
        private string $apiKey,
    ) {}

    public function embed(string $filePath): array
    {
        $response = Http::withHeaders(['X-API-Key' => $this->apiKey])
            ->attach('file', fopen($filePath, 'r'), basename($filePath))
            ->post("{$this->baseUrl}/v1/embed")
            ->throw();

        return $response->json();
    }

    public function identify(string $imageBase64, array $candidates, int $topK = 5): array
    {
        $response = Http::withHeaders(['X-API-Key' => $this->apiKey])
            ->post("{$this->baseUrl}/v1/identify", [
                'image_base64' => $imageBase64,
                'candidates'   => $candidates,
                'top_k'        => $topK,
            ])
            ->throw();

        return $response->json();
    }

    public function compareEmbeddings(array $a, array $b): array
    {
        return Http::withHeaders(['X-API-Key' => $this->apiKey])
            ->post("{$this->baseUrl}/v1/compare", [
                'embedding_a' => $a,
                'embedding_b' => $b,
            ])
            ->throw()
            ->json();
    }
}
```

### 3. Recommended DB schema (Laravel side)

```php
Schema::create('face_embeddings', function (Blueprint $table) {
    $table->id();
    $table->foreignId('user_id')->constrained()->cascadeOnDelete();
    $table->json('embedding');            // 512-float vector from /v1/embed
    $table->unsignedInteger('embedding_dim')->default(512);
    $table->float('det_score');
    $table->timestamps();

    $table->index('user_id');
});
```

### 4. End-to-end flow

1. **Enroll**: Laravel receives a photo → calls `POST /v1/embed` →
   stores `{user_id, embedding, det_score}` in `face_embeddings`.
2. **Identify**: Laravel receives a check-in photo → loads all candidate embeddings
   for the relevant scope (tenant, gate, class, etc.) → calls `POST /v1/identify` →
   uses the returned `best_match.user_id` if `is_match` is `true`.
3. **Verify**: For a known user (e.g. login), Laravel loads that user's embedding and
   calls `POST /v1/verify`.

---

## Threshold tuning

- Cosine similarity for `buffalo_l` typically ranges from ~0.15 (unrelated faces) to
  ~0.75 (same person, good lighting).
- Default `MATCH_THRESHOLD = 0.40` is a reasonable starting point.
- For **higher precision** (fewer false accepts), raise to 0.45–0.55.
- For **higher recall** (fewer false rejects), lower to 0.30–0.35.
- Every `/compare`, `/verify`, and `/identify` request accepts an optional per-call
  `threshold` override so you can experiment without redeploying.

We recommend building a small labelled dataset (matched + mismatched pairs from your
real users) and sweeping the threshold to plot FAR/FRR before locking in a value.

---

## Testing

```bash
make test
```

The suite injects an in-memory `FakeFaceEngine` so tests do not require the real
ONNX models. Ideal for CI.

---

## Roadmap

- Video-based enrollment (`POST /v1/video/enroll`)
- Video-based identification (`POST /v1/video/identify`)
- Batch endpoints (multiple images per request)
- Optional GPU providers (documented CUDA config)
- Liveness / anti-spoofing checks

---

## License

Copyright — internal service. Add a license here before public distribution.
