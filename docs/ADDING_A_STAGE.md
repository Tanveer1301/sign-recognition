# Adding a New Stage to the Sign Recognition Web App

Every stage in the pipeline (`video -> word recognizer -> gloss sequence -> LLM -> response gloss -> animation -> game`) follows a strict 4-part plug-in contract so new features drop in without touching existing model or training code.

---

## The 4-Part Extension Contract

To promote a stub stage (or add a new stage `<stage>`):

1. **Backend Router (`webapp/routers/<stage>.py`)**
   - Define `IS_STUB = False` once implemented (stub routers keep `IS_STUB = True`).
   - Create `router = APIRouter(prefix="/api/<stage>", tags=["<stage>"])`.
   - Define Pydantic schemas in `webapp/schemas.py` and import shared ML/data logic from `src/` or `app.state.registry` (never duplicate model loading or preprocessing).
   - Register the router in `webapp/app.py` via `app.include_router(<stage>.router)`.

2. **Frontend Page (`webapp/frontend/src/app/<stage>/page.jsx`)**
   - Replace the `StubStageCard` component in `webapp/frontend/src/app/<stage>/page.jsx` with the full interactive Next.js client page.
   - Add EN and BN strings in `webapp/static/i18n/en.json` and `webapp/static/i18n/bn.json` (used via `useI18n()`).
   - Call backend endpoints through `fetchJson(...)` in `webapp/frontend/src/lib/api.js`.
   - Keep zero external CDN dependencies (bundle any helper libraries via `webapp/frontend/package.json`).

3. **Navigation Entry (`webapp/frontend/src/components/NavShell.jsx`)**
   - Move the stage entry from `stubItems` into `activeItems` (e.g., `{ href: "/<stage>/", label: t("nav.<stage>") }`).

4. **Dynamic Status Check (`webapp/routers/status.py`)**
   - Update the corresponding `PipelineStageStatus` check in `GET /api/status` to inspect `IS_STUB` and any required local artifacts (e.g., Ollama model availability or landmark cache presence) so the Overview pipeline diagram updates from `not_started` -> `in_progress` -> `done` automatically.

---

## Planned Next Stages

### Stage 3 — Sentence Builder (`webapp/routers/sentence_builder.py`)
- **Flow**: Continuous sign recognizer gloss buffer -> local Ollama LLM -> grammatically natural sentence + response gloss sequence.
- **Planned routes**: `GET /api/sentence/status`, `POST /api/sentence/gloss-sequence`, `POST /api/sentence/generate`.

### Stage 4 — Animation (`webapp/routers/animation.py`)
- **Flow**: Response gloss list -> load `data/landmarks_raw/<clip_id>.npy` per gloss -> resample & smoothly interpolate transitions -> stream coordinates to `SkeletonCanvas` in `webapp/frontend/src/app/animation/page.jsx`.
- **Planned routes**: `GET /api/animation/status`, `POST /api/animation/sequence`, `GET /api/animation/gloss/{gloss}`.

### Stage 5 — Practice Game (`webapp/routers/game.py`)
- **Flow**: Pick target gloss -> user signs on webcam -> call `ModelRegistry.predict_clip_array(...)` -> score Top-1/Top-5 match and hand-detection quality.
- **Planned routes**: `GET /api/game/status`, `GET /api/game/challenge`, `POST /api/game/attempt`.
