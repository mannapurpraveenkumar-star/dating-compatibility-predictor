"""FastAPI application: page, health check and photo analysis endpoint.

Run (from F:\\THE_DATING_GAME):
    .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --reload
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import threading
import time

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app import __version__, config, consent_store, debug_log
from app.faces.face_detector import get_detector
from app.faces.same_person import recognizer
from app.features.age import adience_model, insightface_model
from app.features.attractiveness import attractiveness_model
from app.features.smile import ferplus_model
from app.images.drawing import annotate, colour_hex, couples_montage, to_data_url
from app.images.face_crops import crop_face
from app.images.upload_checks import VisionError, decode_image
from app.matching.choose_couples import MIN_MATCH_SCORE
from app.matching.factors import factor_catalogue
from app.memory import release_memory
from app.pipeline import analyse_photos
from app.report import build_html, build_markdown

if config.CV_THREADS:
    cv2.setNumThreads(config.CV_THREADS)

# One analysis at a time: two at once would double memory on a 512 MB server.
_analysis_lock = threading.Lock()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("dating_game")

app = FastAPI(
    title="The Dating Game",
    version=__version__,
    description="Detects faces in one or more group photos, rates every pair and predicts likely couples.",
)
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

NO_STORE = {"Cache-Control": "no-store"}
FORM_OVERHEAD = 64 * 1024  # allowance for multipart boundaries and headers


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    detector_ready, detector_error = True, None
    try:
        get_detector().check()
    except VisionError as exc:
        detector_ready, detector_error = False, exc.message
    return JSONResponse({
        "status": "ok" if detector_ready else "degraded",
        "version": __version__,
        "opencv_version": cv2.__version__,
        "detector": "YuNet (cv2.FaceDetectorYN)",
        "detector_ready": detector_ready,
        "age_model": adience_model.available and insightface_model.available,
        "expression_model": ferplus_model.available,
        "attractiveness_model": attractiveness_model.available,
        "same_person_model": recognizer.available,
        "consent_collection": config.CONSENT_COLLECTION_ENABLED,
        "gender_rule_default": config.GENDER_RULE_ENABLED,
        "developer_password": bool(config.DEVELOPER_PASSWORD),
        "consented_uploads": consent_store.count(),
        "consent_storage": consent_store.storage(),
        "detector_error": detector_error,
        "limits": {
            "max_upload_mb": config.MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_megapixels": config.MAX_IMAGE_PIXELS // 1_000_000,
            "formats": list(config.ALLOWED_FORMATS),
            "max_photos": config.MAX_PHOTOS,
        },
    })


LABEL_RE = re.compile(r"^Person [A-Z]{1,3}$")


def parse_age_answers(adults: str | None, children: str | None) -> dict[str, str]:
    """Comma-separated labels from the form, e.g. adults="Person A,Person C"."""
    answers: dict[str, str] = {}
    for value, kind in ((adults, "adult"), (children, "child")):
        for label in (value or "").split(","):
            label = label.strip()
            if label and LABEL_RE.match(label):
                answers[label] = kind          # "child" wins if a label is in both lists
    return answers


def parse_targets(raw: str | None) -> list[str]:
    """The optional "targets" form field: comma-separated labels, e.g. "Person C,Person F"."""
    out = []
    for label in (raw or "").split(","):
        label = label.strip()
        if label and LABEL_RE.match(label) and label not in out:
            out.append(label)
    return out[:config.MAX_FACES]


def parse_weights_field(raw: str | None) -> dict | None:
    """The optional "weights" form field: JSON like {"age": 40, "closeness": 0}."""
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _process(datas: list[bytes], age_answers: dict[str, str] | None = None,
             weights: dict | None = None, targets: list[str] | None = None,
             gender_rule: bool | None = None) -> dict:
    """CPU-bound work, run in a worker thread. Everything stays in memory."""
    photos = []
    for i, data in enumerate(datas):
        try:
            decoded = decode_image(data)
        except VisionError as exc:
            if len(datas) > 1:
                exc.message = f"Photo {i + 1}: {exc.message}"
            raise
        photos.append((decoded, get_detector().detect(decoded.image)))
    if config.LOW_MEMORY:
        get_detector().release()
        release_memory()
    result = analyse_photos(photos, age_answers, weights, targets, gender_rule)

    pairs = [p["pair"] for p in result["prediction"]["pairs"]]
    matched = {label for pair in pairs for label in pair}
    annotated = [to_data_url(annotate(decoded.image, det.faces, highlight=pairs or None), fmt="jpeg", quality=88)
                 for decoded, det in photos]
    crops = [
        {"label": f.label, "letter": f.letter, "photo": f.photo + 1, "in_pair": f.label in matched,
         "colour": ("#b3204f" if f.label in matched else "#968c96") if pairs else colour_hex(f.index),
         "image": to_data_url(crop_face(photos[f.photo][0].image, f), fmt="png")}
        for _, det in photos for f in det.faces
    ]
    result["annotated_images"] = annotated
    result["annotated_image"] = annotated[0]
    # Several photos: one combined picture, so couples across photos are joined by a line too.
    all_faces = [f for _, det in photos for f in det.faces]
    result["couples_image"] = (to_data_url(couples_montage([d.image for d, _ in photos], all_faces,
                                                           result["prediction"]["pairs"]), fmt="jpeg", quality=85)
                               if len(photos) > 1 and pairs else None)
    result["crops"] = crops
    result["log_id"] = debug_log.record(result)   # features and scores only, never the image
    result["report_markdown"] = build_markdown(result)
    result["report_html"] = build_html(result, annotated, crops)
    return result


def _process_one_at_a_time(*args):
    # One analysis at a time keeps memory low; a request that can't get its turn in
    # ANALYSIS_WAIT_SECONDS is told the server is busy rather than left hanging.
    if not _analysis_lock.acquire(timeout=config.ANALYSIS_WAIT_SECONDS):
        raise VisionError("The server is busy analysing other photos. Please try again in a minute.",
                          code="busy", status_code=503)
    try:
        return _process(*args)
    finally:
        _analysis_lock.release()
        release_memory()


def _developer_ok(request: Request) -> bool:
    """True when no developer password is set, or the request carries the right one."""
    if not config.DEVELOPER_PASSWORD:
        return True
    given = request.headers.get("x-developer-password", "")
    return secrets.compare_digest(given.encode(), config.DEVELOPER_PASSWORD.encode())


@app.post("/api/developer/check")
def developer_check(request: Request):
    """The developer page asks for the password (if one is set) and checks it here."""
    if not _developer_ok(request):
        raise _error(401, "wrong_password", "That password isn't right.")
    return {"ok": True}


def _shared_photos_allowed(request: Request) -> None:
    """Shared photos show real people: on GitHub storage a developer password is required."""
    if consent_store.storage() == "github" and not config.DEVELOPER_PASSWORD:
        raise _error(403, "password_required",
                     "Set DEVELOPER_PASSWORD on the server before shared photos can be viewed.")
    if not _developer_ok(request):
        raise _error(401, "developer_password", "The developer page needs its password.")


@app.get("/api/developer/shared")
def shared_uploads(request: Request):
    """For the developer page: the uploads people agreed to share, newest first."""
    _shared_photos_allowed(request)
    try:
        uploads = consent_store.list_uploads()
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not list shared photos: %s", type(exc).__name__)
        raise _error(502, "storage_unreachable", "The photo storage couldn't be reached. Check the token and repository name.")
    return {"storage": consent_store.storage(), "collection": config.CONSENT_COLLECTION_ENABLED, "uploads": uploads}


@app.get("/api/developer/shared/{reference}/{name}")
def shared_file(reference: str, name: str, request: Request):
    """One shared photo (or its record.json), for the developer page."""
    _shared_photos_allowed(request)
    try:
        data, kind = consent_store.read_file(reference, name)
    except KeyError:
        raise _error(404, "not_found", "That file doesn't exist.")
    except Exception:  # noqa: BLE001
        raise _error(502, "storage_unreachable", "The photo storage couldn't be reached.")
    return Response(content=data, media_type=kind, headers={"Cache-Control": "private, no-store"})


@app.get("/api/evaluation")
def evaluation_report(request: Request):
    """For the developer page: the latest attractiveness evaluation, if it has been run
    (scripts/evaluate_attractiveness.py writes reports/attractiveness_evaluation/report.md)."""
    if not _developer_ok(request):
        raise _error(401, "developer_password", "The developer page needs its password.")
    path = config.EVALUATION_REPORT_PATH
    if not path.is_file():
        return {"available": False, "report_markdown": None,
                "how_to_run": "scripts/evaluate_attractiveness.py --images <Images> --labels <test.txt> --ratings <All_Ratings.xlsx>"}
    results = None
    if config.EVALUATION_RESULTS_PATH.is_file():
        try:
            results = json.loads(config.EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
        except ValueError:
            results = None
    return {"available": True, "report_markdown": path.read_text(encoding="utf-8"), "results": results,
            "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))}


@app.get("/api/factors")
def factors():
    """The pair factors and their default weights (for the website's sliders)."""
    return JSONResponse({"factors": factor_catalogue(), "min_match_score": MIN_MATCH_SCORE})


@app.post("/api/analyse")
async def analyse_photo(request: Request):
    started = time.perf_counter()
    max_total = config.MAX_UPLOAD_BYTES * config.MAX_PHOTOS

    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_total + FORM_OVERHEAD:
        raise _error(413, "file_too_large",
                     f"The upload is larger than {config.MAX_PHOTOS} x {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    if "multipart/form-data" not in request.headers.get("content-type", ""):
        raise _error(400, "bad_request", "Send the photo as multipart/form-data in a field named 'photo'.")
    try:
        form = await request.form(max_files=config.MAX_PHOTOS + 1, max_fields=20)
    except Exception:  # malformed multipart body
        raise _error(400, "bad_request", "The upload could not be read. Please try again.")

    uploads = [u for u in form.getlist("photo") if not isinstance(u, str) and hasattr(u, "read")]
    adults, children, weights_raw = form.get("adults"), form.get("children"), form.get("weights")
    consent_given = form.get("consent") == "yes"
    age_answers = parse_age_answers(adults if isinstance(adults, str) else None,
                                    children if isinstance(children, str) else None)
    weights = parse_weights_field(weights_raw if isinstance(weights_raw, str) else None)
    targets_raw = form.get("targets")
    targets = parse_targets(targets_raw if isinstance(targets_raw, str) else None)
    gender_raw = form.get("gender_rule")
    gender_rule = None if gender_raw not in ("on", "off") else gender_raw == "on"
    if not uploads:
        await form.close()
        raise _error(400, "missing_file", "No photo was uploaded. Choose a JPEG, PNG or WebP image.")
    if len(uploads) > config.MAX_PHOTOS:
        await form.close()
        raise _error(400, "too_many_photos", f"Upload at most {config.MAX_PHOTOS} photos at once.")

    try:
        datas = [await u.read(config.MAX_UPLOAD_BYTES + 1) for u in uploads]
    finally:
        await form.close()  # releases any spooled temporary file immediately

    try:
        result = await run_in_threadpool(_process_one_at_a_time, datas, age_answers, weights, targets, gender_rule)
        # Photos are kept only when the user ticked the consent box.
        result["consent"] = (await run_in_threadpool(consent_store.save, datas, result)
                             if consent_given else {"saved": False, "reference": None})
    except VisionError as exc:
        log.info("Rejected upload: %s (%d photos)", exc.code, len(datas))
        raise _error(exc.status_code, exc.code, exc.message)
    except Exception as exc:  # never crash the server on one bad photo
        log.error("Unexpected analysis failure: %s", type(exc).__name__)
        raise _error(500, "internal_error", "Something went wrong while analysing the photo. Please try another image.")
    finally:
        del datas

    log.info("Analysed %d photo(s): %d faces, %d pairs compared, %d predicted, %.0f ms",
             len(result["images"]), result["face_count"], result["pair_count"],
             len(result["prediction"]["pairs"]), (time.perf_counter() - started) * 1000)
    return JSONResponse(result, headers=NO_STORE)
