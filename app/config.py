"""Central configuration: limits, paths and detector thresholds.

Every limit lives here so it can be changed in one place and referenced by tests.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"
MODEL_DIR = PROJECT_ROOT / "models"
# Written by scripts/evaluate_attractiveness.py; shown on the developer page.
EVALUATION_REPORT_PATH = PROJECT_ROOT / "reports" / "attractiveness_evaluation" / "report.md"
EVALUATION_RESULTS_PATH = EVALUATION_REPORT_PATH.with_name("results.json")
# Photos kept ONLY when the user ticks "Help improve the model" (app/consent_store.py).
CONSENT_DIR = PROJECT_ROOT / "data" / "consented"
CONSENT_COLLECTION_ENABLED = os.getenv("CONSENT_COLLECTION", "1") == "1"
# Optional: keep shared photos in a SEPARATE PRIVATE GitHub repository instead of
# data/consented (Render's disk is wiped on every restart). Both must be set:
#   CONSENT_GITHUB_REPO  = "owner/repo-name"   (private, NOT the code repository)
#   CONSENT_GITHUB_TOKEN = a fine-grained token with Contents: Read and write on that repo only
CONSENT_GITHUB_REPO = os.getenv("CONSENT_GITHUB_REPO", "").strip()
CONSENT_GITHUB_TOKEN = os.getenv("CONSENT_GITHUB_TOKEN", "").strip()
CONSENT_GITHUB_FOLDER = "consented"

# YuNet face detector (OpenCV Zoo, MIT licence). See models/README.md.
YUNET_MODEL_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

# Optional attribute models (ONNX Model Zoo). The app still runs without them;
# the matching attribute is then shown as "Not available".
AGE_MODEL_PATH = MODEL_DIR / "age_googlenet.onnx"
AGE_MODEL_SHA256 = "fa2a3228e425056aa2b080b3afd3cf607327c86616e952602ed67b5fc16ab356"
AGE_MODEL_URL = (
    "https://media.githubusercontent.com/media/onnx/models/main/"
    "validated/vision/body_analysis/age_gender/models/age_googlenet.onnx"
)
EXPRESSION_MODEL_PATH = MODEL_DIR / "emotion-ferplus-8.onnx"
EXPRESSION_MODEL_SHA256 = "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c"
EXPRESSION_MODEL_URL = (
    "https://media.githubusercontent.com/media/onnx/models/main/"
    "validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
)

# InsightFace "genderage" (via github.com/yakhyo/facial-analysis): numeric age
# (features/age.py) and apparent gender for the man-woman rule (features/gender.py).
AGE_REGRESSOR_PATH = MODEL_DIR / "genderage.onnx"
AGE_REGRESSOR_SHA256 = "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb"
AGE_REGRESSOR_URL = "https://github.com/yakhyo/facial-analysis/releases/download/v0.0.1/genderage.onnx"

# Attractiveness rating (optional): a ResNet-18 trained on SCUT-FBP5500 (1-5 scale),
# converted to ONNX once with scripts/convert_attractiveness_model.py (see that file).
# Non-commercial research use only. Without the file the factor is simply skipped.
ATTRACTIVENESS_MODEL_PATH = MODEL_DIR / "attractiveness_resnet18.onnx"

# ---- Same person in several photos (multi-photo mode) ------------------
# SFace (OpenCV Zoo, Apache-2.0) turns each face into 128 numbers; two faces from
# DIFFERENT uploaded photos whose numbers are similar enough are treated as one
# person, so they are counted and paired once. Faces are compared only with the
# other faces in the same upload: no names, no database, nothing is stored.
SFACE_MODEL_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
SFACE_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
SAME_PERSON_CHECK_ENABLED = os.getenv("SAME_PERSON_CHECK", "1") == "1"
SAME_PERSON_COSINE = 0.40      # cosine similarity (higher = more alike). OpenCV suggests 0.363; 0.40 adds a margin
                               # (different people in our test photos peaked at 0.33, the same person scored 0.9+)
SAME_PERSON_MIN_FACE = 24      # px; smaller faces are not compared

# ---- Adult check (safeguard: possible children are never matched) --------
MIN_FACE_FOR_AGE = 40          # px; smaller faces are too small to check age, so never matched
MIN_SHARPNESS_FOR_AGE = 90     # Laplacian variance at 128 px; blurrier faces (incl. enlarged thumbnails) are refused
ADULT_MIN_AGE = 21             # estimated age must be at least this (margin above 18)
CHILD_SIGNAL_LIMIT = 0.35      # band model's average probability of age 12 or under, across 4 views

# ---- Apparent gender rule -------------------------------------------------
# Predicted pairs must be one man and one woman (users can untick this per analysis).
# Gender read from a face can be wrong, especially for small faces, so the rule uses
# the model's probabilities: from each person's P(male) it works out the chance the
# two look the SAME gender, P(same) = pA*pB + (1-pA)*(1-pB), and blocks the pair when
# that is above GENDER_SAME_LIMIT, i.e. when they more likely look the same than not.
GENDER_RULE_ENABLED = True     # the default; users can switch it off per analysis
GENDER_SAME_LIMIT = 0.5       # 0.7 is more lenient: only clearly same-gender pairs are blocked

# ---- Attribute thresholds (documented in README) -------------------------
SMILE_THRESHOLD = 0.5          # FER+ "happiness" share needed to call a face smiling
OUTFIT_MIN_VISIBLE = 0.4       # fraction of the clothing region that must be inside the photo
LEAN_DEGREES = 7.0             # head tilt (each) that counts as fully leaning in
HEIGHT_COMPARABLE_SIZE_RATIO = 0.7  # faces must be similar in size (similar distance) to compare height

# ---- Upload limits -------------------------------------------------------
MAX_UPLOAD_BYTES = 10 * 1024 * 1024          # 10 MB
MAX_IMAGE_PIXELS = 16_000_000                # 16 MP: keeps memory under the free plan's 512 MB
MIN_IMAGE_SIDE = 64                          # smaller images cannot hold usable faces
MAX_PHOTOS = 5                               # photos per analysis in multi-photo mode
# Larger photos are scaled down to this after checks. Render sets 1600 to stay under 512 MB.
WORKING_MAX_SIDE = int(os.getenv("WORKING_MAX_SIDE", "2400"))

# Smile is only logged (never scored). Its model needs ~70 MB of memory, so Render
# switches it off with SMILE_CHECK=0.
SMILE_CHECK_ENABLED = os.getenv("SMILE_CHECK", "1") == "1"
# OpenCV threads; Render's free plan has one CPU, so 1 saves memory there (0 = OpenCV default).
CV_THREADS = int(os.getenv("CV_THREADS", "0"))
# Low-memory mode (Render): free the face detector and the same-person model after each
# use instead of keeping them loaded. Costs well under a second per analysis.
LOW_MEMORY = os.getenv("LOW_MEMORY", "0") == "1"
ALLOWED_FORMATS = ("jpeg", "png", "webp")

# ---- Detection -----------------------------------------------------------
DETECTION_MAX_SIDE = 1600       # images are downscaled to this for detection speed
# The detector's memory grows with image AREA (~210 MB at 1600x1600). 0 = no area cap.
# Render sets 1_750_000 (a 1600x1067 landscape photo keeps full size; squares shrink to ~1320).
DETECTION_MAX_PIXELS = int(os.getenv("DETECTION_MAX_PIXELS", "0"))
DISPLAY_MAX_SIDE = 1600         # annotated image returned to the browser
SCORE_THRESHOLD = 0.6           # YuNet confidence needed to accept a face
NMS_THRESHOLD = 0.3
TOP_K = 5000
MAX_FACES = 40                  # 40 faces -> 780 pairs; more is kept out of the report
MIN_FACE_SIDE_FOR_QUALITY = 40  # px in the original image; smaller faces are flagged
CROP_MARGIN = 0.25              # extra context around each crop, as a fraction of box size
CROP_SIZE = 192                 # crops are returned as squares of this side (px)

# ---- Quality heuristics (documented in README) ---------------------------
BLUR_LAPLACIAN_VAR = 60.0       # below this, a face crop is flagged as possibly blurred
DARK_MEAN = 50.0                # mean grey level (0-255) below this is flagged dark
BRIGHT_MEAN = 210.0             # above this is flagged over-exposed
LOW_CONTRAST_STD = 25.0         # grey-level std below this is flagged low contrast
LOW_CONFIDENCE = 0.75           # detections between SCORE_THRESHOLD and this are flagged

# ---- Debug log (features and scores only; never images) -------------------
# Each analysis appends one JSON line to logs/analysis_log.jsonl so that wrong
# predictions can be traced to the feature that caused them. Set to False to stop.
DEBUG_LOG_ENABLED = os.getenv("DEBUG_LOG", "1") == "1"   # on locally, off on Render (DEBUG_LOG=0)
DEBUG_LOG_PATH = PROJECT_ROOT / "logs" / "analysis_log.jsonl"


# ---------------------------------------------------------------------------
# Busy server and developer page
# ---------------------------------------------------------------------------
# Analyses run one at a time (memory). A request that has waited this long for its
# turn gets a friendly "busy, try again" message instead of hanging.
ANALYSIS_WAIT_SECONDS = int(os.getenv("ANALYSIS_WAIT_SECONDS", "90"))
# Optional password for the developer page (#/developer). Empty = no password.
# On Render: Environment -> DEVELOPER_PASSWORD.
DEVELOPER_PASSWORD = os.getenv("DEVELOPER_PASSWORD", "")
