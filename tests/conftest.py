"""Shared isolation: fake face recognition and temporary storage for every test."""

import os
import sys
import tempfile
import types

import numpy as np
import pytest

CONFIG_VARS = (
    "APP_ENV", "FLASK_ENV", "FLASK_DEBUG", "DEBUG", "SECRET_KEY", "HOST",
    "FLASK_RUN_HOST", "PORT", "FLASK_RUN_PORT", "SORT_MEMORIES_BASE_DIR",
    "BASE_DIR", "UPLOAD_FOLDER", "UPLOAD_FOLDER_2", "SAVED_DATA_FOLDER",
    "UPLOAD_TEMP_DIR", "TEMP_DIR", "ENROLLMENT_ARCHIVE_PATH",
    "KNOWN_ENCODINGS_PATH", "KNOWN_LABELS_PATH", "ALLOWED_EXTENSIONS",
    "MAX_FILES_PER_REQUEST", "MAX_UPLOAD_SIZE", "MAX_CONTENT_LENGTH",
    "MATCH_DISTANCE", "FACE_MATCH_TOLERANCE", "FACE_MIN_MARGIN",
    "MAX_DASHBOARD_PHOTOS",
)

# Always fake the library, even if installed, so results never depend on dlib.
fake = types.ModuleType("face_recognition")
fake.load_image_file = lambda source: np.zeros((1, 1, 3), dtype=np.uint8)
fake.face_locations = lambda image: []
fake.face_encodings = lambda image, locations: []
fake.face_distance = lambda known, face: np.linalg.norm(known - face, axis=1)
fake.compare_faces = lambda known, face, tolerance=0.6: []
sys.modules["face_recognition"] = fake

# Importing final creates an app and its folders; keep them out of the project.
_original_env = dict(os.environ)
_import_dir = tempfile.TemporaryDirectory()
for _name in CONFIG_VARS:
    os.environ.pop(_name, None)
os.environ["SORT_MEMORIES_BASE_DIR"] = _import_dir.name
import final  # noqa: E402

os.environ.clear()
os.environ.update(_original_env)


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path_factory, monkeypatch):
    """Ignore the developer's settings and point the global app at fresh folders."""
    for name in CONFIG_VARS:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path_factory.mktemp("app")
    monkeypatch.chdir(root)
    defaults = final.load_config({"TESTING": True})
    for key, value in defaults.items():
        monkeypatch.setitem(final.facerecog.config, key, value)
