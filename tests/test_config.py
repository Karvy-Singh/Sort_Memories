"""Tests for application configuration and isolated temporary directory usage."""

import importlib.util
import io
import os
import sys
import types

import numpy as np
import pytest
from PIL import Image

import config

if importlib.util.find_spec("face_recognition") is None:
    _stub = types.ModuleType("face_recognition")
    _stub.load_image_file = lambda path: np.zeros((100, 100, 3), dtype=np.uint8)
    _stub.face_locations = lambda image: []
    _stub.face_encodings = lambda image, locations: []
    _stub.face_distance = lambda known, enc: np.array([])
    _stub.compare_faces = lambda known, face, tolerance=0.6: []
    sys.modules["face_recognition"] = _stub

import final


def make_image_bytes(image_format="JPEG"):
    image = Image.new("RGB", (64, 64), color="blue")
    stream = io.BytesIO()
    image.save(stream, format=image_format)
    stream.seek(0)
    return stream


def make_isolated_app(tmp_path, **extra):
    saved_dir = tmp_path / "saved"
    upload_dir = tmp_path / "uploads"
    upload_dir_2 = tmp_path / "uploads2"
    temp_dir = tmp_path / "tmp_uploads"
    data_dir = tmp_path / "encodings"
    settings = {
        "TESTING": True,
        "DEBUG": False,
        "UPLOAD_FOLDER": str(upload_dir),
        "UPLOAD_FOLDER_2": str(upload_dir_2),
        "SAVED_DATA_FOLDER": str(saved_dir),
        "UPLOAD_TEMP_DIR": str(temp_dir),
        "ENROLLMENT_ARCHIVE_PATH": str(data_dir / "enrollment.npz"),
        "KNOWN_ENCODINGS_PATH": str(data_dir / "known_encodings.npy"),
        "KNOWN_LABELS_PATH": str(data_dir / "known_labels.npy"),
    }
    settings.update(extra)
    return final.create_app(settings)


def test_default_configuration_values(monkeypatch):
    for var in (
        "APP_ENV",
        "FLASK_ENV",
        "FLASK_DEBUG",
        "DEBUG",
        "SECRET_KEY",
        "HOST",
        "FLASK_RUN_HOST",
        "PORT",
        "FLASK_RUN_PORT",
        "SORT_MEMORIES_BASE_DIR",
        "BASE_DIR",
        "UPLOAD_FOLDER",
        "UPLOAD_FOLDER_2",
        "SAVED_DATA_FOLDER",
        "UPLOAD_TEMP_DIR",
        "TEMP_DIR",
        "ENROLLMENT_ARCHIVE_PATH",
        "KNOWN_ENCODINGS_PATH",
        "KNOWN_LABELS_PATH",
        "ALLOWED_EXTENSIONS",
        "MAX_FILES_PER_REQUEST",
        "MAX_UPLOAD_SIZE",
        "MAX_CONTENT_LENGTH",
        "MATCH_DISTANCE",
        "FACE_MATCH_TOLERANCE",
        "MAX_DASHBOARD_PHOTOS",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = config.load_config()

    assert cfg["APP_ENV"] == "production"
    assert cfg["DEBUG"] is False
    assert cfg["TESTING"] is False
    assert cfg["SECRET_KEY"]
    assert cfg["HOST"] == "127.0.0.1"
    assert cfg["PORT"] == 5000
    assert cfg["UPLOAD_TEMP_DIR"] is None
    assert cfg["UPLOAD_FOLDER"] == os.path.join(os.getcwd(), "uploads")
    assert cfg["UPLOAD_FOLDER_2"] == os.path.join(os.getcwd(), "uploads2")
    assert cfg["SAVED_DATA_FOLDER"] == os.path.join(os.getcwd(), "saved_data")
    assert cfg["ENROLLMENT_ARCHIVE_PATH"] == os.path.join(os.getcwd(), "enrollment.npz")
    assert cfg["KNOWN_ENCODINGS_PATH"] == os.path.join(os.getcwd(), "known_encodings.npy")
    assert cfg["KNOWN_LABELS_PATH"] == os.path.join(os.getcwd(), "known_labels.npy")
    assert cfg["ALLOWED_EXTENSIONS"] == {"jpg", "jpeg", "png"}
    assert cfg["MAX_FILES_PER_REQUEST"] == 100
    assert cfg["MAX_UPLOAD_SIZE"] == 10 * 1024 * 1024
    assert cfg["MAX_CONTENT_LENGTH"] == 200 * 1024 * 1024
    assert cfg["MATCH_DISTANCE"] == 0.5
    assert cfg["MAX_DASHBOARD_PHOTOS"] == 12


def test_environment_variable_overrides(monkeypatch, tmp_path):
    base_dir = tmp_path / "workspace"
    monkeypatch.setenv("BASE_DIR", str(base_dir))
    monkeypatch.setenv("SECRET_KEY", "test-secret-key")
    monkeypatch.setenv("UPLOAD_FOLDER", "up1")
    monkeypatch.setenv("UPLOAD_FOLDER_2", "up2")
    monkeypatch.setenv("SAVED_DATA_FOLDER", "results")
    monkeypatch.setenv("UPLOAD_TEMP_DIR", "staging")
    monkeypatch.setenv("ENROLLMENT_ARCHIVE_PATH", "store/people.npz")
    monkeypatch.setenv("KNOWN_ENCODINGS_PATH", "store/enc.npy")
    monkeypatch.setenv("KNOWN_LABELS_PATH", "store/lbl.npy")
    monkeypatch.setenv("MATCH_DISTANCE", "0.42")
    monkeypatch.setenv("MAX_UPLOAD_SIZE", "2048")
    monkeypatch.setenv("MAX_CONTENT_LENGTH", "8192")
    monkeypatch.setenv("MAX_FILES_PER_REQUEST", "5")
    monkeypatch.setenv("MAX_DASHBOARD_PHOTOS", "6")
    monkeypatch.setenv("ALLOWED_EXTENSIONS", "jpg,png")
    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("PORT", "8080")

    cfg = config.load_config()

    assert cfg["SECRET_KEY"] == "test-secret-key"
    assert cfg["BASE_DIR"] == str(base_dir)
    assert cfg["UPLOAD_FOLDER"] == str(base_dir / "up1")
    assert cfg["UPLOAD_FOLDER_2"] == str(base_dir / "up2")
    assert cfg["SAVED_DATA_FOLDER"] == str(base_dir / "results")
    assert cfg["UPLOAD_TEMP_DIR"] == str(base_dir / "staging")
    assert cfg["ENROLLMENT_ARCHIVE_PATH"] == str(base_dir / "store" / "people.npz")
    assert cfg["KNOWN_ENCODINGS_PATH"] == str(base_dir / "store" / "enc.npy")
    assert cfg["KNOWN_LABELS_PATH"] == str(base_dir / "store" / "lbl.npy")
    assert cfg["MATCH_DISTANCE"] == pytest.approx(0.42)
    assert cfg["MAX_UPLOAD_SIZE"] == 2048
    assert cfg["MAX_CONTENT_LENGTH"] == 8192
    assert cfg["MAX_FILES_PER_REQUEST"] == 5
    assert cfg["MAX_DASHBOARD_PHOTOS"] == 6
    assert cfg["ALLOWED_EXTENSIONS"] == {"jpg", "png"}
    assert cfg["HOST"] == "0.0.0.0"
    assert cfg["PORT"] == 8080


def test_debug_mode_safety(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("FLASK_ENV", raising=False)
    monkeypatch.delenv("FLASK_DEBUG", raising=False)
    monkeypatch.delenv("DEBUG", raising=False)
    assert config.load_config()["DEBUG"] is False

    # Development enables debug unless explicitly turned off.
    monkeypatch.setenv("APP_ENV", "development")
    assert config.load_config()["DEBUG"] is True
    monkeypatch.setenv("FLASK_DEBUG", "0")
    assert config.load_config()["DEBUG"] is False

    # Production never enables debug even if DEBUG/FLASK_DEBUG is set.
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("FLASK_DEBUG", "1")
    monkeypatch.setenv("DEBUG", "true")
    assert config.load_config()["DEBUG"] is False

    # Testing sets TESTING=True and keeps DEBUG=False by default.
    monkeypatch.delenv("FLASK_DEBUG", raising=False)
    monkeypatch.delenv("DEBUG", raising=False)
    monkeypatch.setenv("APP_ENV", "testing")
    cfg = config.load_config()
    assert cfg["TESTING"] is True
    assert cfg["DEBUG"] is False


@pytest.mark.parametrize(
    "env_var,value",
    [
        ("APP_ENV", "staging"),
        ("MATCH_DISTANCE", "0"),
        ("MATCH_DISTANCE", "-0.2"),
        ("MATCH_DISTANCE", "not-a-number"),
        ("MAX_UPLOAD_SIZE", "0"),
        ("MAX_CONTENT_LENGTH", "abc"),
        ("MAX_FILES_PER_REQUEST", "0"),
        ("PORT", "70000"),
        ("ALLOWED_EXTENSIONS", "gif"),
    ],
)
def test_invalid_environment_values_raise(monkeypatch, env_var, value):
    monkeypatch.setenv(env_var, value)
    with pytest.raises(ValueError):
        config.load_config()


def test_enrollment_and_recog_use_configured_paths(tmp_path, monkeypatch):
    app = make_isolated_app(tmp_path)
    seen_recog_paths = []

    def fake_load(source):
        if isinstance(source, str):
            seen_recog_paths.append(source)
        return np.zeros((64, 64, 3), dtype=np.uint8)

    monkeypatch.setattr(final.face_recognition, "load_image_file", fake_load)
    monkeypatch.setattr(final.face_recognition, "face_locations", lambda img: [(0, 40, 40, 0)])
    monkeypatch.setattr(
        final.face_recognition,
        "face_encodings",
        lambda img, locs: [np.zeros(128, dtype=float)],
    )
    monkeypatch.setattr(
        final.face_recognition,
        "face_distance",
        lambda known, enc: np.array([0.1]),
    )

    with app.test_client() as client:
        enroll_resp = client.post(
            "/upload",
            data={
                "action": "create",
                "name": "Aman",
                "files[]": (make_image_bytes("JPEG"), "person.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert enroll_resp.status_code == 200
        assert b"Saved 1 photo for Aman" in enroll_resp.data
        assert os.path.isfile(app.config["ENROLLMENT_ARCHIVE_PATH"])

        recog_resp = client.post(
            "/recog",
            data={"files[]": (make_image_bytes("JPEG"), "group.jpg")},
            content_type="multipart/form-data",
        )

    assert recog_resp.status_code == 200
    assert recog_resp.get_json()["saved"] == 1
    assert len(seen_recog_paths) == 1
    assert os.path.commonpath([seen_recog_paths[0], app.config["UPLOAD_FOLDER_2"]]) == app.config["UPLOAD_FOLDER_2"]
    assert not os.path.exists(seen_recog_paths[0])  # staging file cleaned up
    assert os.path.isfile(os.path.join(app.config["SAVED_DATA_FOLDER"], "group.jpg"))


def test_recog_respects_configured_match_distance_and_saved_folder(tmp_path, monkeypatch):
    app = make_isolated_app(tmp_path, MATCH_DISTANCE=0.25)
    os.makedirs(os.path.dirname(app.config["KNOWN_ENCODINGS_PATH"]), exist_ok=True)
    np.save(app.config["KNOWN_ENCODINGS_PATH"], np.zeros((1, 128)))
    np.save(app.config["KNOWN_LABELS_PATH"], np.array([1]))

    monkeypatch.setattr(
        final.face_recognition,
        "load_image_file",
        lambda path: np.zeros((64, 64, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(final.face_recognition, "face_locations", lambda img: [(0, 40, 40, 0)])
    monkeypatch.setattr(
        final.face_recognition,
        "face_encodings",
        lambda img, locs: [np.full(128, 0.3)],
    )
    monkeypatch.setattr(
        final.face_recognition,
        "face_distance",
        lambda known, enc: np.array([0.3]),
    )

    with app.test_client() as client:
        strict_resp = client.post(
            "/recog",
            data={"files[]": (make_image_bytes("JPEG"), "group.jpg")},
            content_type="multipart/form-data",
        )
        assert strict_resp.status_code == 200
        assert strict_resp.get_json()["saved"] == 0

        # Loosen threshold in config without touching application code.
        app.config["MATCH_DISTANCE"] = 0.4
        loose_resp = client.post(
            "/recog",
            data={"files[]": (make_image_bytes("JPEG"), "group.jpg")},
            content_type="multipart/form-data",
        )
        assert loose_resp.status_code == 200
        payload = loose_resp.get_json()
        assert payload["saved"] == 1
        assert payload["folder"] == "saved"
        assert os.path.isfile(os.path.join(app.config["SAVED_DATA_FOLDER"], "group.jpg"))

        served = client.get("/saved/group.jpg")
        assert served.status_code == 200
        served.close()


def test_upload_limits_and_dashboard_count_come_from_config(tmp_path):
    app = make_isolated_app(
        tmp_path,
        MAX_UPLOAD_SIZE=10,
        MAX_CONTENT_LENGTH=4096,
        MAX_FILES_PER_REQUEST=1,
        MAX_DASHBOARD_PHOTOS=1,
    )
    for idx in range(2):
        img = Image.new("RGB", (20, 20), color="green")
        img.save(os.path.join(app.config["SAVED_DATA_FOLDER"], f"kept_{idx}.jpg"), format="JPEG")

    with app.test_client() as client:
        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert home_resp.data.count(b"Kept photo ") == 1

        too_many_resp = client.post(
            "/upload",
            data={
                "action": "create",
                "name": "Aman",
                "files[]": [
                    (io.BytesIO(b"a"), "a.jpg"),
                    (io.BytesIO(b"b"), "b.jpg"),
                ],
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert too_many_resp.status_code == 200
        assert b"at most 1" in too_many_resp.data

        oversized_file_resp = client.post(
            "/upload",
            data={
                "action": "create",
                "name": "Aman",
                "files[]": (make_image_bytes("JPEG"), "too_big_file.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert oversized_file_resp.status_code == 200
        assert b"maximum allowed size" in oversized_file_resp.data

        oversized_req = client.post(
            "/upload",
            data={"files[]": (io.BytesIO(b"x" * 5000), "big.jpg")},
            content_type="multipart/form-data",
        )
        assert oversized_req.status_code == 413
