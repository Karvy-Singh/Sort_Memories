import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from werkzeug.datastructures import FileStorage

import final


def make_image(image_format="JPEG"):
    image = Image.new("RGB", (100, 100), color="red")
    stream = io.BytesIO()
    image.save(stream, format=image_format)
    stream.seek(0)
    return stream


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(final.facerecog.config, "KNOWN_ENCODINGS_PATH", str(tmp_path / "known_encodings.npy"))
    monkeypatch.setitem(final.facerecog.config, "KNOWN_LABELS_PATH", str(tmp_path / "known_labels.npy"))
    monkeypatch.setitem(final.facerecog.config, "ENROLLMENT_ARCHIVE_PATH", str(tmp_path / "enrollment.npz"))
    monkeypatch.setitem(final.facerecog.config, "SAVED_DATA_FOLDER", str(tmp_path / "saved_data"))
    monkeypatch.setitem(final.facerecog.config, "TESTING", True)
    monkeypatch.setitem(final.facerecog.config, "MAX_CONTENT_LENGTH", 10 * 1024 * 1024)
    with final.facerecog.test_client() as client:
        yield client


@pytest.fixture
def enrolled_client(client):
    np.save(final.facerecog.config["KNOWN_ENCODINGS_PATH"], np.zeros((1, 128)))
    np.save(final.facerecog.config["KNOWN_LABELS_PATH"], [1])
    return client


def test_valid_jpeg():
    uploaded_file = FileStorage(
        stream=make_image("JPEG"),
        filename="photo.jpg"
    )

    valid, result = final.validate_image(uploaded_file)

    assert valid is True
    assert result == "photo.jpg"


def test_valid_png():
    uploaded_file = FileStorage(
        stream=make_image("PNG"),
        filename="photo.png"
    )

    valid, result = final.validate_image(uploaded_file)

    assert valid is True
    assert result == "photo.png"


def test_reject_unsupported_extension():
    uploaded_file = FileStorage(
        stream=io.BytesIO(b"not an image"),
        filename="document.txt"
    )

    valid, message = final.validate_image(uploaded_file)

    assert valid is False
    assert "Only JPG" in message


def test_reject_empty_file():
    uploaded_file = FileStorage(
        stream=io.BytesIO(b""),
        filename="empty.jpg"
    )

    valid, message = final.validate_image(uploaded_file)

    assert valid is False
    assert "empty" in message.lower()


def test_reject_empty_filename():
    uploaded_file = FileStorage(
        stream=make_image("JPEG"),
        filename=""
    )

    valid, message = final.validate_image(uploaded_file)

    assert valid is False


def test_reject_corrupted_image():
    uploaded_file = FileStorage(
        stream=io.BytesIO(b"this is not a real image"),
        filename="broken.jpg"
    )

    valid, message = final.validate_image(uploaded_file)

    assert valid is False
    assert "Invalid or corrupted image" in message


def test_reject_mismatched_extension():
    uploaded_file = FileStorage(
        stream=make_image("PNG"),
        filename="photo.jpg"
    )

    valid, message = final.validate_image(uploaded_file)

    assert valid is False
    assert "does not match" in message


def test_reject_oversized_file(monkeypatch):
    monkeypatch.setitem(final.facerecog.config, "MAX_UPLOAD_SIZE", 10)

    uploaded_file = FileStorage(
        stream=make_image("JPEG"),
        filename="large.jpg"
    )

    valid, message = final.validate_image(uploaded_file)

    assert valid is False
    assert "maximum allowed size" in message


def test_keep_duplicate_filenames_separate(tmp_path):
    first = FileStorage(
        stream=make_image("JPEG"),
        filename="same.jpg"
    )
    second = FileStorage(
        stream=make_image("JPEG"),
        filename="same.jpg"
    )

    first_path, error = final.save_to_temp(first, str(tmp_path))
    assert not error
    second_path, error = final.save_to_temp(second, str(tmp_path))
    assert not error
    assert first_path != second_path
    assert len(list(tmp_path.iterdir())) == 2


def test_prevent_overwriting_existing_file(tmp_path):
    existing_file = tmp_path / "photo.jpg"
    existing_file.write_bytes(b"original content")

    uploaded_file = FileStorage(
        stream=make_image("JPEG"),
        filename="photo.jpg"
    )

    saved_path, error = final.save_to_temp(uploaded_file, str(tmp_path))
    assert not error
    assert saved_path != str(existing_file)
    assert existing_file.read_bytes() == b"original content"


def test_reference_rejects_unsupported_file(client):
    response = client.post("/upload", data={
        "action": "create", "name": "Aman",
        "files[]": (io.BytesIO(b"not an image"), "document.txt")
    }, follow_redirects=True)
    assert b"Only JPG" in response.data
    assert not final.load_enrollment().names


def test_group_skips_unsupported_file(enrolled_client):
    response = enrolled_client.post("/recog", data={
        "files[]": (io.BytesIO(b"not an image"), "document.txt")
    })
    result = response.get_json()["results"][0]
    assert result["status"] == "skipped"
    assert "Only JPG" in result["reason"]


def test_reference_with_no_face_shows_feedback(client, monkeypatch):
    monkeypatch.setattr(
        final.face_recognition,
        "load_image_file",
        lambda path: np.zeros((100, 100, 3), dtype=np.uint8)
    )
    monkeypatch.setattr(
        final.face_recognition,
        "face_locations",
        lambda image: []
    )

    response = client.post(
        "/upload",
        data={"action": "create", "name": "Aman", "files[]": (make_image("JPEG"), "reference.jpg")},
        follow_redirects=True
    )

    assert b"No face found" in response.data


def test_valid_group_upload(enrolled_client, monkeypatch):
    processed = []

    def load_image(path):
        assert Path(path).is_file()
        processed.append(Path(path))
        return np.zeros((100, 100, 3), dtype=np.uint8)

    monkeypatch.setattr(final.face_recognition, "load_image_file", load_image)
    monkeypatch.setattr(
        final.face_recognition,
        "face_locations",
        lambda image: []
    )

    response = enrolled_client.post(
        "/recog",
        data={"files[]": (make_image("JPEG"), "group.jpg")},
        content_type="multipart/form-data",
        follow_redirects=True
    )

    assert response.status_code == 200
    assert response.get_json()["results"][0]["status"] == "no_match"
    assert processed[0].name == "group.jpg"
    assert not processed[0].exists()


@pytest.mark.parametrize("route", ["/upload", "/recog"])
def test_routes_reject_oversized_requests(enrolled_client, route):
    final.facerecog.config["MAX_CONTENT_LENGTH"] = 100

    response = enrolled_client.post(
        route,
        data={
            "files[]": (io.BytesIO(b"x" * 200), "large.jpg")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 413
    assert "too large" in response.get_json()["error"]