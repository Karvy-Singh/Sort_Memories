import io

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
def client():
    final.facerecog.config.update(
        TESTING=True,
        MAX_CONTENT_LENGTH=10 * 1024 * 1024
    )
    with final.facerecog.test_client() as client:
        yield client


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
    monkeypatch.setattr(final, "MAX_UPLOAD_SIZE", 10)

    uploaded_file = FileStorage(
        stream=make_image("JPEG"),
        filename="large.jpg"
    )

    valid, message = final.validate_image(uploaded_file)

    assert valid is False
    assert "maximum allowed size" in message


def test_reject_duplicate_filenames(tmp_path):
    first = FileStorage(
        stream=make_image("JPEG"),
        filename="same.jpg"
    )
    second = FileStorage(
        stream=make_image("JPEG"),
        filename="same.jpg"
    )

    files, error, status = final.validate_upload_batch(
        [first, second], str(tmp_path)
    )

    assert files is None
    assert "Duplicate filenames" in error
    assert status == 409


def test_prevent_overwriting_existing_file(tmp_path):
    existing_file = tmp_path / "photo.jpg"
    existing_file.write_bytes(b"original content")

    uploaded_file = FileStorage(
        stream=make_image("JPEG"),
        filename="photo.jpg"
    )

    saved_path = final.save_upload(
        uploaded_file, str(tmp_path), "photo.jpg"
    )

    assert saved_path is None
    assert existing_file.read_bytes() == b"original content"


@pytest.mark.parametrize("route", ["/upload", "/recog"])
def test_routes_reject_unsupported_files(client, route):
    response = client.post(
        route,
        data={
            "files[]": (io.BytesIO(b"not an image"), "document.txt")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400
    assert b"Only JPG" in response.data


def test_valid_reference_upload(
    client, tmp_path, monkeypatch
):
    upload_folder = tmp_path / "uploads"
    upload_folder.mkdir()

    monkeypatch.setattr(final, "UPLOAD_FOLDER", str(upload_folder))
    monkeypatch.setattr(
        final.face_recognition,
        "load_image_file",
        lambda path: np.zeros((100, 100, 3), dtype=np.uint8)
    )

    monkeypatch.setattr(
        final.face_recognition,
        "face_locations",
        lambda image: [(0, 100, 100, 0)]
    )

    monkeypatch.setattr(
        final.face_recognition,
        "face_encodings",
        lambda image, locations: [np.array([0.1, 0.2, 0.3])]
    )

    response = client.post(
        "/upload",
        data={"files[]": (make_image("JPEG"), "reference.jpg")},
        content_type="multipart/form-data"
    )

    assert response.status_code == 200
    assert response.is_json
    assert response.get_json()["saved"] == 1
    assert (upload_folder / "reference.jpg").exists()

def test_valid_group_upload(
    client, tmp_path, monkeypatch
):
    upload_folder = tmp_path / "uploads2"
    saved_folder = tmp_path / "saved_data"
    upload_folder.mkdir()
    saved_folder.mkdir()

    encodings_path = str(tmp_path / "known_encodings.npy")
    labels_path = str(tmp_path / "known_labels.npy")

    np.save(encodings_path, np.array([[0.1, 0.2]]))
    np.save(labels_path, np.array([1]))

    monkeypatch.setattr(final, "UPLOAD_FOLDER_2", str(upload_folder))
    monkeypatch.setattr(final, "SAVED_DATA_FOLDER", str(saved_folder))
    monkeypatch.setattr(final, "KNOWN_ENCODINGS_PATH", encodings_path)
    monkeypatch.setattr(final, "KNOWN_LABELS_PATH", labels_path)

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
        "/recog",
        data={"files[]": (make_image("JPEG"), "group.jpg")},
        content_type="multipart/form-data",
        follow_redirects=True
    )

    assert response.status_code == 200
    assert (upload_folder / "group.jpg").exists()

@pytest.mark.parametrize("route", ["/upload", "/recog"])
def test_routes_reject_oversized_requests(client, route):
    final.facerecog.config["MAX_CONTENT_LENGTH"] = 100

    response = client.post(
        route,
        data={
            "files[]": (io.BytesIO(b"x" * 200), "large.jpg")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 413
    assert b"Upload too large" in response.data