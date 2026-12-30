
import pytest
from PIL import Image

import final

@pytest.fixture
def results_client(tmp_path, monkeypatch):
    results_dir = tmp_path / "saved_data"
    results_dir.mkdir()

    monkeypatch.setitem(
        final.facerecog.config, "SAVED_DATA_FOLDER", str(results_dir)
    )
    monkeypatch.setitem(final.facerecog.config, "TESTING", True)

    with final.facerecog.test_client() as client:
        yield client, results_dir


def create_image(path):
    Image.new("RGB", (100, 100), color="red").save(path)


def test_results_page_empty(results_client):
    client, results_dir = results_client

    response = client.get("/results")

    assert response.status_code == 200
    assert b"No matched photos yet!" in response.data


def test_results_page_displays_images(results_client):
    client, results_dir = results_client

    create_image(results_dir / "photo.jpg")

    response = client.get("/results")

    assert response.status_code == 200
    assert b"photo.jpg" in response.data


def test_corrupted_images_are_skipped(results_client):
    client, results_dir = results_client

    (results_dir / "broken.jpg").write_bytes(b"not an image")
    create_image(results_dir / "valid.jpg")

    images = final.get_result_images()

    assert images == ["valid.jpg"]


def test_image_preview(results_client):
    client, results_dir = results_client

    create_image(results_dir / "photo.jpg")

    response = client.get("/results/image/photo.jpg")

    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"


def test_image_download(results_client):
    client, results_dir = results_client

    create_image(results_dir / "photo.jpg")

    response = client.get("/results/download/photo.jpg")

    assert response.status_code == 200
    assert response.headers["Content-Disposition"].startswith(
        "attachment"
    )


@pytest.mark.parametrize(
    "filename",
    [
        "../known_encodings.npy",
        "../../etc/passwd",
        "document.txt",
        "missing.jpg",
    ],
)
def test_invalid_image_requests_return_404(
    results_client, filename
):
    client, results_dir = results_client

    response = client.get(
        f"/results/image/{filename}"
    )

    assert response.status_code == 404


def test_clear_results(results_client):
    client, results_dir = results_client

    create_image(results_dir / "photo.jpg")
    create_image(results_dir / "another.png")

    response = client.post("/results/clear")

    assert response.status_code == 302
    assert list(results_dir.iterdir()) == []


def test_clear_results_does_not_delete_outside_files(
    results_client, tmp_path
):
    client, results_dir = results_client

    outside_file = tmp_path / "important.txt"
    outside_file.write_text("Keep this file!")

    create_image(results_dir / "photo.jpg")

    client.post("/results/clear")

    assert outside_file.exists()
    assert outside_file.read_text() == "Keep this file!"


def test_clear_results_preserves_subdirectories(results_client):
    client, results_dir = results_client

    subdirectory = results_dir / "important_folder"
    subdirectory.mkdir()
    (subdirectory / "keep.txt").write_text("Keep me")

    create_image(results_dir / "photo.jpg")

    client.post("/results/clear")

    assert subdirectory.exists()
    assert (subdirectory / "keep.txt").exists()


from io import BytesIO


def setup_recognition_test(monkeypatch, tmp_path):
    """Prepare isolated folders and mocked face recognition."""

    upload_dir = tmp_path / "uploads"
    upload_dir_2 = tmp_path / "uploads2"
    results_dir = tmp_path / "saved_data"

    for folder in (upload_dir, upload_dir_2, results_dir):
        folder.mkdir(exist_ok=True)

    monkeypatch.setitem(final.facerecog.config, "UPLOAD_FOLDER", str(upload_dir))
    monkeypatch.setitem(final.facerecog.config, "UPLOAD_FOLDER_2", str(upload_dir_2))
    monkeypatch.setitem(final.facerecog.config, "SAVED_DATA_FOLDER", str(results_dir))

    encodings_path = tmp_path / "known_encodings.npy"
    labels_path = tmp_path / "known_labels.npy"
    archive_path = tmp_path / "enrollment.npz"

    import numpy as np

    np.save(encodings_path, np.array([[0.1, 0.2, 0.3]]))
    np.save(labels_path, np.array([1]))

    monkeypatch.setitem(final.facerecog.config, "KNOWN_ENCODINGS_PATH", str(encodings_path))
    monkeypatch.setitem(final.facerecog.config, "KNOWN_LABELS_PATH", str(labels_path))
    monkeypatch.setitem(final.facerecog.config, "ENROLLMENT_ARCHIVE_PATH", str(archive_path))

    monkeypatch.setattr(
        final.face_recognition,
        "load_image_file",
        lambda path: "mock-image"
    )
    monkeypatch.setattr(
        final.face_recognition,
        "face_locations",
        lambda image: [(0, 100, 100, 0)]
    )
    monkeypatch.setattr(
        final.face_recognition,
        "face_encodings",
        lambda image, locations: [[0.1, 0.2, 0.3]]
    )
    monkeypatch.setattr(
        final.face_recognition,
        "compare_faces",
        lambda known, face, tolerance: [True]
    )
    monkeypatch.setattr(
        final.face_recognition,
        "face_distance",
        lambda known, face: [0.1]
    )

    return results_dir

def make_test_upload(filename):
    #Create a valid JPEG upload in memory.
    image = BytesIO()
    Image.new("RGB", (100, 100), color="red").save(image, format="JPEG")
    image.seek(0)
    return (image, filename)


def test_results_after_one_processing_run(
    results_client, monkeypatch, tmp_path
):
    client, _ = results_client
    results_dir = setup_recognition_test(monkeypatch, tmp_path)

    response = client.post(
        "/recog",
        data={"files[]": [make_test_upload("group1.jpg")]},
        content_type="multipart/form-data"
    )

    assert response.status_code == 200
    assert response.is_json
    assert response.get_json()["saved"] == 1

    assert (results_dir / "group1.jpg").is_file()

    gallery = client.get("/results")
    assert gallery.status_code == 200
    assert b"group1.jpg" in gallery.data


def test_results_after_multiple_processing_runs(
    results_client, monkeypatch, tmp_path
):
    client, _ = results_client
    results_dir = setup_recognition_test(monkeypatch, tmp_path)

    first_response = client.post(
        "/recog",
        data={"files[]": [make_test_upload("group1.jpg")]},
        content_type="multipart/form-data"
    )
    assert first_response.status_code == 200
    assert first_response.get_json()["saved"] == 1

    second_response = client.post(
        "/recog",
        data={"files[]": [make_test_upload("group2.jpg")]},
        content_type="multipart/form-data"
    )
    assert second_response.status_code == 200
    assert second_response.get_json()["saved"] == 1

    gallery = client.get("/results")

    assert gallery.status_code == 200
    assert b"group1.jpg" in gallery.data
    assert b"group2.jpg" in gallery.data
    assert (results_dir / "group1.jpg").is_file()
    assert (results_dir / "group2.jpg").is_file()
