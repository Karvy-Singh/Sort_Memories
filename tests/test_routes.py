"""Route, failure-path, matching and storage-cleanup tests."""

import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import final


def image_bytes(color="red"):
    stream = io.BytesIO()
    Image.new("RGB", (20, 20), color=color).save(stream, format="PNG")
    return stream.getvalue()


def upload(name="group.png", data=None):
    return (io.BytesIO(image_bytes() if data is None else data), name)


def folder(key):
    return Path(final.facerecog.config[key])


def files_in(key):
    return sorted(p.name for p in folder(key).glob("*"))


def vector(value):
    return np.full(128, value, dtype=float)


@pytest.fixture
def client():
    return final.facerecog.test_client()


@pytest.fixture
def enrolled(client):
    """Two people whose encodings are far apart."""
    np.savez(
        folder("ENROLLMENT_ARCHIVE_PATH"),
        people_ids=[1, 2], people_names=["Aman", "Riya"], encoding_ids=[1, 2],
        encodings=np.array([vector(0), vector(1)]), next_id=3,
    )
    return client


@pytest.fixture
def scene(monkeypatch):
    """Script the faces found in each group photo, keyed by file name."""
    photos = {}
    library = final.face_recognition
    monkeypatch.setattr(library, "load_image_file", lambda path: os.path.basename(path))
    monkeypatch.setattr(library, "face_locations", lambda name: list(range(len(photos[name]))))
    monkeypatch.setattr(library, "face_encodings", lambda name, _: [vector(v) for v in photos[name]])
    return photos


def sort(client, *files, **fields):
    return client.post("/recog", data={"files[]": list(files), **fields})


@pytest.mark.parametrize("route", ["/", "/upload", "/recog", "/results"])
def test_pages_load_without_any_data(client, route):
    assert client.get(route).status_code == 200


def test_sorting_without_references_is_refused(client):
    response = sort(client, upload())
    assert response.status_code == 409
    assert response.json["next"] == "/upload"


@pytest.mark.parametrize("present", ["KNOWN_ENCODINGS_PATH", "KNOWN_LABELS_PATH"])
def test_half_missing_reference_files(client, present):
    np.save(folder(present), np.array([1]))
    assert client.get("/recog").status_code == 400
    assert sort(client, upload()).status_code == 400
    home = client.get("/")
    assert home.status_code == 200
    assert b"restore both original .npy files" in home.data


BAD_UPLOADS = [
    ("empty.png", b"", 400, "empty"),
    ("notes.txt", b"hello", 400, "Only JPG"),
    ("broken.png", b"not an image", 400, "corrupted"),
    ("truncated.png", image_bytes()[:40], 400, "corrupted"),
    ("wrong.jpg", image_bytes(), 400, "does not match"),
]


@pytest.mark.parametrize("name,data,status,message", BAD_UPLOADS)
def test_one_bad_file_rejects_the_whole_group_batch(enrolled, name, data, status, message):
    response = sort(enrolled, upload("good.png"), upload(name, data))
    assert response.status_code == status
    assert message in response.json["error"]
    assert files_in("UPLOAD_FOLDER_2") == []
    assert files_in("SAVED_DATA_FOLDER") == []


@pytest.mark.parametrize("name,data,status,message", BAD_UPLOADS)
def test_bad_reference_is_not_enrolled(client, name, data, status, message):
    response = client.post(
        "/upload",
        data={"action": "create", "name": "Aman", "files[]": upload(name, data)},
        follow_redirects=True,
    )
    assert message.encode() in response.data
    assert not folder("ENROLLMENT_ARCHIVE_PATH").exists()


def test_group_upload_without_files(enrolled):
    response = enrolled.post("/recog")
    assert response.status_code == 400
    assert response.json["error"] == "No files selected."


def test_duplicate_names_in_one_batch(enrolled):
    response = sort(enrolled, upload(), upload())
    assert response.status_code == 409
    assert files_in("UPLOAD_FOLDER_2") == []


def test_requests_use_separate_staging_directories(enrolled, monkeypatch):
    folder("UPLOAD_FOLDER_2").mkdir()
    existing = folder("UPLOAD_FOLDER_2") / "group.png"
    existing.write_bytes(b"original")
    request_folders = []
    load = final.face_recognition.load_image_file

    def record_path(path):
        staged = Path(path)
        assert staged.is_file()
        request_folders.append(staged.parent)
        return load(path)

    monkeypatch.setattr(final.face_recognition, "load_image_file", record_path)
    for _ in range(2):
        response = sort(enrolled, upload())
        assert response.status_code == 200
        assert response.json["results"][0]["status"] == "no_match"

    assert len(set(request_folders)) == 2
    assert all(path.parent == existing.parent and not path.exists() for path in request_folders)
    assert existing.read_bytes() == b"original"


@pytest.mark.parametrize(
    "faces,rule,passed,reason",
    [
        ([], "all", False, "No faces detected"),
        ([5], "all", False, "No known faces matched"),
        ([0], "all", False, "Missing Riya"),
        ([0], "any", True, "At least one selected person matched"),
        ([0, 1, 5], "all", True, "All selected people matched"),
    ],
)
def test_matching_outcomes(enrolled, scene, faces, rule, passed, reason):
    scene["group.png"] = faces
    response = sort(enrolled, upload(), people=["1", "2"], rule=rule)
    result = response.json["results"][0]
    assert (result["passed"], result["reason"]) == (passed, reason)
    assert files_in("SAVED_DATA_FOLDER") == (["group.png"] if passed else [])
    assert files_in("UPLOAD_FOLDER_2") == []


def test_one_processing_error_does_not_stop_the_batch(enrolled, scene, monkeypatch):
    scene["good.png"] = [0, 1]
    load = final.face_recognition.load_image_file

    def fail_on_bad(path):
        if path.endswith("bad.png"):
            raise RuntimeError("decoder failed")
        return load(path)

    monkeypatch.setattr(final.face_recognition, "load_image_file", fail_on_bad)
    response = sort(enrolled, upload("bad.png"), upload("good.png"))
    assert [r["status"] for r in response.json["results"]] == ["skipped", "saved"]
    assert files_in("UPLOAD_FOLDER_2") == []
    assert files_in("SAVED_DATA_FOLDER") == ["good.png"]


def test_resorting_the_same_photo_does_not_duplicate_it(enrolled, scene):
    scene["group.png"] = [0, 1]
    sort(enrolled, upload())
    result = sort(enrolled, upload()).json["results"][0]
    assert "already in your kept photos" in result["reason"]
    assert files_in("SAVED_DATA_FOLDER") == ["group.png"]


def test_different_photo_with_same_name_is_kept_separately(enrolled, scene):
    scene["group.png"] = [0, 1]
    image = image_bytes()
    first = image + b"first"
    second = image + b"other"  # different contents, same size
    sort(enrolled, upload(data=first))
    sort(enrolled, upload(data=second))
    result = sort(enrolled, upload(data=second)).json["results"][0]
    assert "already in your kept photos" in result["reason"]
    saved = folder("SAVED_DATA_FOLDER")
    assert (saved / "group.png").read_bytes() == first
    assert (saved / "group_1.png").read_bytes() == second
    assert files_in("SAVED_DATA_FOLDER") == ["group.png", "group_1.png"]
