"""Exercise Flask and on-disk storage without loading face recognition models."""

import importlib.util
import sys
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

APP_PATH = Path(__file__).resolve().parents[1] / "final.py"
# A one-pixel PNG. Only the mocked detector sees faces in it.
PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
SMALL = (0, 2, 2, 0)
LARGE = (0, 5, 4, 0)


@pytest.fixture
def faces():
    detector = Mock(
        spec=[
            "load_image_file",
            "face_locations",
            "face_encodings",
            "compare_faces",
            "face_distance",
        ]
    )
    detector.load_image_file.side_effect = lambda path: Path(path).read_bytes()
    detector.face_locations.return_value = [SMALL]
    detector.face_encodings.return_value = [[1.0]]
    return detector


@pytest.fixture
def client(tmp_path, monkeypatch, faces):
    # final.py creates directories at import time and uses relative .npy paths.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "face_recognition", faces)
    spec = importlib.util.spec_from_file_location("sort_memories_test_app", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    module.facerecog.testing = True
    return module.facerecog.test_client()


def post(client, route, *files):
    return client.post(
        route, data={"files[]": [(BytesIO(data), name) for name, data in files]}
    )


def references():
    np.save("known_encodings.npy", [[1.0], [2.0]])
    np.save("known_labels.npy", [1, 2])


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="No homepage route yet")
def test_homepage(client):
    response = client.get("/", follow_redirects=True)
    assert response.status_code == 200


@pytest.mark.parametrize(
    "route, title", [("/upload", b"Face Detection"), ("/recog", b"Face Recognition")]
)
def test_forms(client, faces, route, title):
    response = client.get(route)
    assert response.status_code == 200
    assert title in response.data
    assert b"files[]" in response.data
    faces.load_image_file.assert_not_called()


@pytest.mark.parametrize("missing", ["known_encodings.npy", "known_labels.npy"])
def test_incomplete_references_skip_processing(client, faces, missing):
    references()
    Path(missing).unlink()
    response = post(client, "/recog", ("group.png", PNG))
    assert response.status_code == 200
    assert b"Face Recognition" in response.data
    faces.load_image_file.assert_not_called()
    assert not list(Path("saved_data").iterdir())


def test_no_reference_face(client, faces):
    faces.face_locations.return_value = []
    response = post(client, "/upload", ("blank.png", PNG))
    assert response.status_code == 302
    faces.face_locations.assert_called_once_with(PNG)
    faces.face_encodings.assert_not_called()
    assert not list(Path.cwd().glob("*.npy"))
    assert not list(Path("uploads").glob("*"))


def test_reference_batch_uses_largest_face_and_cleans_up(client, faces):
    faces.face_locations.side_effect = [[SMALL, LARGE], [], [SMALL]]
    faces.face_encodings.side_effect = [[[1.0]], [[2.0]]]
    response = post(
        client, "/upload", ("a.png", PNG), ("blank.png", PNG), ("b.png", PNG)
    )
    assert response.status_code == 302
    assert response.location == "/recog"
    assert [call.args for call in faces.face_encodings.call_args_list] == [
        (PNG, [LARGE]),
        (PNG, [SMALL]),
    ]
    np.testing.assert_array_equal(np.load("known_encodings.npy"), [[1.0], [2.0]])
    np.testing.assert_array_equal(np.load("known_labels.npy"), [1, 2])
    assert not list(Path("uploads").glob("*"))


@pytest.mark.xfail(
    strict=True,
    raises=FileNotFoundError,
    reason="#3: uploads removed after first batch",
)
def test_repeat_reference_upload(client, faces):
    for name in ("first.png", "second.png"):
        assert post(client, "/upload", (name, PNG)).status_code == 302
    assert faces.face_encodings.call_count == 2


@pytest.mark.parametrize("route", ["/upload", "/recog"])
def test_missing_files_do_not_process_images(client, faces, route):
    references()
    response = client.post(route)
    assert response.status_code < 500
    faces.load_image_file.assert_not_called()
    assert not list(Path("saved_data").iterdir())


@pytest.mark.parametrize("route", ["/upload", "/recog"])
@pytest.mark.parametrize(
    "name, data", [("empty.png", b""), ("notes.txt", PNG)], ids=["empty", "unsupported"]
)
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="#2: upload validation not implemented"
)
def test_reject_before_decoding(client, faces, route, name, data):
    references()
    faces.face_locations.return_value = []
    response = post(client, route, (name, data))
    if response.status_code >= 500:
        pytest.fail("Upload raised a server error")
    faces.load_image_file.assert_not_called()


def test_bad_group_image_does_not_block_valid_match(client, faces):
    references()

    def decode(path):
        data = Path(path).read_bytes()
        if data != PNG:
            raise OSError("invalid image")
        return data

    faces.load_image_file.side_effect = decode
    faces.face_locations.return_value = [SMALL, LARGE]
    faces.face_encodings.return_value = [[2.0], [1.0]]
    faces.compare_faces.side_effect = [[False, True], [True, False]]
    faces.face_distance.side_effect = [[0.8, 0.2], [0.1, 0.9]]
    response = post(client, "/recog", ("bad.png", b"not an image"), ("group.png", PNG))
    assert response.status_code == 200
    assert faces.compare_faces.call_count == 2
    assert list(Path("saved_data").iterdir()) == [Path("saved_data/group.png")]
    assert Path("saved_data/group.png").read_bytes() == PNG


def test_no_group_faces(client, faces, capsys):
    references()
    faces.face_locations.return_value = []
    response = post(client, "/recog", ("blank.png", PNG))
    assert response.status_code == 200
    faces.face_locations.assert_called_once_with(PNG)
    faces.face_encodings.assert_not_called()
    assert not list(Path("saved_data").iterdir())
    output = capsys.readouterr().out
    if "face_enc" in output and "local variable" in output:
        pytest.xfail("#3: empty detections currently leave face_enc uninitialized")
    assert "Error processing file" not in output


@pytest.mark.parametrize(
    "matches, distances", [([False, False], [0.9, 0.7]), ([False, True], [0.9, 0.5])]
)
def test_one_missing_or_distant_face_prevents_copy(
    client, faces, capsys, matches, distances
):
    references()
    faces.face_locations.return_value = [SMALL, LARGE]
    faces.face_encodings.return_value = [[1.0], [3.0]]
    faces.compare_faces.side_effect = [[True, False], matches]
    faces.face_distance.side_effect = [[0.1, 0.8], distances]
    response = post(client, "/recog", ("partial.png", PNG))
    assert response.status_code == 200
    assert faces.compare_faces.call_count == 2
    assert "Error processing file" not in capsys.readouterr().out
    assert not list(Path("saved_data").iterdir())


def test_recognition_uses_uploaded_reference(client, faces):
    assert post(client, "/upload", ("sample.png", PNG)).status_code == 302
    faces.compare_faces.return_value = [True]
    faces.face_distance.return_value = [0.2]
    response = post(client, "/recog", ("portrait.png", PNG))
    assert response.status_code == 200
    faces.compare_faces.assert_called_once()
    known, candidate = faces.compare_faces.call_args.args
    np.testing.assert_array_equal(known, [[1.0]])
    np.testing.assert_array_equal(candidate, [1.0])
    assert Path("saved_data/portrait.png").read_bytes() == PNG
