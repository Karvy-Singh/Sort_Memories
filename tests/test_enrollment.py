import io
from base64 import b64encode
import runpy
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from PIL import Image

from enrollment import ARCHIVE, OLD_FACES, OLD_LABELS, load_enrollment


APP = Path(__file__).resolve().parents[1] / "final.py"


def photo(faces):
    # Each nonzero pixel represents a face in a valid PNG
    image = Image.new("L", (max(1, len(faces)), 1))
    if faces:
        image.putdata(list(faces))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    stream.seek(0)
    return stream


class EnrollmentTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(directory))
        faces = Mock()
        self.faces = faces
        faces.load_image_file.side_effect = lambda file: np.array(Image.open(file)).flatten()
        faces.face_locations.side_effect = lambda image: list(image[image != 0])
        faces.face_encodings.side_effect = lambda image, locs: [np.full(128, i, dtype=float) for i in locs]
        faces.compare_faces.side_effect = lambda known, face, tolerance: np.all(known == face, axis=1)
        faces.face_distance.side_effect = lambda known, face: np.linalg.norm(known - face, axis=1)
        with patch.dict(sys.modules, face_recognition=faces):
            app = runpy.run_path(str(APP))["facerecog"]
        app.testing = True
        self.client = app.test_client()

    def submit(self, action, images=(), person_id=None, **fields):
        url = "/upload" if person_id is None else f"/upload?person_id={person_id}"
        files = [(photo(image), f"{i}.png") for i, image in enumerate(images)]
        response = self.client.post(
            url, data={"action": action, "files[]": files, **fields}, follow_redirects=True
        )
        self.assertEqual(response.status_code, 200)
        return response.get_data(as_text=True)

    def test_add_rename_and_reload(self):
        self.submit("create", [b"a", b"b"], name="Rahul")
        self.submit("create", [b"c"], name="Rahul")
        page = self.submit("add", [b"d"], 1)
        self.assertIn("Rahul 01 · 3 photos", page)
        self.assertIn("Rahul 02 · 1 photo", page)
        self.submit("rename", person_id=2, name="Aman")
        self.assertEqual(load_enrollment().encoding_ids.tolist(), [1, 1, 2, 1])
        page = self.client.get("/recog").get_data(as_text=True)
        self.assertIn('value="1" checked> Rahul', page)
        self.assertIn('value="2" checked> Aman', page)

    def test_previews_follow_person_ids_after_reload(self):
        self.submit("create", [b"a"], name="Sam")
        self.submit("create", [b"z"], name="Sam")
        self.submit("add", [b"m", b"ab"], 1)
        response = self.client.get("/upload", headers={"Origin": "https://example.org"})
        self.assertTrue(response.cache_control.no_store)
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)
        page = response.get_data(as_text=True)
        first, second = page.split("Sam 02 · 1 photo")
        self.assertEqual(first.count("data:image/jpeg;base64,"), 2)
        self.assertEqual(second.count("data:image/jpeg;base64,"), 1)
        a, z, m = load_enrollment().previews
        for preview, section in [(a, first), (m, first), (z, second)]:
            self.assertIn(b64encode(preview).decode(), section)
            with Image.open(io.BytesIO(preview)) as image:
                self.assertEqual(image.format, "JPEG")
                image.verify()

        renamed = self.submit("rename", person_id=2, name="Riya")
        self.assertIn('alt="Riya reference photo 1"', renamed)
        self.submit("replace", [b"b"], 1, confirm="yes")
        self.assertEqual(len(load_enrollment().previews), 2)
        self.submit("remove", person_id=1, confirm="yes")
        self.assertEqual(load_enrollment().previews.tolist(), [z])

    def test_older_archives_can_add_previews_without_losing_faces(self):
        np.savez(ARCHIVE, people_ids=[4], people_names=["Sam"], encoding_ids=[4],
                 encodings=np.ones((1, 128)), next_id=5)
        page = self.client.get("/upload").get_data(as_text=True)
        self.assertIn("Older references", page)
        self.assertNotIn("data:image/jpeg;base64,", page)
        page = self.submit("add", [b"a"], 4)
        self.assertIn("Sam · 2 photos", page)
        self.assertEqual(page.count("data:image/jpeg;base64,"), 1)
        self.assertEqual(load_enrollment().encoding_ids.tolist(), [4, 4])
        page = self.submit("replace", [b"z"], 4, confirm="yes")
        self.assertNotIn("Older references", page)

    def test_home_counts_people_and_links_to_kept_photos(self):
        self.assertIn(b"Add people first", self.client.get("/").data)
        self.submit("create", [b"a", b"b"], name="Aman")
        home = self.client.get("/").data
        self.assertIn(b'<p class="number">1</p>', home)
        self.assertNotIn(b"Add people first", home)
        result = self.client.post("/recog", data={"files[]": (photo(b"b"), "group.png")})
        self.assertEqual(result.get_json()["saved"], 1)
        self.assertIn(b"/saved/group.png", self.client.get("/").data)
        self.assertEqual(self.client.get("/saved/group.png").data, photo(b"b").getvalue())
        self.submit("remove", person_id=1, confirm="yes")
        self.assertIn(b"Add people first", self.client.get("/").data)

    def test_concurrent_additions(self):
        self.submit("create", [b"a"], name="Aman")

        def add_photo(image):
            client = self.client.application.test_client()
            response = client.post("/upload?person_id=1", data={
                "action": "add", "files[]": (photo(image), "portrait.png")
            })
            self.assertEqual(response.status_code, 302)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(add_photo, [b"b", b"c"]))
        self.assertCountEqual(load_enrollment().encodings[:, 0], [97, 98, 99])

    def test_mixed_batch_and_invalid_input(self):
        self.assertIn("Enter a name", self.submit("create", [b"a"], name=" "))
        self.assertIn("No face", self.submit("create", [b""], name="Aman"))
        self.assertFalse(ARCHIVE.exists())
        page = self.submit("create", [b"ab", b"c", b""], name="Aman")
        self.assertIn("0.png — Multiple faces", page)
        self.assertIn("2.png — No face", page)
        self.assertEqual(load_enrollment().encoding_ids.tolist(), [1])

    def test_remove_one_photo_only_in_edit_mode(self):
        self.submit("create", [b"a", b"b"], name="Sam")
        page = self.submit("create", [b"z", b"y"], name="Sam")
        self.assertNotIn('value="remove_photo"', page)
        edit = self.client.get("/upload?person_id=1").get_data(as_text=True)
        self.assertEqual(edit.count('value="remove_photo"'), 2)
        original = load_enrollment()
        key = original.reference_key(0)
        self.assertIn(key, edit)
        self.assertNotIn(original.reference_key(2), edit)
        self.submit("remove_photo", person_id=2, reference=key, confirm="yes")
        self.submit("remove_photo", person_id=1, reference=key)
        self.assertEqual(load_enrollment().encoding_ids.tolist(), [1, 1, 2, 2])
        page = self.submit("remove_photo", person_id=1, reference=key, confirm="yes")
        self.assertIn("Reference photo removed", page)
        remaining = load_enrollment()
        self.assertEqual(remaining.encoding_ids.tolist(), [1, 2, 2])
        self.assertEqual(remaining.previews.tolist(), original.previews[1:].tolist())
        self.assertEqual(remaining.encodings.tolist(), original.encodings[1:].tolist())
        for faces, saved in [(b"az", 0), (b"bz", 1)]:
            response = self.client.post("/recog", data={"files[]": (photo(faces), "group.png")})
            self.assertEqual(response.json["saved"], saved)
        self.submit("remove_photo", person_id=1, reference=remaining.reference_key(0), confirm="yes")
        self.assertEqual(load_enrollment().encoding_ids.tolist(), [1, 2, 2])

    def test_stale_remove_cannot_delete_a_replacement(self):
        self.submit("create", [b"a", b"b"], name="Sam")
        key = load_enrollment().reference_key(0)
        self.submit("replace", [b"x", b"y"], 1, confirm="yes")
        page = self.submit("remove_photo", person_id=1, reference=key, confirm="yes")
        self.assertIn("photo has changed", page)
        self.assertEqual(load_enrollment().encodings[:, 0].tolist(), list(b"xy"))

    def test_confirmed_replacement_and_removal(self):
        self.submit("create", [b"a"], name="Aman")
        original = ARCHIVE.read_bytes()
        self.submit("remove", person_id=1)
        self.submit("replace", [b"b"], 1)
        self.submit("replace", [b"b", b"bc"], 1, confirm="yes")
        self.assertEqual(ARCHIVE.read_bytes(), original)
        self.submit("replace", [b"b", b"c"], 1, confirm="yes")
        self.assertEqual(load_enrollment().encodings[:, 0].tolist(), [98, 99])
        self.submit("remove", person_id=1, confirm="yes")
        self.assertFalse(load_enrollment().names)
        self.submit("create", [b"d"], name="Rohan")
        self.assertEqual(load_enrollment().names, {2: "Rohan"})

    def test_import_and_recognition_use_stable_ids(self):
        np.save(OLD_FACES, [np.full(128, i) for i in b"abc"])
        np.save(OLD_LABELS, [4, 4, 7])
        original = OLD_FACES.read_bytes()
        self.assertIn("Import", self.client.get("/upload").get_data(as_text=True))
        self.submit("create", [b"d"], name="Aman")
        self.assertFalse(ARCHIVE.exists())
        self.submit("import")
        self.assertEqual(OLD_FACES.read_bytes(), original)
        self.assertEqual(load_enrollment().names, {4: "Person 04", 7: "Person 07"})
        for image in (b"ab", b"bc", b"ax"):
            self.client.post("/recog", data={"files[]": (photo(image), image.decode() + ".png")})
        self.assertEqual(list(Path("saved_data").iterdir()), [Path("saved_data/bc.png")])

    def test_removed_people_stay_removed_after_import(self):
        np.save(OLD_FACES, np.zeros((1, 128)))
        np.save(OLD_LABELS, [5])
        self.submit("import")
        self.submit("remove", person_id=5, confirm="yes")
        self.assertFalse(load_enrollment().names)
        self.assertIn("Select an enrolled person", self.submit("add", [b"a"], 5))
        self.assertTrue(OLD_FACES.exists())

    def test_incomplete_or_damaged_data(self):
        np.save(OLD_LABELS, [1, 2])
        self.assertEqual(self.client.get("/upload").status_code, 400)
        np.save(OLD_FACES, np.zeros((1, 128)))
        self.assertEqual(self.client.get("/upload").status_code, 400)
        ARCHIVE.write_bytes(b"damaged")
        self.client.post("/upload", data={"action": "import"})
        self.assertEqual(ARCHIVE.read_bytes(), b"damaged")

    def test_interrupted_save_keeps_previous_data(self):
        self.submit("create", [b"a"], name="Aman")
        with patch("numpy.savez", side_effect=OSError):
            self.assertIn("Could not save", self.submit("add", [b"b"], 1))
        self.assertEqual(load_enrollment().encoding_ids.tolist(), [1])

    def recognize(self, image, filename="photo.png", **options):
        return self.client.post("/recog", data={"files[]": (photo(image), filename), **options})

    def test_all_and_any_with_partial_and_duplicate_matches(self):
        self.submit("create", [b"a", b"b"], name="Aman")
        self.submit("create", [b"c"], name="Rahul")
        self.submit("create", [b"d"], name="Riya")
        files = [(photo(faces), name) for faces, name in (
            (b"aabd", "partial.png"), (b"bcx", "both.png"), (b"x", "unknown.png"), (b"", "blank.png")
        )]
        response = self.client.post("/recog", data={"files[]": files, "people": ["1", "2"], "rule": "all"})
        partial, both, unknown, blank = response.json["results"]
        self.assertEqual(response.json["saved"], 1)
        self.assertEqual(response.json["selected"], [1, 2])
        self.assertEqual(partial["matched"], [1])
        self.assertEqual(partial["missing"], [2])
        self.assertEqual(partial["reason"], "Missing Rahul")
        self.assertEqual(both["matched"], [1, 2])
        self.assertEqual(unknown["reason"], "No known faces matched")
        self.assertEqual(blank["reason"], "No faces detected")
        self.assertEqual(list(Path("saved_data").iterdir()), [Path("saved_data/both.png")])
        self.assertEqual(Path("saved_data/both.png").read_bytes(), photo(b"bcx").getvalue())
        result = self.recognize(b"bb", rule="any", people=["1", "2"]).json["results"][0]
        self.assertEqual(result["status"], "saved")
        self.assertEqual(result["matched"], [1])
        unknown = self.recognize(b"x", "unknown-any.png", rule="any", people="1")
        self.assertFalse(unknown.json["results"][0]["passed"])

    def test_thresholds_compare_distinct_people_before_selection(self):
        self.submit("create", [b"a", b"b"], name="Aman")
        self.submit("create", [b"c"], name="Rahul")
        self.faces.face_distance.side_effect = None

        def check(filename, distances):
            self.faces.face_distance.return_value = distances
            return self.recognize(b"a", filename, rule="any", people="1").json["results"][0]

        self.assertFalse(check("limit.png", [0.51, 0.5, 0.8])["passed"])
        self.assertFalse(check("other.png", [0.2, 0.3, 0.1])["passed"])
        self.assertFalse(check("tie.png", [0.1, 0.3, 0.1])["passed"])
        self.client.application.config.update(MATCH_DISTANCE=0.6, FACE_MIN_MARGIN=0.1)
        self.assertEqual(check("close.png", [0.2, 0.21, 0.25])["reason"], "Ambiguous match")
        self.assertTrue(check("clear.png", [0.51, 0.5, 0.8])["passed"])

    def test_no_references_or_invalid_selection_does_not_store_images(self):
        self.assertEqual(self.recognize(b"a").status_code, 409)
        self.submit("create", [b"a"], name="Aman")
        for options in ({"rule": "any"}, {"people": "x"}, {"people": ["1", "9"]},
                        {"rule": "some", "people": "1"}):
            self.assertEqual(self.recognize(b"a", **options).status_code, 400)
        self.assertFalse(list(Path("saved_data").iterdir()))
