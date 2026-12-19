from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from zipfile import BadZipFile

import numpy as np


ARCHIVE = Path("enrollment.npz")
OLD_FACES = Path("known_encodings.npy")
OLD_LABELS = Path("known_labels.npy")
enrollment_lock = Lock()


@dataclass
class Enrollment:
    names: dict[int, str]
    encodings: np.ndarray
    encoding_ids: np.ndarray
    next_id: int
    previews: np.ndarray  # One JPEG per encoding, empty for older references.
    legacy: bool = False

    def display_names(self):
        totals = Counter(name.casefold() for name in self.names.values())
        seen = Counter()
        result = {}
        for person_id, name in self.names.items():
            key = name.casefold()
            seen[key] += 1
            result[person_id] = f"{name} {seen[key]:02}" if totals[key] > 1 else name
        return result

    def add(self, person_id, name, faces, previews):
        if person_id is None:
            person_id = self.next_id
            self.next_id += 1
            self.names[person_id] = name
        self.encodings = np.concatenate((self.encodings, faces))
        self.encoding_ids = np.append(self.encoding_ids, [person_id] * len(faces))
        self.previews = np.concatenate((self.previews, previews))
        return person_id

    def reference_key(self, index):
        # A stale edit page must not remove a different photo after a replacement.
        digest = sha256(self.encodings[index].tobytes())
        digest.update(self.previews[index])
        return f"{index}-{digest.hexdigest()}"

    def remove_reference(self, person_id, key):
        indices = np.flatnonzero(self.encoding_ids == person_id)
        if len(indices) <= 1:
            raise ValueError("Keep one reference. Replace photos or remove the person instead.")
        for index in indices:
            if self.reference_key(index) == key:
                self.encodings = np.delete(self.encodings, index, axis=0)
                self.encoding_ids = np.delete(self.encoding_ids, index)
                self.previews = np.delete(self.previews, index)
                return
        raise ValueError("This photo has changed. Reload the page and try again.")

    def clear_faces(self, person_id):
        keep = self.encoding_ids != person_id
        self.encodings = self.encodings[keep]
        self.encoding_ids = self.encoding_ids[keep]
        self.previews = self.previews[keep]

    def save(self, archive_path=ARCHIVE):
        if self.encodings.shape[1] != 128:
            raise ValueError("Cannot import these references. Expected 128 values per face.")
        archive = Path(archive_path)
        archive.parent.mkdir(parents=True, exist_ok=True)
        # Replace the archive only after the complete file has been written
        temp = NamedTemporaryFile(dir=archive.parent, delete=False)
        path = Path(temp.name)
        try:
            with temp:
                np.savez(
                    temp,
                    people_ids=np.array(list(self.names), dtype=np.int64),
                    people_names=np.array(list(self.names.values()), dtype=str),
                    encoding_ids=self.encoding_ids,
                    encodings=self.encodings,
                    next_id=self.next_id,
                    previews=self.previews,
                )
            path.replace(archive)
        finally:
            path.unlink(missing_ok=True)


def load_enrollment(faces_path=OLD_FACES, labels_path=OLD_LABELS, archive_path=ARCHIVE):
    faces_path, labels_path, archive = Path(faces_path), Path(labels_path), Path(archive_path)
    try:
        if archive.exists():
            with np.load(archive, allow_pickle=False) as data:
                ids = data["people_ids"].tolist()
                names = dict(zip(ids, data["people_names"].tolist(), strict=True))
                labels = data["encoding_ids"]
                enrollment = Enrollment(
                    names, data["encodings"], labels, int(data["next_id"]),
                    data.get("previews", np.zeros(len(labels), dtype="S1")),
                )
                if len(names) != len(ids) or enrollment.next_id <= max(ids, default=0):
                    raise ValueError
                if any(not isinstance(name, str) or not name.strip() for name in names.values()):
                    raise ValueError
        elif faces_path.exists() or labels_path.exists():
            faces = np.load(faces_path, allow_pickle=False)
            labels = np.load(labels_path, allow_pickle=False)
            names = {i: f"Person {i:02}" for i in np.unique(labels).tolist()}
            enrollment = Enrollment(
                names, faces, labels, max(names, default=0) + 1,
                np.zeros(len(labels), dtype="S1"), legacy=True,
            )
        else:
            return Enrollment({}, np.empty((0, 128)), np.empty(0, dtype=np.int64), 1, np.empty(0, dtype="S1"))

        labels = enrollment.encoding_ids
        if (
            labels.ndim != 1 or labels.dtype.kind not in "iu"
            or enrollment.previews.shape != labels.shape or enrollment.previews.dtype.kind != "S"
            or enrollment.encodings.ndim != 2
            or len(enrollment.encodings) != len(labels)
            or (not enrollment.legacy and enrollment.encodings.shape[1] != 128)
            or set(labels) != set(enrollment.names)
            or not np.isfinite(enrollment.encodings).all()
        ):
            raise ValueError
        return enrollment
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as error:
        raise ValueError("Check the enrollment archive or restore both original .npy files.") from error
