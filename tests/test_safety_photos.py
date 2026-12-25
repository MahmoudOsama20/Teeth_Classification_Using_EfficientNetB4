"""Checks which photos the checks learn from, which ones test them, and how they are downloaded."""

import io
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("threadpoolctl")

from oralcls import outlines, safety_photos  # noqa: E402
from oralcls.outlines import WebFile  # noqa: E402
from oralcls.safety_photos import (  # noqa: E402
    caltech_names,
    from_caltech,
    from_web_zip,
    get_photos,
    list_zip,
    person_of,
    plan_caltech,
    plan_code,
    plan_isic,
    plan_smart_om,
    read_member,
    save_file,
    with_names,
)

# --- which photos -----------------------------------------------------------------------------


def code_names() -> list[str]:
    """Twenty healthy people with two photos each, and three who also have something else."""
    names = [
        f"CODE/01. NORMAL IMAGES/P{person:02d}/{folder}/P{person:02d}_{place}.jpg"
        for person in range(23)
        for folder in (
            "ANNOTATED",
            ["UNANNOTATED", "UN ANNOTATED", "Unannotated Images"][person % 3],
        )
        for place in ("DT", "LB")
    ]
    names += [
        "CODE/02. VARIATIONS FROM NORMAL IMAGES/P20/UNANNOTATED/P20_RB.jpg",
        "CODE/03. OPMD IMAGES/P21/unannotated/P21_RB.jpg",
        "CODE/03. OPMD IMAGES/P21/annotated/P21_RB.jpg",
        "CODE/04. ORAL CANCER IMAGES/P22/Unannotated/P22_RAG.png",
        "CODE/01. NORMAL IMAGES/P01/UN ANNOTATED/._P01_VT.jpg",  # hidden file of a Mac
        "CODE/01. NORMAL IMAGES/P01/JSON/P01.json",
        "CODE/Patients.xlsx",
    ]
    return names


def test_hidden_files_and_tables_are_no_photos():
    names = ["a/P1.jpg", "a/P1.JPEG", "a/._P1.jpg", "a/P1.json", "a/"]
    assert [safety_photos.is_photo(name) for name in names] == [True, True, False, False, False]


def test_the_checks_learn_from_one_photo_of_every_healthy_person():
    photos = plan_code(code_names(), people=15, seed=42)
    learn = photos[photos["use"] == "learn"]
    assert len(learn) == 15 == learn["person"].nunique()
    assert set(learn["kind"]) == {"Healthy"}
    assert not set(learn["person"]) & {"P20", "P21", "P22"}  # they are not only healthy
    assert not learn["file"].str.contains(r"/ANNOTATED/|\._|json").any()
    assert learn["file"].str.contains("_LB").nunique() == 2  # not always the same place
    sick = photos[photos["use"] == "try"]
    assert sick["file"].str[-11:].tolist() == ["/P21_RB.jpg", "P22_RAG.png"]
    assert sick["kind"].tolist() == ["OPMD", "Cancer"]
    pd.testing.assert_frame_equal(photos, plan_code(code_names()[::-1], people=15, seed=42))


@pytest.mark.parametrize(
    ("name", "person"),
    [
        ("SMITA00187_W_VT.jpeg", "187W"),
        ("SMITA00187_R_RB2.jpg", "187R"),
        ("SMITA00012-R-DT.jpg", "12R"),
        ("SMITA00221-1_R_UA.jpg", "221-1R"),
        ("8 - LB.jpg", "8R"),
        ("8 -VT.jpg", "8R"),
        ("6026.jpg", "6026"),
        ("Ca 10.JPEG", "Ca 10"),
        ("Ca3.png", "Ca 3"),
    ],
)
def test_the_name_of_a_photo_says_whom_it_shows(name, person):
    assert person_of(f"SMART-OM/a/b/c/{name}") == person


def test_a_name_that_says_nothing_is_an_error():
    with pytest.raises(ValueError, match="Whose photo"):
        person_of("SMART-OM/a/b/c/photo.jpg")


def test_the_healthy_people_of_the_test_have_no_photo_of_a_disease():
    top = "SMART-OM"
    names = [
        f"{top}/01. Normal/01. Unannotated/0{i}. {place}/SMITA{person:05d}_R_{place}.jpg"
        for person in range(1, 9)
        for i, place in enumerate(("DT", "VT", "LB"), start=1)
    ]
    names += [
        f"{top}/01. Normal/02. Region annotation/01. DT/SMITA00001_R_DT.jpg",
        f"{top}/02. Variation from normal/01. Unannotated/03. LB/SMITA00002_R_LB.jpg",
        f"{top}/03. OPMD/01. Unannotated/03. LB/SMITA00003_R_LB.jpg",
        f"{top}/03. OPMD/01. Unannotated/04. RB/3 - RB.jpg",
        f"{top}/04. Oral Cancer/01. Unannotated/02. VT/Ca 1.JPG",
        f"{top}/04. Oral Cancer/04. Lesion annotation/Lesion Json/Ca 1.json",
        f"{top}/Metadata/Patients.xlsx",
    ]
    photos = plan_smart_om(names, seed=42)
    healthy = photos[photos["kind"] == "Healthy"]
    assert sorted(healthy["person"]) == ["1R", "2R", "4R", "5R", "6R", "7R", "8R"]
    counts = photos["kind"].value_counts().to_dict()
    assert counts == {"Healthy": 7, "OPMD": 2, "Variation": 1, "Cancer": 1}
    assert set(photos["use"]) == {"test"}


def test_a_kind_of_thing_is_either_learned_or_tested_and_faces_are_tested():
    kinds = ["Faces", "Faces_easy", "BACKGROUND_Google", *(f"thing{i}" for i in range(9))]
    names = [f"101/{kind}/image_{i:04d}.jpg" for kind in kinds for i in range(12)]
    photos = plan_caltech([*names, "101/BACKGROUND_Google/tmp"], each=3, faces=7, seed=42)
    learn, test = (set(photos["person"][photos["use"] == use]) for use in ("learn", "test"))
    assert not learn & test
    assert (len(learn), len(test)) == (5, 6)
    assert {"Faces", "Faces_easy"} < test
    assert set(photos["person"][photos["kind"] == "Face"]) == {"Faces", "Faces_easy"}
    counts = photos["person"].value_counts()
    assert set(counts[["Faces", "Faces_easy"]]) == {7}
    assert set(counts.drop(["Faces", "Faces_easy"])) == {3}


def skin(number: int, hospital: str, person: str | None = None) -> dict:
    about = {} if person is None else {"clinical": {"patient_id": person}}
    return {"isic_id": f"ISIC_{number}", "attribution": hospital, "metadata": about}


def test_the_skin_photos_of_the_test_come_from_other_hospitals_and_people():
    learn = [skin(1, "A"), skin(2, "B")]
    found = [skin(3, "A", "p1"), skin(4, "C", "p2"), skin(5, "C", "p2"), skin(6, "D", "p3")]
    photos = plan_isic(learn, iter([*found, skin(7, "C", "p4")]), count=2)
    assert photos["file"][photos["use"] == "learn"].tolist() == ["ISIC_1", "ISIC_2"]
    assert photos["file"][photos["use"] == "test"].tolist() == ["ISIC_4", "ISIC_6"]
    with pytest.raises(ValueError, match="Only 2 people"):
        plan_isic(learn, iter(found), count=3)


def test_the_list_in_the_repository_keeps_learning_and_testing_apart():
    photos = pd.read_csv(
        Path(__file__).parents[1] / "splits/safety.csv", dtype=str, keep_default_na=False
    )
    assert photos["photo"].is_unique
    for name, part in photos.groupby("collection"):
        people = part.groupby("person")["use"].nunique()
        assert people.max() == 1, name
    assert set(photos["use"][photos["collection"] == "smart_om"]) == {"test"}
    learn = photos[photos["use"] == "learn"]
    assert set(learn["collection"]) == {"code", "caltech", "isic"}
    assert set(learn["kind"][learn["collection"] == "code"]) == {"Healthy"}
    healthy = photos[photos["kind"] == "Healthy"]
    assert not healthy.duplicated(["collection", "person"]).any()
    sick = photos[photos["kind"].isin(["OPMD", "Cancer"])]
    assert not set(zip(healthy["collection"], healthy["person"], strict=True)) & set(
        zip(sick["collection"], sick["person"], strict=True)
    )


# --- off the web ------------------------------------------------------------------------------


class Server:
    """Answers like a web server that sends the asked part of a file."""

    def __init__(self, data: bytes) -> None:
        self.data, self.asked = data, []

    def __call__(self, request, timeout, context=None):
        first, last = map(
            int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["Range"]).groups()
        )
        assert first <= last < len(self.data)
        self.asked.append((first, last))
        answer = io.BytesIO(self.data[first : last + 1])
        answer.status = 206
        answer.headers = {"Content-Range": f"bytes {first}-{last}/{len(self.data)}"}
        return answer


def photo_file(value: int, ending: str = ".png", size: tuple[int, int] = (300, 400)) -> bytes:
    image = np.full((*size, 3), value, np.uint8)
    return cv2.imencode(ending, image)[1].tobytes()


@pytest.fixture()
def web_zip(monkeypatch):
    """A zip file on the web with packed and unpacked photos and a long comment in between."""
    noise = np.random.default_rng(0).integers(0, 256, 50_000, dtype=np.uint8).tobytes()
    files = {"a.png": photo_file(10), "noise.bin": noise, "b.png": photo_file(20)}
    with zipfile.ZipFile(data := io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_STORED if name == "b.png" else zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    server = Server(data.getvalue())
    monkeypatch.setattr(outlines.urllib.request, "urlopen", server)
    monkeypatch.setattr(outlines.time, "sleep", lambda seconds: None)
    return server, files


def test_a_photo_in_a_zip_file_on_the_web_takes_one_question(web_zip):
    server, files = web_zip
    web = WebFile("https://example.org/photos.zip", wait=0)
    entries = list_zip(web)
    before = len(server.asked)
    for name, content in files.items():
        assert read_member(web, entries[name]) == content
    assert len(server.asked) == before + 3


def test_photos_arrive_in_the_order_they_were_asked_for(web_zip):
    _, files = web_zip
    names = ["b.png", "noise.bin", "a.png", "b.png"]
    found = list(from_web_zip("https://example.org/photos.zip", names))
    assert found == [files[name] for name in names]
    assert list(from_web_zip("https://example.org/photos.zip", [])) == []


def test_a_damaged_photo_is_an_error(web_zip):
    server, _ = web_zip
    web = WebFile("https://example.org/photos.zip", wait=0)
    entry = list_zip(web)["b.png"]
    at = entry.header_offset + 60
    server.data = server.data[:at] + bytes([server.data[at] ^ 1]) + server.data[at + 1 :]
    with pytest.raises(ValueError, match="damaged"):
        read_member(web, entry)


def test_a_large_file_is_put_together_from_its_parts(web_zip, tmp_path):
    server, _ = web_zip
    save_file("https://example.org/photos.zip", tmp_path / "copy.zip", part=1000)
    assert (tmp_path / "copy.zip").read_bytes() == server.data
    assert len(server.asked) > len(server.data) / 1000


def test_the_photos_of_caltech_come_out_of_the_archive_in_the_archive(tmp_path):
    with tarfile.open(fileobj=(inner := io.BytesIO()), mode="w:gz") as archive:
        for name in ("101/ant/image_0001.jpg", "101/bass/image_0001.jpg", "101/bass/tmp"):
            info = tarfile.TarInfo(name)
            info.size = len(content := name.encode())
            archive.addfile(info, io.BytesIO(content))
    with zipfile.ZipFile(tmp_path / "caltech.zip", "w") as archive:
        archive.writestr("caltech-101/101_ObjectCategories.tar.gz", inner.getvalue())
        archive.writestr("__MACOSX/caltech-101/._101_ObjectCategories.tar.gz", b"no archive")
    path = tmp_path / "caltech.zip"
    assert len(caltech_names(path)) == 3
    found = dict(from_caltech(path, ["101/bass/image_0001.jpg"]))
    assert found == {"101/bass/image_0001.jpg": b"101/bass/image_0001.jpg"}


# --- small copies -----------------------------------------------------------------------------


def test_only_missing_photos_are_asked_for_and_kept_small(tmp_path, capsys):
    photos = with_names(
        "code",
        pd.DataFrame({"file": ["x.jpg", "y.jpg", "z.jpg"]}).assign(
            kind="Healthy", person="p", use="learn"
        ),
    )
    assert photos["photo"].tolist() == ["code_0001", "code_0002", "code_0003"]
    (tmp_path / "code_0002.png").write_bytes(b"there already")
    asked = []

    def read(files):
        asked.extend(files)
        return (photo_file(50 * (i + 1), ".jpg") for i in range(len(files)))

    get_photos(photos, tmp_path, read)
    assert asked == ["x.jpg", "z.jpg"]
    assert (tmp_path / "code_0002.png").read_bytes() == b"there already"
    third = cv2.imread(str(tmp_path / "code_0003.png"))
    assert third.shape == (256, 256, 3)
    assert abs(int(third.mean()) - 100) <= 1
    assert "2 of 2" in capsys.readouterr().out
    with pytest.raises(ValueError, match="damaged"):
        safety_photos.save_copy(b"not a photo", tmp_path / "code_0004.png")
