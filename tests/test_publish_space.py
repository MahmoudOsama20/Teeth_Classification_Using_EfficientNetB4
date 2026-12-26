import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("publish_space", ROOT / "scripts/publish_space.py")
publish_space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish_space)


@pytest.fixture
def small(tmp_path):
    """A project with all files that are needed, but tiny ones."""
    names = [*publish_space.MODEL_FILES.values(), *(f"configs/{n}.yaml" for n in ("app", "data"))]
    names += [f"app/space/{name}" for name in ("README.md", "app.py", "requirements.txt")]
    names += ["app/examples/one.jpg", "app/examples/examples.yaml", "LICENSE"]
    names += ["src/oralcls/__init__.py", "src/oralcls/data/index.py", "README.md", "secret.csv"]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name, encoding="utf-8")
    return tmp_path


class FakeApi:
    """Hugging Face without a network. Notes what happens, in order."""

    def __init__(self, public=(), there=(), states=()):
        self.public, self.there, self.states = public, there, list(states)
        self.steps, self.folders = [], {}

    def create_repo(self, name, **options):
        self.steps.append(("create", name))
        self.folders[name] = options

    def model_info(self, name):
        return SimpleNamespace(private=name not in self.public)

    def list_repo_files(self, name, repo_type):
        return [".gitattributes", *self.there]

    def create_commit(self, name, changes, repo_type, commit_message):
        kinds = {"CommitOperationAdd": "add", "CommitOperationDelete": "delete"}
        done = {(kinds[type(change).__name__], change.path_in_repo) for change in changes}
        self.steps.append(("upload", name, repo_type, done))
        return SimpleNamespace(oid=f"version of {name}")

    def get_space_runtime(self, name):
        if self.states:
            stage, version = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            if stage == "OFFLINE":
                raise ConnectionError
            return SimpleNamespace(stage=stage, raw={"sha": version})
        volumes = self.folders[name]["space_volumes"]
        return SimpleNamespace(volumes=volumes, requested_hardware="zero-a10g")

    def update_repo_settings(self, name, repo_type, private):
        self.steps.append(("settings", name, repo_type, private))


def test_the_page_has_only_code_words_and_the_free_photos():
    files = publish_space.page_files()
    assert publish_space.problems(files) == []
    examples = yaml.safe_load((ROOT / "app/examples/examples.yaml").read_text(encoding="utf-8"))
    free = {f"examples/{example['file']}" for example in examples["examples"]}
    others = {name for name in files if not name.endswith((".py", ".md", ".txt", ".yaml"))}
    assert others == free | {"LICENSE"}
    assert not set(files.values()) & set(publish_space.model_files().values())
    code = {file.relative_to(ROOT / "src") for file in (ROOT / "src/oralcls").rglob("*.py")}
    assert {file.as_posix() for file in code} <= set(files)
    assert all(file.resolve().is_relative_to(ROOT) for file in files.values())


@pytest.mark.parametrize("text", ["token = 'hf_" + "a1" * 17 + "'", "github_pat_11AAAA"])
def test_a_password_stops_the_upload(small, text):
    files = publish_space.page_files(small)
    assert publish_space.problems(files) == []
    (small / "configs/app.yaml").write_text(text, encoding="utf-8")
    assert "password" in publish_space.problems(files)[0]


def test_other_files_stop_the_upload(small):
    (small / "app/examples/model.safetensors").write_bytes(b"x")
    (small / "LICENSE").unlink()
    found = publish_space.problems(publish_space.page_files(small))
    assert len(found) == 2 and "missing" in found[0] and "model.safetensors" in found[1]


def test_the_settings_of_the_page():
    text = (ROOT / "app/space/README.md").read_text(encoding="utf-8")
    about = yaml.safe_load(text.split("---")[1])
    assert about["sdk"] == "gradio" and about["app_file"] == "app.py" and about["license"] == "mit"
    assert about["sdk_version"].startswith("6.") and int(about["sdk_version"].split(".")[1]) >= 32
    assert about["python_version"] == "3.12.12"  # one of the two that the free place knows
    assert len(about["short_description"]) <= 60
    lines = (ROOT / "app/space/requirements.txt").read_text(encoding="utf-8").splitlines()
    assert all(re.fullmatch(r"[a-z-]+==[\d.]+", line) for line in lines if line[0] != "#")


def test_the_model_goes_only_into_the_private_folder(small):
    pytest.importorskip("huggingface_hub")
    api = FakeApi(there=["old.py"])
    page, version = publish_space.publish(api, "me", small)
    assert (page, version) == ("me/mouth-photo-check", "version of me/mouth-photo-check")
    assert [step[:2] for step in api.steps] == [
        ("create", "me/mouth-photo-check-model"),
        ("upload", "me/mouth-photo-check-model"),
        ("create", "me/mouth-photo-check"),
        ("upload", "me/mouth-photo-check"),
    ]
    assert all(folder["private"] is True for folder in api.folders.values())
    model, page = (step[3] for step in api.steps if step[0] == "upload")
    assert model == {("add", name) for name in publish_space.MODEL_FILES} | {("delete", "old.py")}
    assert ("delete", "old.py") in page and ("add", "oralcls/data/index.py") in page
    assert not {name for _, name in page} & {*publish_space.MODEL_FILES, "secret.csv"}
    (volume,) = api.folders["me/mouth-photo-check"]["space_volumes"]
    assert (volume.source, volume.mount_path) == ("me/mouth-photo-check-model", "/model")
    assert volume.read_only


def test_nothing_is_uploaded_if_everybody_can_see_the_model(small):
    pytest.importorskip("huggingface_hub")
    api = FakeApi(public=["me/mouth-photo-check-model"])
    with pytest.raises(SystemExit, match="private first"):
        publish_space.publish(api, "me", small)
    with pytest.raises(SystemExit, match="private first"):
        publish_space.open_for_everybody(api, "me")
    assert [step[0] for step in api.steps] == ["create"]


def test_opening_the_page_leaves_the_model_private():
    api = FakeApi()
    publish_space.open_for_everybody(api, "me")
    assert api.steps == [("settings", "me/mouth-photo-check", "space", False)]


def test_waits_for_the_new_version(capsys):
    states = [("RUNNING", "old"), ("OFFLINE", ""), ("RUNNING_BUILDING", "old"), ("RUNNING", "new")]
    api = FakeApi(states=states)
    assert publish_space.wait(api, "me/page", "new", pause=0.001) == "RUNNING"
    assert len(api.states) == 1
    assert "running building" in capsys.readouterr().out


def test_says_when_the_page_fails():
    api = FakeApi(states=[("BUILDING", None), ("BUILD_ERROR", None)])
    assert publish_space.wait(api, "me/page", "new", pause=0.001) == "BUILD_ERROR"
    api = FakeApi(states=[("BUILDING", None)])
    assert publish_space.wait(api, "me/page", "new", minutes=0.0005, pause=0.001) == "BUILDING"


def test_copies_the_files_without_a_login(tmp_path, capsys):
    assert publish_space.main(["--to", str(tmp_path / "page")]) == 0
    copied = {f.relative_to(tmp_path / "page").as_posix() for f in tmp_path.rglob("*.*")}
    assert copied | {"LICENSE"} == set(publish_space.page_files())
