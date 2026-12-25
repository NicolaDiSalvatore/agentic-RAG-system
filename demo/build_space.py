"""Prepare the two folders to upload to Hugging Face. Uploads nothing.

``.cache/space/app`` is the Space and ``.cache/space/index`` is the dataset with the
search index. Files are chosen from a fixed list, so ``.env`` is never included,
and the app folder is rejected if anything in it looks like a key.

    python -m demo.build_space
"""

import json
import re
import shutil
from pathlib import Path

from src.config import PROJECT_ROOT
from src.indexing.build_index import QDRANT_PATH, _collection_name, _manifest_path

OUTPUT = PROJECT_ROOT / ".cache" / "space"
# Served by the Space: the demo and the library, without the API or evaluation.
APP_FILES = {
    "demo/app.py": "app.py",
    "demo/README.md": "README.md",
    "demo/requirements.txt": "requirements.txt",
    "demo/__init__.py": "demo/__init__.py",
    "demo/support.py": "demo/support.py",
    "LICENSE": "LICENSE",
}
SKIPPED_PACKAGES = {"api", "evaluation"}
KEY_PATTERN = re.compile(r"\b(gsk_|hf_|[sp]k-lf-|sk-)[A-Za-z0-9_-]{16,}")


def find_keys(folder: Path) -> list[str]:
    """Return files that are environment files or contain something like a key."""
    return [
        path.relative_to(folder).as_posix()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
        and (
            path.name.startswith(".env")
            or KEY_PATTERN.search(path.read_text(encoding="utf-8", errors="replace"))
        )
    ]


def build_app(root: Path, target: Path) -> None:
    """Copy the listed files, deleting the folder again if a key is found."""
    shutil.rmtree(target, ignore_errors=True)
    files = {root / source: target / name for source, name in APP_FILES.items()}
    for source in (root / "src").rglob("*.py"):
        relative = source.relative_to(root)
        if relative.parts[1] not in SKIPPED_PACKAGES:
            files[source] = target / relative
    for source, destination in files.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    leaks = find_keys(target)
    if leaks:
        shutil.rmtree(target)
        raise SystemExit(f"Refusing to build: possible keys in {', '.join(leaks)}")


def build_index_folder(target: Path) -> None:
    """Copy the active collection only, leaving out other index versions."""
    shutil.rmtree(target, ignore_errors=True)
    collection = _collection_name()
    meta = json.loads((QDRANT_PATH / "meta.json").read_text(encoding="utf-8"))
    meta["collections"] = {collection: meta["collections"][collection]}
    storage = Path("collection") / collection / "storage.sqlite"
    (target / "qdrant" / storage).parent.mkdir(parents=True)
    shutil.copyfile(QDRANT_PATH / storage, target / "qdrant" / storage)
    (target / "qdrant" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    manifest = _manifest_path()
    (target / "manifests").mkdir()
    shutil.copyfile(manifest, target / "manifests" / manifest.name)


def main() -> None:
    build_app(PROJECT_ROOT, OUTPUT / "app")
    build_index_folder(OUTPUT / "index")
    for folder in ("app", "index"):
        files = [path for path in (OUTPUT / folder).rglob("*") if path.is_file()]
        size = sum(path.stat().st_size for path in files) / 2**20
        print(f"{OUTPUT / folder}: {len(files)} files, {size:.0f} MB")


if __name__ == "__main__":
    main()
