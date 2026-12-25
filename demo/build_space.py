"""Prepare the two folders to upload to Hugging Face. Uploads nothing.

``.cache/space/app`` is the Space and ``.cache/space/index`` is the dataset with the
search index. Files are chosen from a fixed list, so ``.env`` is never included,
and the app folder is rejected if anything in it looks like a key.

    python -m demo.build_space
"""

import json
import pickle
import re
import shutil
import sqlite3
from contextlib import closing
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
# Sexually explicit, and the public demo quotes passages word for word.
EXCLUDED_BOOKS = {"The_Romance_of_Lust_-_Anonymous"}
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


def remove_books(storage: Path, books: set[str]) -> int:
    """Delete every passage of ``books`` from a storage copy and count the rest."""
    with closing(sqlite3.connect(storage)) as database:
        found = {}
        # Qdrant's local mode pickles each point; this is our own index.
        for row_id, point in database.execute("SELECT id, point FROM points"):
            name = pickle.loads(point).payload.get("file_name")
            if name in books:
                found[row_id] = name
        missing = books - set(found.values())
        if missing:
            raise SystemExit(f"Refusing to build: not in the index: {', '.join(sorted(missing))}")
        database.executemany("DELETE FROM points WHERE id = ?", [(row_id,) for row_id in found])
        database.commit()
        # Without this, the deleted text would still be readable in the file.
        database.execute("VACUUM")
        return database.execute("SELECT COUNT(*) FROM points").fetchone()[0]


def build_index_folder(target: Path) -> None:
    """Copy the active collection only, without the excluded books."""
    shutil.rmtree(target, ignore_errors=True)
    collection = _collection_name()
    meta = json.loads((QDRANT_PATH / "meta.json").read_text(encoding="utf-8"))
    meta["collections"] = {collection: meta["collections"][collection]}
    storage = Path("collection") / collection / "storage.sqlite"
    (target / "qdrant" / storage).parent.mkdir(parents=True)
    shutil.copyfile(QDRANT_PATH / storage, target / "qdrant" / storage)
    count = remove_books(target / "qdrant" / storage, EXCLUDED_BOOKS)
    (target / "qdrant" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    manifest = json.loads(_manifest_path().read_text(encoding="utf-8"))
    manifest["point_count"] = count
    (target / "manifests").mkdir()
    (target / "manifests" / _manifest_path().name).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    build_app(PROJECT_ROOT, OUTPUT / "app")
    build_index_folder(OUTPUT / "index")
    for folder in ("app", "index"):
        files = [path for path in (OUTPUT / folder).rglob("*") if path.is_file()]
        size = sum(path.stat().st_size for path in files) / 2**20
        print(f"{OUTPUT / folder}: {len(files)} files, {size:.0f} MB")


if __name__ == "__main__":
    main()
