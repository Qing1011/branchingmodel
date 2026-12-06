"""Portable package paths and explicit resolution of external research assets."""
from pathlib import Path
import csv
import hashlib
import io
import json
import os
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "generated"
_MAP = None


def mappings():
    global _MAP
    if _MAP is None:
        _MAP = json.loads((DATA / "manifests/relocation_map.json").read_text())
    return _MAP


def external_path(original):
    """Use an explicit override, a relocated T7 root, or the recorded local asset.

    The default records where the input was found during packaging. Publication
    users should set BRANCHING_EXTERNAL_MAP to a JSON original-path/new-path map,
    or BRANCHING_DATA_ROOT to the directory originally named Branching_data.
    No external input is copied, downloaded, regenerated, or modified here.
    """
    original = str(original)
    override = os.environ.get("BRANCHING_EXTERNAL_MAP")
    if override:
        values = json.loads(Path(override).read_text())
        if original in values:
            return Path(values[original]).expanduser()
        for old, new in sorted(values.items(), key=lambda pair: -len(pair[0])):
            if original.startswith(old.rstrip("/") + "/"):
                return Path(new).expanduser() / original[len(old.rstrip("/")) + 1:]
    raw_root = os.environ.get("BRANCHING_DATA_ROOT")
    marker = "/Volumes/T7/Branching_data/"
    if raw_root and original.startswith(marker):
        return Path(raw_root).expanduser() / original[len(marker):]
    return Path(original)


def mobility_csv():
    """Materialize the original text matrix only for code that requires loadtxt."""
    destination = OUTPUT / "cache/W_avg.csv"
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(DATA / "common/W_avg.csv.zip") as archive:
            names = [n for n in archive.namelist() if n.endswith("W_avg.csv") and "__MACOSX" not in n]
            if len(names) != 1:
                raise ValueError("expected one original W_avg.csv in archive")
            destination.write_bytes(archive.read(names[0]))
    return destination


def resolve_original(path):
    """Resolve path-valued fields in copied source records without changing them."""
    path = str(path)
    record = mappings()
    if path in record["files"]:
        return ROOT / record["files"][path]
    prefix = record["original_workspace"]
    if path == prefix:
        return ROOT
    if path.startswith(prefix + "/"):
        relative = path[len(prefix) + 1:]
        if relative in ("data/W_avg.csv", "codes/W_avg.csv"):
            return mobility_csv()
        for old, new in sorted(record["directories"].items(), key=lambda pair: -len(pair[0])):
            if relative == old or relative.startswith(old + "/"):
                candidate = ROOT / (new + relative[len(old):])
                if candidate.exists() or not Path(path).exists():
                    return candidate
        return external_path(path)
    if path.startswith(("/Volumes/", "/insomnia", "/rds/")):
        return external_path(path)
    return Path(path)


def relocate_values(value):
    if isinstance(value, dict):
        return {str(resolve_original(k)) if isinstance(k, str) and k.startswith(("/Volumes/", mappings()["original_workspace"])) else k: relocate_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate_values(v) for v in value]
    if isinstance(value, str) and value.startswith(("/Volumes/", "/insomnia", "/rds/", mappings()["original_workspace"])):
        return str(resolve_original(value))
    return value


def relocated_json_loads(payload, *args, **kwargs):
    return relocate_values(json.loads(payload, *args, **kwargs))


class _RelocatedDictReader(csv.DictReader):
    def __next__(self):
        return relocate_values(super().__next__())


def relocated_dict_reader(handle, *args, **kwargs):
    return _RelocatedDictReader(handle, *args, **kwargs)
