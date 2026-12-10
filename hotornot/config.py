"""Load hotornot.toml (paths, column map, judge, pilot) and scales.toml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]

DEFAULT_COLUMNS = {
    "id": "FolioID", "neighborhood": "", "grade": "", "grade_order": [],
    "year_built": "", "effective_year": "", "effective_age": "", "photo_date": "",
    "impcode": "", "impcode_keep": [], "as_of_year": 0,
    "extra": [],   # extract columns carried through as-is (stored in extra_json)
}


def _read(path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_config(path=None) -> dict:
    path = Path(path) if path else REPO / "hotornot.toml"
    cfg = _read(path)
    cfg["columns"] = {**DEFAULT_COLUMNS, **cfg.get("columns", {})}
    # resolve relative paths against the config file's folder
    base = path.parent
    for k, v in cfg.get("paths", {}).items():
        cfg["paths"][k] = (base / v).resolve() if v else None
    return cfg


@dataclass(frozen=True)
class Scale:
    name: str
    version: int
    question: str
    guidance: str
    ignore: str
    label: str = ""
    higher_is_better: bool = True
    family: str = ""          # construct this scale measures; defaults to its own name
    polarity: int = 1         # -1 for a reverse-keyed wording of the family

    @property
    def base(self) -> str:
        return self.family or self.name

    @property
    def is_variant(self) -> bool:
        return self.base != self.name

    @property
    def prompt_id(self) -> str:
        return f"{self.name}.v{self.version}"

    @property
    def text(self) -> str:
        """Exactly what a judge sees (the A/B menu is added by the judge)."""
        parts = [self.question, self.guidance]
        body = " ".join(p for p in parts if p)
        return f"{body}\n\n{self.ignore}" if self.ignore else body


def load_scales(path=None) -> dict[str, Scale]:
    raw = _read(Path(path) if path else REPO / "scales.toml")
    ignore = raw.get("ignore", "")
    return {
        name: Scale(name=name, version=int(s["version"]), question=s["question"],
                    guidance=s.get("guidance", ""), ignore=s.get("ignore", ignore),
                    label=s.get("label", ""), higher_is_better=bool(s.get("higher_is_better", True)),
                    family=s.get("family", ""), polarity=int(s.get("polarity", 1)))
        for name, s in raw.get("scales", {}).items()
    }


@dataclass(frozen=True)
class Screen:
    """A yes/no question about ONE photo: a usability gate (e.g. "is the house
    clearly visible?"), not a ranking scale. P(yes) below `threshold` flags the
    photo. Versioned like scales: prompt_id = "<name>.v<version>"."""
    name: str
    version: int
    question: str
    threshold: float = 0.5

    @property
    def prompt_id(self) -> str:
        return f"{self.name}.v{self.version}"

    @property
    def text(self) -> str:
        """Exactly what the judge sees (the Yes/No menu is added by the scorer)."""
        return self.question


def load_screens(path=None) -> dict[str, Screen]:
    raw = _read(Path(path) if path else REPO / "scales.toml")
    return {
        name: Screen(name=name, version=int(s["version"]), question=s["question"],
                     threshold=float(s.get("threshold", 0.5)))
        for name, s in raw.get("screens", {}).items()
    }
