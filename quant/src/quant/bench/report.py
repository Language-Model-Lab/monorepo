import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[3] / "results" / "bench"


def write_invalid_report(directory: Path, stem: str, reason: str, diagnostics: dict) -> int:
    """Replace any old headline with an explicitly invalid artifact; retain raw diagnostic attempts."""
    write_json(directory / f"{stem}.json", {**diagnostics, "valid": False, "reason": reason, "headline": None,
                                           "summary": []})
    (directory / f"{stem}.md").write_text(f"# Invalid benchmark\n\n{reason}\n")
    write_csv(directory / f"{stem}.csv", [])
    return 1


#One row per dict; columns in order of first appearance across all rows.
def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
