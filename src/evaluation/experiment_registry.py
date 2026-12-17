"""Validate and render AIMA's navigational experiment manifests without fitting.

Scientific implementations and immutable bundles keep their original paths.
This module uses the standard library and never reads patient-level tables.
Only the explicit ``--render`` action writes the aggregate Markdown index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
INDEX = "docs/research/EXPERIMENT_REGISTRY.md"
CATEGORIES = ("eyelid", "nail", "fusion", "segmentation", "public", "exploratory")
STATUSES = {
    "COMPLETED_VERIFIED", "COMPLETED_UNVERIFIED", "IN_PROGRESS", "PLANNED",
    "BLOCKED", "STOPPED", "QUARANTINED",
}


def sha256(path: Path) -> str:
    """Hash file bytes using the supported Python 3.10 runtime."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(root: Path, value: str) -> Path:
    """Resolve a repository-relative or explicitly external evidence path."""
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_records(root: Path = ROOT) -> list[dict[str, Any]]:
    """Load manifests named by the single path catalogue, rejecting duplicates."""
    catalogue = json.loads((root / "experiments/catalog.json").read_text())
    if catalogue.get("schema_version") != 1:
        raise ValueError("Unsupported experiment catalogue schema")
    paths = catalogue.get("manifests", [])
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Empty or duplicate experiment manifest paths")
    records = []
    ids: set[str] = set()
    project = root.resolve()
    homes = (project / "experiments", project / "archive/experiments")
    for value in paths:
        path = (root / value).resolve()
        if not any(path.is_relative_to(home) for home in homes):
            raise ValueError("Experiment manifest escapes the active and archived experiment homes")
        record = json.loads(path.read_text())
        if record.get("id") in ids:
            raise ValueError("Duplicate experiment ID")
        ids.add(record.get("id"))
        record["_manifest_path"] = value
        records.append(record)
    return records


def validate_record(record: dict[str, Any], root: Path = ROOT,
                    artifacts: bool = False) -> list[str]:
    """Check experiment identity, evidence paths, scope and optional frozen hashes."""
    errors: list[str] = []
    name = record.get("id", "<missing ID>")
    required = ("id", "title", "category", "status", "objective", "method",
                "cohort", "finding", "limitations", "artifact_root",
                "artifacts", "reproduction")
    for field in required:
        if field not in record or not record[field]:
            errors.append(f"{name}: missing {field}")
    if not record.get("source_files") and not record.get("source_unavailable_reason"):
        errors.append(f"{name}: missing source implementation or explicit provenance gap")
    if record.get("schema_version") != 1:
        errors.append(f"{name}: unsupported schema")
    if record.get("category") not in CATEGORIES or record.get("status") not in STATUSES:
        errors.append(f"{name}: invalid category/status")
    cohort = record.get("cohort", {})
    if all(key in cohort for key in ("subjects", "anemia", "non_anemia")):
        counts = [cohort[key] for key in ("subjects", "anemia", "non_anemia")]
        if not all(isinstance(value, int) and value >= 0 for value in counts):
            errors.append(f"{name}: invalid cohort counts")
        elif counts[0] != counts[1] + counts[2]:
            errors.append(f"{name}: cohort counts do not add up")
    if cohort.get("source") == "local" and cohort.get("evaluation") == "external_validation":
        errors.append(f"{name}: current local development evidence is not external validation")
    if not resolve(root, record.get("artifact_root", "<missing>")).is_dir():
        errors.append(f"{name}: missing canonical artifact directory")
    paths = list(record.get("source_files", []))
    paths += [p for kind, values in record.get("artifacts", {}).items()
              if kind != "checkpoints" for p in values]
    for value in paths:
        if not resolve(root, value).is_file():
            errors.append(f"{name}: unresolved evidence path {value}")
    if record.get("status") == "COMPLETED_VERIFIED":
        if not record.get("source_files"):
            errors.append(f"{name}: verified model record has no implementation evidence")
        if not record.get("artifacts", {}).get("metrics"):
            errors.append(f"{name}: completed model record has no metric evidence")
        if not record.get("artifacts", {}).get("predictions"):
            errors.append(f"{name}: completed model record has no prediction evidence")
    if artifacts:
        pinned = {**record.get("reference_hashes", {}),
                  **record.get("source_reference_hashes", {})}
        for value, expected in pinned.items():
            path = resolve(root, value)
            if not path.is_file() or sha256(path) != expected:
                errors.append(f"{name}: changed pinned evidence {value}")
        for entry in record.get("hash_manifests", []):
            path = resolve(root, entry["path"])
            if not path.is_file() or sha256(path) != entry["sha256"]:
                errors.append(f"{name}: checksum manifest changed")
                continue
            ledger = json.loads(path.read_text())
            for relative, expected in ledger.items():
                expected = expected.get("sha256") if isinstance(expected, dict) else expected
                if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                    errors.append(f"{name}: unsupported checksum entry")
                    continue
                target = path.parent / relative
                if not target.is_file() or sha256(target) != expected:
                    errors.append(f"{name}: frozen artifact mismatch: {relative}")
    if "reproducibility" in record:
        proof = record["reproducibility"]
        classification = proof.get("classification")
        if classification not in {"Fully reproducible", "Runnable", "Replayable", "Verifiable only",
                                  "Incomplete", "Historical/unfinished"}:
            errors.append(f"{name}: invalid reproduction classification")
        if classification == "Fully reproducible" and not (
                proof.get("retraining") == "PASS" and proof.get("fresh_numerical_reproduction") == "PASS"):
            errors.append(f"{name}: fully reproducible requires demonstrated fresh training and numerical agreement")
        if classification == "Runnable" and proof.get("retraining") != "PASS":
            errors.append(f"{name}: runnable requires completed training")
        if classification == "Replayable" and proof.get("replay") != "PASS":
            errors.append(f"{name}: replayable requires demonstrated saved inference")
        for operation in ("replay", "retrain"):
            op = record.get("operations", {}).get(operation, {})
            if not op.get("argv") and not op.get("reason"):
                errors.append(f"{name}: {operation} requires an executable argv or an explicit gap")
    return errors


def markdown_link(value: str, parent: Path, root: Path, label: str | None = None) -> str:
    """Create portable relative links inside the repo; retain external paths."""
    target = resolve(root, value)
    relative = os.path.relpath(target, parent) if target.is_relative_to(root) else str(target)
    return f"[{label or value}](<{relative}>)"


def render_index(records: list[dict[str, Any]], root: Path = ROOT) -> str:
    """Render a concise human index; manifests carry the full evidence inventory."""
    parent = root / Path(INDEX).parent
    lines = ["# AIMA experiment registry", "",
             "**Current index — reconciled 29 October 2026.** This is the single human experiment index. "
             "Each experiment owns a folder with README, manifest, tested operation definitions and safe experiment-specific files. "
             "Its categorized JSON companions contain objective, architecture, cohort, exact code/configuration, "
             "folds/scopes, final metrics/predictions, checkpoint patterns, intermediate features, figures, "
             "source/pinned hashes, status, limits and reproduction instructions. Canonical artifacts are referenced, never copied.", "",
             "After an approved manifest update, use `python scripts/validate_research_docs.py --render`; "
             "check-only is the default, and `--artifacts` rehashes registered evidence without fitting.", "",
             "## Interpretation and status", "",
             "`COMPLETED_VERIFIED` means a preserved completed research record with verification evidence, "
             "not an accepted clinical model. `COMPLETED_UNVERIFIED` has output but incomplete independent verification; "
             "`IN_PROGRESS`, `PLANNED` and `BLOCKED` describe unfinished, proposed or gated work. "
             "`STOPPED` preserves failed/superseded attempts; `QUARANTINED` excludes an invalid dataset from active input.", "",
             "All local classifier results are repeatedly reused internal development CV, with no untouched classifier "
             "holdout, external clinical validation or clinical cutoff. The 119-subject eyelid cohort (19/100), "
             "114-subject nail/fusion cohort (19/95) and 113-subject corrected-ROI cohort (18/95) are distinct. "
             "E4 robust18 and E5 C are predefined secondary thesis references alongside their unfavorable primary policies; "
             "NHB-E1 predicts continuous Hb with a secondary anemia screen. Exact original training lineage is in frozen "
             "run records; observed checkout HEAD is not asserted to be the training commit.", "",
             "[Methods](../methodology/README.md) · [limitations](LIMITATIONS.md) · "
             "[dataset inventory](../../data/README.md) · [source map](../../src/README.md) · "
             "[new experiment](../workflows/new-experiment.md)", "",
             "## Reproducibility matrix", "",
             "Capabilities below are outcomes of actual commands, separately from historical study completion. "
             "Fully reproducible requires fresh training and accepted numerical agreement within the stated scope. "
             "Cached-feature training does not establish raw-image/pretraining regeneration. Runnable requires completed training; "
             "Replayable requires saved inference agreement. Untested entry points do not qualify. "
             "Verification checks declared hashes/provenance and available original endpoint checkers, not every unregistered byte. "
             "Replay commands that refit small diagnostic/inner models say so in their manifests. All receipts are private isolated outputs.", "",
             "| Experiment home | Classification | Verify | Replay | Train | Fresh agreement | External working directory |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for record in records:
        proof = record.get("reproducibility", {})
        home = str(Path(record["_manifest_path"]).parent / "README.md")
        lines.append("| " + " | ".join([
            markdown_link(home, parent, root, record["id"]), proof.get("classification", "unaudited"),
            proof.get("verification", "untested"), proof.get("replay", "untested"),
            proof.get("retraining", "untested"), proof.get("fresh_numerical_reproduction", "untested"),
            ("required by recorded source/bundle path" if record.get("external_working_directory_required")
             else "static references; requirement not isolated" if record.get("runtime_external_references")
             else "none detected"),
        ]) + " |")
    lines += ["", "Use `aima_env/bin/python experiments/run.py list`, `inspect ID`, `verify ID`, "
              "`replay ID` or `retrain ID`. `--dry-run` previews a configured operation without fitting or writing. "
              "Unsupported operations fail with a precise reason. New outputs go below ignored "
              "`data/processed/reproduction_runs/`; existing or accepted locations are rejected.", "",
              "### Retraining gaps", "",
              "The following records have no demonstrated complete retraining through the current interface. "
              "An available original script is evidence of an entry point, not successful execution. "
              "Expensive neural/pretraining studies were not automatically retrained.", "",
              "| Experiment | Current gap / untested prerequisite |", "| --- | --- |"]
    for record in records:
        if record.get("reproducibility", {}).get("retraining") != "PASS":
            reason = record.get("operations", {}).get("retrain", {}).get("reason", "Configured but not completed; see home for procedure and dependencies.")
            lines.append(f"| {record['id']} | {reason.replace('|', '/')} |")
    lines += [""]
    for category in CATEGORIES:
        lines += [f"## {category.capitalize()}", ""]
        for record in (r for r in records if r["category"] == category):
            cohort = record["cohort"]
            counts = (f"{cohort['subjects']} subjects ({cohort['anemia']}/{cohort['non_anemia']} anemia/non-anemia)"
                      if "subjects" in cohort else "annotation / feasibility; no anemia validation claim")
            entry = markdown_link(str(Path(record["_manifest_path"]).parent / "README.md"), parent, root, "experiment home")
            bundle = markdown_link(record["artifact_root"], parent, root, "canonical bundle")
            reports = record["artifacts"].get("reports", [])
            report_link = (markdown_link(reports[0], parent, root, "original report")
                           if reports else "reports/verification in manifest")
            first_source = record.get("source_files", [])
            source_link = (markdown_link(first_source[0], parent, root, "source entry")
                           if first_source else "source implementation not located; gap recorded in manifest")
            lines += [f"### {record['id']} — {record['title']}", "",
                      f"**{record['status']}** · {record['evidence_role'].replace('_', ' ')} · {counts}", "",
                      record["objective"] + " " + record["method"], "",
                      f"**Finding:** {record['finding']}", "",
                      f"{entry} · {bundle} · {report_link} · {source_link}", ""]
    lines += ["## Cross-study limits and unfinished work", "",
              "All negative arms and historical checkpoints remain preserved. Repeated internal comparisons do not "
              "establish independent model preference. Conditional intervals omit refit/selection uncertainty; "
              "training-specificity/referral constraints can fail on held-out scores. Attached-bed independent reviewer "
              "agreement, external/prospective validation, authenticated clinical/acquisition governance, clinical "
              "calibration/fairness and deployment remain unfinished or unestablished. See each original report and the "
              "current limitations; no research method or clinical approval is changed by this index.", ""]
    return "\n".join(lines)


def check_document_links(root: Path) -> list[str]:
    """Check active documentation; immutable snapshots keep their origin crosswalk."""
    errors = []
    paths = [root / "README.md", root / "AGENTS.md"]
    paths += [root / name for name in ("data/README.md", "archive/README.md")
              if (root / name).is_file()]
    paths += [p for folder in ("docs", "experiments", "results", "src", "thesis")
              for p in (root / folder).glob("**/*.md")
              if not (str(p.relative_to(root)).startswith("docs/archive/")
                      or "__pycache__" in p.parts)]
    paths += list((root / "archive/experiments").glob("*/*/README.md"))
    paths += list((root / "archive/experiments").glob("*/*/CONSOLIDATION.md"))
    for path in paths:
        for value in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text()):
            target = value.strip().strip("<>").split("#", 1)[0]
            target = re.sub(r":\d+(?::\d+)?$", "", target)
            if not target or target.startswith(("https://", "http://", "mailto:")):
                continue
            dest = Path(target) if Path(target).is_absolute() else path.parent / target
            if not dest.exists():
                errors.append(f"Broken active documentation link: {path.relative_to(root)} -> {target}")
    return errors


def check_history(root: Path) -> list[str]:
    """Prove the complete pre-consolidation text remains recoverable verbatim."""
    path = root / "docs/archive/pre-organization-2026-10-28/migration.json"
    if not path.is_file():
        return ["Missing documentation migration crosswalk"]
    errors = []
    for item in json.loads(path.read_text())["documents"]:
        archived = root / item["archived_path"]
        if not archived.is_file() or sha256(archived) != item["original_sha256"]:
            errors.append(f"Historical text changed or missing: {item['original_path']}")
    return errors


def validate(root: Path = ROOT, artifacts: bool = False, render: bool = False) -> dict[str, Any]:
    """Verify navigational organization and optionally all registered artifacts."""
    records = load_records(root)
    errors = [error for record in records for error in validate_record(record, root, artifacts)]
    source = root / "data/raw/local/metadata/frozen_2026-10-07/AIMA Patients Metadata - Sheet1 values.csv"
    provenance = json.loads((source.parent / "provenance.json").read_text())
    if sha256(source) != provenance["frozen_csv_sha256"]:
        errors.append("Canonical metadata hash mismatch")
    generated = render_index(records, root)
    if render and not errors:
        (root / INDEX).write_text(generated)
    elif (root / INDEX).read_text() != generated:
        errors.append("Registry differs from experiment manifests; review then use --render")
    errors += check_history(root)
    errors += check_document_links(root)
    return {"status": "PASS" if not errors else "FAIL", "experiments": len(records),
            "categories": len(CATEGORIES), "artifact_hashes_checked": artifacts,
            "historical_text_preserved": not check_history(root), "errors": errors,
            "recorded_source_conflicts": [r["id"] for r in records if r.get("source_conflict")],
            "patient_level_tables_read": False, "training_started": False}


def main() -> int:
    """Expose check-only by default, with explicit render/hash options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", action="store_true", help="Rehash registered saved artifacts; no fitting")
    parser.add_argument("--render", action="store_true", help="Refresh the generated human registry after manifest review")
    args = parser.parse_args()
    try:
        result = validate(artifacts=args.artifacts, render=args.render)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"status": "FAIL", "errors": [str(exc)], "training_started": False}
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
