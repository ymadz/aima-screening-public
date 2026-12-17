"""Generate and verify participant-level roles for the eligible-only study."""
from collections import Counter

from sklearn.model_selection import StratifiedKFold


def check_pair_roles(train, held, population):
    training, validation = set(train), set(held)
    if (len(training) != len(train) or len(validation) != len(held)
            or not training or not validation or training & validation
            or training | validation != set(population)):
        raise ValueError("Participant roles overlap, repeat, or differ from the frozen population")


def verify_scopes(cases, scopes):
    anchor = {}
    seen_cases = set()
    hashes = {}
    for row in cases:
        subject, site, fold = row["subject_id"], row["modality"], row["outer_fold"]
        if site not in {"eyelid", "nail"} or (subject, site) in seen_cases:
            raise ValueError("Invalid or repeated participant-modality case")
        seen_cases.add((subject, site))
        if anchor.setdefault(subject, fold) != fold:
            raise ValueError("A participant has multiple outer folds")
        for key in ("original_source_sha256", "annotation_image_sha256", "mask_sha256", "roi_sha256"):
            if hashes.setdefault((key, row[key]), subject) != subject:
                raise ValueError("Exact asset duplicates cross participant IDs")
    if set(anchor.values()) != set(range(1, 6)) or set(scopes) != set(map(str, range(1, 6))):
        raise ValueError("Expected the five frozen outer folds")
    for str_fold, record in scopes.items():
        fold = int(str_fold)
        train, test = record["train"], record["test"]
        check_pair_roles(train, test, anchor)
        if set(test) != {s for s, f in anchor.items() if f == fold}:
            raise ValueError("Held-out IDs differ from the frozen outer assignment")
        if len(record["inner"]) != 3:
            raise ValueError("Expected three proposed inner folds")
        validated = Counter()
        for inner in record["inner"]:
            check_pair_roles(inner["train"], inner["validation"], train)
            validated.update(inner["validation"])
        if validated != Counter(train):
            raise ValueError("Inner validation does not cover outer training exactly once")


def make_scopes(cases, anchor, strata, seed):
    scopes = {}
    for fold in range(1, 6):
        train = sorted(s for s in anchor if anchor[s] != fold)
        test = sorted(s for s in anchor if anchor[s] == fold)
        split = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fold)
        inner = [{"train": [train[i] for i in a], "validation": [train[i] for i in b]}
                 for a, b in split.split(train, [strata[s] for s in train])]
        scopes[str(fold)] = {"train": train, "test": test, "inner": inner}
    verify_scopes(cases, scopes)
    return scopes
