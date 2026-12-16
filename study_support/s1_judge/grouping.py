"""S5 · Judge · Bind every expected local identifier in the wire schema before a judge call."""

from study_support.s1_judge.judge import check, record, validate


def keyed_schema(ids, item):
    ids = list(ids)
    check(len(ids) == len(set(ids)) and all(isinstance(key, str) and key for key in ids),
          "missing_or_duplicate_item")
    return record(**{key: item for key in ids})


def normalize(result, field, ids, schema):
    """Validate the entire wire result before converting it to the legacy local list."""
    validate(result, schema)
    return {**result, field: [{"id": key, **result[field][key]} for key in ids]}
