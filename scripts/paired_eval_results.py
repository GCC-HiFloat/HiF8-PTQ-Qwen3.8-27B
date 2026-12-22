"""Validate document coverage independently for every harness scoring filter."""


def validate_coverage(result, task, expected_count):
    rows = result['samples'][task]
    expected_filters = {'strict-match', 'flexible-extract'} if task == 'gsm8k_ten' else {'none'}
    by_filter = {}
    for row in rows:
        group = by_filter.setdefault(row.get('filter', 'none'), {})
        doc_id = row['doc_id']
        if doc_id in group:raise ValueError('Duplicate document in the same scoring filter')
        group[doc_id] = row
    if set(by_filter) != expected_filters:raise ValueError('Missing or unexpected scoring filter')
    for group in by_filter.values():
        if set(group) != set(range(expected_count)):
            raise ValueError('Incomplete task document coverage')
    # Filter variants must score exactly the same documents and generated answers.
    groups = list(by_filter.values())
    for other in groups[1:]:
        for doc_id, row in groups[0].items():
            for key in ('doc_hash', 'prompt_hash', 'target_hash', 'resps', 'arguments'):
                if row.get(key) != other[doc_id].get(key):
                    raise ValueError('Scoring filters refer to different model outputs')
    return {'samples': expected_count, 'logged_sample_rows': len(rows),
            'scoring_filters': sorted(by_filter)}
