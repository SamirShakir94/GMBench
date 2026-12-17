"""Summarize observed error-free prefixes without inventing failures on perfect tracks."""
import csv
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONDITIONS = {
    '4-bit': 'experiments/five-model-int4-results.json',
    '8-bit': 'experiments/int8-prefix-thinking-v1.json',
    'Q2_K': 'experiments/gguf-q2k-prefix-thinking-v1.json',
}
NAMES = {
    'qwen35-2b': 'Qwen3.5 2B',
    'qwen35-4b': 'Qwen3.5 4B',
    'qwen35-9b': 'Qwen3.5 9B',
    'gemma4-e4b': 'Gemma 4 E4B',
    'gemma4-12b': 'Gemma 4 12B',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tracks_in(run):
    summary = read(run / 'summary.json')
    metadata = read(run / 'run.json')
    assert set(metadata['track_ids']) == {t['track_id'] for t in summary['tracks']}
    for track in summary['tracks']:
        path = run / 'tracks' / track['track_id'] / 'turns.jsonl'
        latest = {}
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            latest[row['turn']] = row
        length = track['authored_turns']
        first = next((n for n in range(1, length + 1)
                      if latest.get(n, {}).get('score', 0) != 1), None)
        assert first == track['first_incorrect_turn'], 'Journal/summary first error differs'
        # Missing turns are acceptable only AFTER a recorded terminal context error.
        missing = set(range(1, length + 1)) - latest.keys()
        if missing:
            terminal = [n for n, row in latest.items() if row.get('status') == 'context_limit']
            assert len(terminal) == 1 and min(missing) == terminal[0] + 1
            assert missing == set(range(terminal[0] + 1, length + 1))
        yield {
            'track_id': track['track_id'],
            'authored_turns': length,
            'first_error_turn': first,
            'correct_turns_before_first_error': first - 1 if first else length,
            'perfect_track': first is None,
            'first_error_type': latest[first]['status'] if first else None,
            'run': str(run.relative_to(REPO)).replace('\\', '/'),
        }


def main():
    results, details = [], []
    for condition, relative in CONDITIONS.items():
        manifest = read(REPO / relative)
        assert manifest['status'] == 'complete'
        for model in manifest['models']:
            name = next(value for prefix, value in NAMES.items() if model['label'].startswith(prefix))
            paths = model.get('runs') or ([x['run'] for x in model['shards']]
                                         if model.get('shards') else [model['run']])
            rows = [t for path in paths for t in tracks_in(REPO / path)]
            assert len(rows) == len({t['track_id'] for t in rows}) == 36
            assert sum(t['authored_turns'] for t in rows) == 964
            failures = [t['first_error_turn'] for t in rows if not t['perfect_track']]
            clean = [t['correct_turns_before_first_error'] for t in rows]
            result = {
                'model': name, 'condition': condition, 'tracks': len(rows),
                'mean_correct_turns_before_first_error': statistics.mean(clean),
                'median_correct_turns_before_first_error': statistics.median(clean),
                'mean_first_error_turn_among_failed_tracks': statistics.mean(failures) if failures else None,
                'failed_tracks': len(failures), 'perfect_tracks': len(rows) - len(failures),
                'first_turn_errors': sum(n == 1 for n in failures),
            }
            results.append(result)
            details.extend(dict(model=name, condition=condition, **t) for t in rows)
            print(json.dumps(result))
    output = {
        'definition': 'Mean observed correct turns before first error across all36tracks; first-turn error contributes0. A perfect track contributes its full authored length and is right-censored, not assigned a fictional failure. This is an observed prefix-length measure, not an uncensored mean time-to-failure.',
        'additional_metric': 'Mean first-error turn among failed tracks is1-based and excludes perfect tracks; always report the perfect-track count with it.',
        'notes': 'Uses canonical primary4-bit,8-bit andQ2_K manifests only; excludes retired parents, pilots and the separate4090 caching experiment. Unattempted turns after a terminal context failure count0; they cannot move the first error earlier than the recorded capacity failure.',
        'models': results,
    }
    destination = REPO / 'analysis'
    (destination / 'first-error-results.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    for filename, rows in [('first-error-models.csv', results), ('first-error-tracks.csv', details)]:
        with (destination / filename).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
