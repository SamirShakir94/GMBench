"""Average observable thinking tokens, selecting only canonical returned replies."""
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from first_error import CONDITIONS, NAMES, REPO, read


def main():
    results = []
    for condition, manifest_path in CONDITIONS.items():
        manifest = read(REPO / manifest_path)
        for model in manifest['models']:
            name = next(v for k, v in NAMES.items() if model['label'].startswith(k))
            runs = model.get('runs') or ([s['run'] for s in model['shards']]
                                         if model.get('shards') else [model['run']])
            values, sources, seen = [], Counter(), set()
            for relative in runs:
                run = REPO / relative
                derived = {}
                audit = run / 'reasoning_token_audit.csv'
                if audit.exists():
                    with audit.open(encoding='utf-8', newline='') as f:
                        for row in csv.DictReader(f):
                            key = row['request_id']
                            assert key not in derived, 'Ambiguous reasoning audit response'
                            derived[key] = int(row['audited_reasoning_tokens'])
                returned = 0
                for path in run.glob('tracks/*/turns.jsonl'):
                    latest = {}
                    for line in path.read_text(encoding='utf-8').splitlines():
                        row = json.loads(line)
                        latest[row['turn']] = row
                    for row in latest.values():
                        if not isinstance(row.get('assistant_message'), str):
                            continue  # No generation returned for an over-context request.
                        key = row['request_id']
                        assert key not in seen, 'Repeated canonical model reply'
                        seen.add(key)
                        returned += 1
                        reported = ((row.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens')
                        if key in derived:
                            value, source = derived[key], 'generated-token-ID audit'
                        else:
                            value, source = reported, 'API-reported reasoning tokens'
                        assert type(value) is int and value >= 0, 'Missing reasoning usage is not zero'
                        values.append(value)
                        sources[source] += 1
                assert returned == read(run / 'summary.json')['responses_received']
            result = {
                'model': name, 'condition': condition, 'returned_responses': len(values),
                'authored_turns': 964, 'total_thinking_tokens': sum(values),
                'mean_thinking_tokens_per_returned_response': statistics.mean(values),
                'median_thinking_tokens_per_returned_response': statistics.median(values),
                'zero_thinking_responses': values.count(0), 'sources': dict(sources),
            }
            results.append(result)
            print(json.dumps(result))
    artifact = {
        'definition': 'Mean observable reasoning-token count per returned model response, including explicit zero counts and output-capped responses. Prefer the saved generated-token-ID audit when available, otherwise use explicit API reasoning usage. Never substitute zero for missing usage.',
        'coverage_note': 'Gemma 12B Q2_K has 808 returned replies; its 156 context-failure turns do not contribute fictional zero-token generations. Other conditions have 964 returned replies. Native marker-span counts exclude channel markers, channel labels and delimiter newlines in every block, including repeated malformed blocks. API counting conventions differ, so cross-backend values are approximate comparisons; total output tokens are the better measure of total generation work.',
        'models': results,
    }
    directory = REPO / 'analysis'
    (directory / 'thinking-token-results.json').write_text(json.dumps(artifact, indent=2) + '\n', encoding='utf-8')
    with (directory / 'thinking-token-results.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in results[0] if k != 'sources'])
        writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k != 'sources'} for row in results)


if __name__ == '__main__':
    main()
