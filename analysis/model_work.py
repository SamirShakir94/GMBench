"""Coarse generation-work proxy; no quantization or hardware multiplier."""
import csv
import json
from first_error import CONDITIONS, NAMES, REPO, read

# Rounded model sizes, not exact arithmetic-operation counts. E4B uses the
# official4.5B effective size, not its8B total including embedding tables.
PARAMETERS_B = {
    'Gemma 4 12B': 12.0,
    'Qwen3.5 9B': 9.0,
    'Gemma 4 E4B': 4.5,
    'Qwen3.5 4B': 4.0,
    'Qwen3.5 2B': 2.0,
}


def main():
    results = []
    for condition, manifest_path in CONDITIONS.items():
        manifest = read(REPO / manifest_path)
        for model in manifest['models']:
            name = next(v for k, v in NAMES.items() if model['label'].startswith(k))
            paths = model.get('runs') or ([x['run'] for x in model['shards']]
                                         if model.get('shards') else [model['run']])
            tokens = received = 0
            seen = set()
            for relative in paths:
                run = REPO / relative
                run_tokens = run_received = 0
                for path in run.glob('tracks/*/turns.jsonl'):
                    latest = {}
                    for line in path.read_text(encoding='utf-8').splitlines():
                        row = json.loads(line)
                        latest[row['turn']] = row
                    for row in latest.values():
                        if not isinstance(row.get('assistant_message'), str):
                            continue
                        assert row['request_id'] not in seen
                        seen.add(row['request_id'])
                        count = row['usage']['completion_tokens']
                        assert type(count) is int and count >= 0
                        run_tokens += count
                        run_received += 1
                summary = read(run / 'summary.json')
                assert run_received == summary['responses_received']
                tokens += run_tokens
                received += run_received
            expected = model.get('result', {})
            if 'completion_tokens' in expected:
                assert tokens == expected['completion_tokens']
            average = tokens / received
            work = PARAMETERS_B[name] * average / 1000
            result = {
                'model': name, 'condition': condition,
                'assumed_effective_parameters_billions': PARAMETERS_B[name],
                'returned_responses': received, 'total_output_tokens': tokens,
                'mean_output_tokens_per_returned_response': average,
                'mean_work_trillion_parameter_tokens_per_response': work,
                'mean_generation_TFLOP_equivalent_ignoring_attention': 2 * work,
            }
            results.append(result)
            print(json.dumps(result))
    report = {
        'definition': 'Generation work=N_effective*total generated tokens. Report mean per returned response in trillion parameter-tokens. Rounded model-size assumptions are explicit. All output tokens, including reasoning, final text, control tokens, repetition and output-capped failures, contribute. No bit-width multiplier is applied.',
        'limitations': 'A coarse model-work proxy, not measured FLOPs, energy, latency or money. Omits input/prefill work, attention and backend overhead. Twice the index is a rough TFLOP-equivalent under the2NT approximation. Gemma12B Q2_K averages808 returned replies; other conditions average964. Missing context-failure replies are not invented as zero-token generations.',
        'models': results,
    }
    (REPO / 'analysis/model-work-results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with (REPO / 'analysis/model-work-results.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()
