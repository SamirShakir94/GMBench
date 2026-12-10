"""Audit reported reasoning usage without changing raw replies or scores.

vLLM 0.32's DeepSeek parser misses reasoning tokens when <think> is prefilled.
Use returned token IDs and the rendered prompt to count that span exactly.
"""
import argparse
import csv
import json
from pathlib import Path


def count_prefilled_thinking(ids, start_id, end_id, prefilled):
    depth = 1 if prefilled and start_id not in ids else 0
    count = 0
    for token in ids:
        if token == start_id:
            depth += 1
        elif token == end_id:
            depth = max(0, depth - 1)
        elif depth:
            count += 1
    return count


def audit(run):
    run = Path(run)
    tokenizer = run / 'hosting/tokenizer/tokenizer.json'
    if not tokenizer.exists():
        return None
    data = json.loads(tokenizer.read_text(encoding='utf-8'))
    vocab = dict(data['model']['vocab'])
    vocab.update({row['content']: row['id'] for row in data.get('added_tokens', [])})
    start, end = vocab.get('<think>'), vocab.get('</think>')
    if start is None or end is None:
        return None
    rows = []
    for path in sorted(run.glob('tracks/*/responses.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            if record.get('http_status') != 200 or not record.get('raw_body'):
                continue
            body = json.loads(record['raw_body'])
            choice = body['choices'][0]
            ids = choice.get('token_ids')
            prompt = body.get('prompt_text')
            if ids is None or not isinstance(prompt, str):
                continue
            prefilled = prompt.rstrip().endswith('<think>')
            counted = count_prefilled_thinking(ids, start, end, prefilled)
            usage = body.get('usage') or {}
            reported = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
            completion = usage.get('completion_tokens')
            rows.append(dict(
                track_id=path.parent.name, turn=record['turn'],
                request_id=record['request_id'], attempt=record.get('attempt'),
                model_response_id=body.get('id'), api_reasoning_tokens=reported,
                audited_reasoning_tokens=counted, completion_tokens=completion,
                audited_non_reasoning_tokens=completion-counted if completion is not None else None,
                prefilled_think=prefilled, source='generated-token-ids-v1',
            ))
    if not rows:
        return None
    output = run / 'reasoning_token_audit.csv'
    temporary = output.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    (run / 'reasoning_token_audit.README.txt').write_text(
        'Use audited_reasoning_tokens for this deployment. vLLM 0.32 reports zero '
        'for reasoning whose opening <think> is prefilled in the prompt. Counts here '
        'use original generated token IDs and the rendered prompt, excluding thinking '
        'marker tokens. Raw API responses, original usage and scores are unchanged. '
        'Join by request_id (and attempt), selecting the response used in turns.jsonl.\n',
        encoding='utf-8',
    )
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(f'Audited responses: {audit(args.run) or 0}')
