"""Replay reviewed buyer spans without changing any unreviewed prediction."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from solve import load_rows, write_output


def fingerprint(row):
    """Match the exact conversation and vertical without storing message text."""
    canonical = json.dumps([row[1], row[2]], ensure_ascii=False,
                           sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def read_predictions(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['chat_id', 'target_price']:
            raise ValueError('Expected columns chat_id,target_price')
        predictions = {}
        for record in reader:
            key = record['chat_id']
            if key in predictions or not record['target_price']:
                raise ValueError(f'Duplicate ID or missing prediction for {key}')
            predictions[key] = record['target_price']
    return predictions


def reviewed_span(messages, location):
    if location is None:
        return 'NONE'
    if (not isinstance(location, list) or len(location) != 3 or
            not all(type(value) is int for value in location)):
        raise ValueError('Expected three integer offsets or null')
    index, start, end = location
    if not 0 <= index < len(messages):
        raise ValueError('Message index outside conversation')
    message = messages[index]
    if message['side'] or not 0 <= start < end <= len(message['text']):
        raise ValueError('Reviewed span must lie within a buyer message')
    price = message['text'][start:end]
    if price != price.strip():
        raise ValueError('Reviewed price has exterior whitespace')
    return price


def apply_review(rows, baseline, review):
    if len(rows) != len(baseline) or {row[0] for row in rows} != baseline.keys():
        raise ValueError('Baseline IDs differ from input IDs')
    used = set()
    results = []
    for row in rows:
        digest = fingerprint(row)
        if digest in review:
            results.append(reviewed_span(row[2], review[digest]))
            used.add(digest)
        else:
            results.append(baseline[row[0]])
    if used != review.keys():
        raise ValueError('Some reviews refer to another dataset revision')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Original test.csv')
    parser.add_argument('baseline', type=Path, help='CSV produced by solve.py')
    parser.add_argument('review', type=Path, help='JSON map of dialogue digests to buyer spans')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.input, args.baseline, args.review)}:
        parser.error('Choose an output path distinct from all inputs')
    rows = load_rows(args.input)
    baseline = read_predictions(args.baseline)
    reviews = json.loads(args.review.read_text(encoding='utf-8'))
    result = apply_review(rows, baseline, reviews)
    write_output(rows, result, args.output)
    changed = sum(p != baseline[row[0]] for row, p in zip(rows, result))
    print(f'{len(rows)} rows; {changed} revised predictions')


if __name__ == '__main__':
    main()
