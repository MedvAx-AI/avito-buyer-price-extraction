"""Store reviewed decisions as buyer-message offsets for apply_review.py."""
import argparse
import json
from pathlib import Path
import re

from apply_review import apply_review, fingerprint, read_predictions, reviewed_span
from solve import load_rows


def locate(messages, price):
    """Prefer a full number over the same digits embedded in a longer number."""
    if price == 'NONE':
        return None
    if not price or price.strip() != price:
        raise ValueError('Expected a nonempty price with no outer whitespace')
    fallback = None
    for i, message in enumerate(messages):
        if message['side']:
            continue
        text = message['text']
        for match in re.finditer(re.escape(price), text):
            start, end = match.span()
            location = [i, start, end]
            if fallback is None:
                fallback = location
            if (start and text[start - 1].isdigit() and price[0].isdigit()
                    or text[end:end + 1].isdigit() and price[-1].isdigit()):
                continue
            return location
    if fallback is None:
        raise ValueError('Price does not occur in a buyer message')
    return fallback


def freeze(rows, checked, baselines, previous):
    ids = {row[0] for row in rows}
    if not baselines or len(ids) != len(rows) or any(set(p) != ids for p in [checked, *baselines]):
        raise ValueError('Expected complete files with unique, identical ID sets')
    mapping = {}
    seen = set()
    for row in rows:
        key, _, messages, _ = row
        price = checked[key]
        digest = fingerprint(row)
        seen.add(digest)
        location = locate(messages, price)
        if digest in previous:
            prior_location = previous[digest]
            if reviewed_span(messages, prior_location) == price:
                location = prior_location
        elif all(base[key] == price for base in baselines):
            continue
        mapping[digest] = location
    if previous.keys() - seen:
        raise ValueError('Previous review belongs to a different dataset')
    expected = [checked[r[0]] for r in rows]
    for base in baselines:
        if apply_review(rows, base, mapping) != expected:
            raise ValueError('Conflicting decisions for identical dialogues')
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Original test.csv')
    parser.add_argument('checked', type=Path, help='CSV after review')
    parser.add_argument('--base', action='append', type=Path, required=True,
                        help='Baseline CSV. Repeat for multiple environments.')
    parser.add_argument('--previous', type=Path, help='Previous review JSON, if available')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sources = [args.input, args.checked, args.previous, *args.base]
    if args.output.resolve() in {p.resolve() for p in sources if p}:
        parser.error('Choose an output path distinct from all inputs')
    previous = json.loads(args.previous.read_text(encoding='utf-8')) if args.previous else {}
    result = freeze(load_rows(args.input), read_predictions(args.checked),
                    [read_predictions(p) for p in args.base], previous)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(len(result), 'review entries verified')


if __name__ == '__main__':
    main()
