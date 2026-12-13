"""Merge complete prediction files by vertical and export a disagreement audit."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from apply_review import read_predictions
from solve import load_rows, write_output


def merge(rows, primary, alternative, use_alternative):
    ids = {row[0] for row in rows}
    categories = {row[1] for row in rows}
    if not set(use_alternative) <= categories:
        raise ValueError('Unknown category')
    if len(ids) != len(rows) or primary.keys() != ids or alternative.keys() != ids:
        raise ValueError('All three files must have the same unique IDs')
    output, audit = [], []
    for key, vertical, messages, _ in rows:
        first, second = primary[key], alternative[key]
        for price in {first, second}:
            if price != 'NONE' and (not price or price.strip() != price or not any(
                m['side'] is False and price in m['text'] for m in messages
            )):
                raise ValueError('Every proposed span must come from the buyer')
        take_second = vertical in use_alternative
        output.append(second if take_second else first)
        if first != second:
            audit.append([key, vertical, first, second, int(take_second)])
    return output, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('primary', type=Path)
    parser.add_argument('alternative', type=Path)
    parser.add_argument('--use-alternative', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    paths = [args.input, args.primary, args.alternative, args.output, args.audit]
    if len({p.resolve() for p in paths}) < len(paths):
        parser.error('Choose distinct paths for all input and output files')
    rows = load_rows(args.input)
    result, audit = merge(rows, read_predictions(args.primary),
                          read_predictions(args.alternative), args.use_alternative)
    write_output(rows, result, args.output)
    with args.audit.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chat_id', 'vertical', 'first', 'second', 'use_alternative'])
        writer.writerows(audit)
    print('Disagreements:', dict(Counter(r[1] for r in audit)))


if __name__ == '__main__':
    main()
