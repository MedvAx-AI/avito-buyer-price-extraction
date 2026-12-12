"""Audit previously extracted spans for non-price uses and quoted amounts."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path


def normalize(s):
    return ' '.join(re.sub(r'<[^>]+>', ' ', s).lower().split())


def classify(vertical, messages, price):
    """Return a review reason or an empty string. Preserve independent offers."""
    if price == 'NONE':
        return ''
    match = re.compile(r'(?<!\d)' + re.escape(price) + r'(?!\d)')
    buyer = [m['text'] for m in messages if not m['side']]
    lines = [normalize(match.sub('§', s)) for s in buyer if match.search(s)]
    if not lines:
        return ''
    count = re.fullmatch(r'\d{1,2}|один|два|три|четыре|пять|шесть|семь|восемь|девять|десять', price, re.I)
    if count and all(re.search(r'§\s*(?:месяц|недел|дн[ея]|суток|год[ау]?\b)', line) for line in lines):
        return 'duration'
    if len(lines) == 1 and re.search(r'нов(?:ая|ый|ое) за § есть предложени|обычно максимум §', lines[0]):
        return 'market_comparison'
    if any(re.search(
        r'предлагаю|могу предложить|бюджет|рассчитыва|возьму|готов[аы]? (?:купить|заплатить|взять)'
        r'|заберу|договорим|уступите|куплю|отдадите|продадите|сдадите|соглас[еа]н|устраивает', line
    ) for line in lines):
        return ''
    context = ' '.join(normalize(s) for s in buyer)
    if len(lines) == 1:
        s = lines[0]
        if re.search(r'(?:модель за § на|§ за штуку\s*\?|§ у вас\s*\?|от § до\s*\?|получается за § арендовать|в наличии по §\s*\?)', s):
            return 'scope'
        if re.search(r'подумал[аи]?,? (?:что )?это вс[её] за §', s):
            return 'assumed_price'
        if vertical == 'Transport' and re.search(r'я вам продал[а]? бы', s):
            return 'opposite_side'
        if vertical == 'Services':
            if re.search(r'(?:цена|стоимость)\s*§\s*\?|итого.{0,18}§|это § верно', s):
                return 'estimate'
            if re.search(r'я делал[аи]? за §|раньше платил[аи]? §|обычно стоит §', s):
                return 'past_price'
            if 'бюджет меньше' in context and 'за §' in s:
                return 'over_budget'
            if re.search(r'(?:мне|нам).{0,26}(?:выставляли|предл[ао]\w+|озвучили).{0,9}§|§.{0,20}предл[ао](?:жил|гал)\w*', s):
                return 'other_quote'
    return ''


# Quoted prices and past spending may be negotiation anchors. Inspect them separately.
AUTO = {'duration', 'scope', 'assumed_price'}


def main():
    from apply_review import read_predictions
    from solve import load_rows, write_output, score
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in vars(args).values()}) != 4:
        parser.error('All paths must be different')
    rows = load_rows(args.input)
    pred = read_predictions(args.predictions)
    if len(rows) != len(pred) or pred.keys() != {r[0] for r in rows}:
        parser.error('IDs must be unique and match the input')
    after, counts = [], Counter()
    with args.audit.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chat_id', 'vertical', 'reason', 'automatic'])
        for key, vertical, messages, _ in rows:
            reason = classify(vertical, messages, pred[key])
            if reason:
                writer.writerow([key, vertical, reason, int(reason in AUTO)])
                counts[reason] += 1
            after.append('NONE' if reason in AUTO else pred[key])
    write_output(rows, after, args.output)
    print(dict(counts))
    if rows and all(r[3] is not None for r in rows):
        print('before', score(rows, [pred[r[0]] for r in rows]))
        print('after', score(rows, after))


if __name__ == '__main__':
    main()
