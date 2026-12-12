"""Conservative postprocessing of price spans. No labels or dialogue IDs are used."""
import argparse
from pathlib import Path
import re

from apply_review import read_predictions
from solve import load_rows, write_output


def normalize(text):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', text)).lower().strip()


CONFIRMATION = re.compile(
    r'(?:это\s*|(?:а\s+)?цен[аы]\s*(?:верно указана?\s*)?)?'
    r'@(?:\s*(?:руб\.?|р\.?|₽|т\.?р\.?))?'
    r'(?:\s*(?:в месяц|за (?:день|час|сутки|месяц|оба|все|всё|пару|комплект|штуку)))?'
    r'(?:\s*или (?:каждый|за один|за одну|один|за штуку))?\s*[?!.]*'
)
OFFERS = re.compile(
    r'заб[еи]р|забра|куплю|готов|продад|сдадите|отда[дштй]|договорим|уступ'
    r'|предлагаю|могу предложить|бюджет|рассчитыва|согласен|возьму|брон[ьи]'
    r'|устраивает|максимум|сниму|по рукам|сделаете|давайте за'
)


def refine(messages, price):
    buyers = [m['text'] for m in messages if not m['side']]
    if price == 'NONE':
        # A conditional cash offer can follow a word with no intervening space.
        for s in buyers:
            match = re.search(r'\bесли.{0,32}(?:хорош(?:ий|ая|ее)|идеал(?:ьн\w*)?)\s*(\d{3,7})\s*[.!?]*$', s, re.I)
            if match and any('налич' in normalize(b) for b in buyers):
                return match[1]
        return price

    # Keep offsets in the original strings. Normalize only for matching context.
    pattern = re.compile(r'(?<!\d)' + re.escape(price) + r'(?!\d)')
    marked = [normalize(pattern.sub('@', s)) for s in buyers if pattern.search(s)]
    context = ' '.join(normalize(s) for s in buyers)
    if marked and all(re.search(
        r'@\s*(?:км\s*)?запас хода|запас хода\s*@\s*км|'
        r'(?:заплатить|дать|накинуть)\s+на\s*@\s*(?:больше|сверху)', s
    ) for s in marked):
        return 'NONE'

    if len(marked) == 1 and not OFFERS.search(context):
        line = re.sub(r'^(?:здравствуйте|добрый день|доброе утро|добрый вечер|приветствую)[,!. ]*', '', marked[0])
        if re.search(r'за @[, ]+(?:какой возраст|какой размер|они подойдут)', line):
            return 'NONE'
        if CONFIRMATION.fullmatch(line) and (
            'правильно понимаю' in context or 'верно указан' in context
            or re.search(r'за (?:оба|все|всё|пару) или', line)
            or (line.startswith('это ') and 'какая цена' in context)
        ):
            return 'NONE'

    # Final punctuation is usually outside these two abbreviations in train.
    if re.fullmatch(r'[\d.,\s]+(?:руб|тр)\.', price, re.I):
        return price[:-1]
    return price


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.input.resolve(), args.baseline.resolve()):
        parser.error('Choose an output path distinct from both inputs')
    rows = load_rows(args.input)
    predictions = read_predictions(args.baseline)
    if len(predictions) != len(rows) or predictions.keys() != {r[0] for r in rows}:
        parser.error('Input and prediction IDs must coincide and be unique')
    result = [refine(row[2], predictions[row[0]]) for row in rows]
    write_output(rows, result, args.output)
    print(sum(p != predictions[r[0]] for p, r in zip(result, rows)), 'changes')


if __name__ == '__main__':
    main()
