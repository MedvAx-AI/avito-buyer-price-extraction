"""Shortlist low-confidence numeric offers and measure the cost of filtering them."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def confidence(messages, price, candidates):
    # A number can occur several times. One unambiguous offer suffices.
    values = []
    for i, start, end, prob_lr, prob_et in candidates:
        if not 0 <= i < len(messages):
            raise ValueError('Message index outside conversation')
        msg = messages[i]
        if msg['side'] or not 0 <= start < end <= len(msg['text']):
            raise ValueError('Audit window must lie within a buyer message')
        numeric_piece = msg['text'][start:end]
        if numeric_piece not in price:
            continue
        left = max(0, end-len(price))
        if price in msg['text'][left:start+len(price)]:
            values.append((prob_lr+prob_et)/2)
    return max(values, default=None)


def shortlist(rows, pred, estimates, cutoff=.30, vertical='Services'):
    ids = {r[0] for r in rows}
    if len(ids) != len(rows) or ids != pred.keys() or ids != estimates.keys():
        raise ValueError('IDs must be unique and identical across files')
    found = []
    for key, v, messages, _ in rows:
        if v != vertical or pred[key] == 'NONE':
            continue
        value = confidence(messages, pred[key], estimates[key])
        if value is not None and value < cutoff:
            found.append((key,value))
    return sorted(found,key=lambda r:r[1])


def main():
    from apply_review import read_predictions
    from solve import load_rows
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('predictions',type=Path)
    parser.add_argument('scores',type=Path)
    parser.add_argument('--vertical',default='Services')
    parser.add_argument('--cutoff',type=float,default=.30)
    parser.add_argument('--audit',type=Path,required=True)
    args = parser.parse_args()
    if args.audit.resolve() in {p.resolve() for p in (args.input,args.predictions,args.scores)}:
        parser.error('Choose an output path distinct from all inputs')
    rows = load_rows(args.input)
    pred = read_predictions(args.predictions)
    estimates = {}
    with args.scores.open(encoding='utf-8') as stream:
        for record in map(json.loads,stream):
            key = record['chat_id']
            if key in estimates:
                raise ValueError('Duplicate intent score')
            estimates[key] = record['scores']
    audit = shortlist(rows,pred,estimates,args.cutoff,args.vertical)
    with args.audit.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chat_id','price','intent_score'])
        writer.writerows((k,pred[k],round(p,6)) for k,p in audit)
    print(len(audit),'cases to read')
    if rows and all(r[3] is not None for r in rows):
        gold = {r[0]:r[3] for r in rows}
        print(Counter('no price' if gold[k]=='NONE' else 'exact' if pred[k]==gold[k]
                      else 'different price' for k,_ in audit))


if __name__ == '__main__':
    main()
