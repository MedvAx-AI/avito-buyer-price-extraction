"""Find recurring buyer messages and transfer annotated price boundaries."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

TOKEN = re.compile(r'\d+|[^\W\d_]+|[₽$€.,-]', re.UNICODE)
GREET = re.compile(r'^(?:(?:здравствуйте|здравствуй|здраствуйте|добр(?:ый|ое|ого)\s+(?:день|вечер|утро|времени суток)|привет(?:ствую)?|добрый)\b[\s.,!?]*)+',re.I)
MONEY = re.compile(r'\d|руб|тыс|лям|сот|миллион|полтор|пятихат', re.I)

def view(text):
    start=GREET.match(text.strip())
    offset=len(text)-len(text.lstrip())+(start.end() if start else 0)
    tokens=list(TOKEN.finditer(text,offset))
    # Preserve separators inside amounts. Ignore sentence-level punctuation.
    tokens=[m for i,m in enumerate(tokens) if m[0] not in '.,-' or
            (0<i<len(tokens)-1 and tokens[i-1][0].isdigit() and tokens[i+1][0].isdigit())]
    key=tuple('#' if m[0].isdigit() else m[0].casefold().replace('ё','е') for m in tokens)
    if not any(t.isalpha() and len(t)>1 for t in key) or len(key)>100:
        return (),[]
    return key,tokens

def learn(rows):
    votes=defaultdict(Counter)
    for _,v,ms,gold in rows:
        seen=set()
        for m in ms:
            s=m['text']
            if m['side'] or not MONEY.search(s):continue
            key,ts=view(s)
            if not key:continue
            answer=None
            if gold!='NONE':
                hits=[(i,j) for i,a in enumerate(ts) if s.startswith(gold,a.start())
                      for j,b in enumerate(ts[i:i+15],i) if a.start()+len(gold)==b.end()]
                if len(hits)!=1:continue
                answer=hits[0]
            if (key,answer) in seen:continue
            seen.add((key,answer))
            votes[v,key][answer]+=1
    return votes

def evidence(row,votes):
    _,v,ms,_=row
    result=[]
    for m in ms:
        if m['side'] or not MONEY.search(m['text']):continue
        s=m['text'];key,ts=view(s);hist=votes.get((v,key))
        if not hist:continue
        span,count=hist.most_common(1)[0]
        val=s[ts[span[0]].start():ts[span[1]].end()] if span is not None else 'NONE'
        result.append((val,count,sum(hist.values()),len(key),s))
    return result

def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        return [(r['chat_id'],r['vertical'],json.loads(r['payload']),r.get('target','NONE')) for r in csv.DictReader(f)]

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,nargs='+',required=True)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    votes=learn([r for path in args.train for r in read(path)])
    with args.output.open('w',encoding='utf8') as f:
        for row in read(args.input):
            record={'chat_id':row[0],'votes':[v[:4] for v in evidence(row,votes)]}
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
