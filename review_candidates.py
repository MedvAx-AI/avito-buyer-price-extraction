"""Learn possible price spellings from labelled spans, then rank them by context."""
import re, json, math
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from solve import load_rows
from template_votes import learn, evidence
import argparse
from solve import JUNK,values

LEX=re.compile(r"\d+|[а-яёa-z]+|\s+|[^\w\s]|_",re.I)
def kind(s):
    if s.isdigit():return '#'
    if s.isspace():return '_'
    return s.lower().replace('ё','е')
def build_trie(train):
    root={}
    for _,_,_,label in train:
        if label=='NONE' or not label.strip():continue
        pos=root
        for match in LEX.finditer(label.strip()):
            pos=pos.setdefault(kind(match[0]),{})
        pos['']=True
    return root
def candidates(text,root):
    hidden=JUNK.sub(lambda m:' '*len(m[0]),text)
    tokens=list(LEX.finditer(hidden));ks=[kind(m[0]) for m in tokens]
    for i,k in enumerate(ks):
        node=root
        for j in range(i,min(i+21,len(ks))):
            node=node.get(ks[j])
            if node is None:break
            if '' in node:
                a,b=tokens[i].start(),tokens[j].end()
                yield a,b
def words(s):
    return re.findall(r'[а-яa-z]+|#|[!?%+-]',re.sub(r'\d+','#',JUNK.sub(' ',s.lower().replace('ё','е'))))
def featurize(s,span,prev,following,vertical,pos,total):
    a,b=span;v=s[a:b];l=words(s[:a]);r=words(s[b:]);left=l[::-1]
    result={}
    def add(k,things):
        for t in things:result[k+str(t)]=1
    form=re.sub(r'\d+','#',v.lower())
    add('format',[form,'currency'+str(bool(re.search(r'[а-я₽$k]',form,re.I)))])
    add('category',[vertical])
    add('shape',[re.sub(r'\d','9',v.lower()),str(len(v)),str(int(math.log10(max(1,values(v)))))])
    for name,piece in [('L',left),('R',r),('S',words(prev)[-20:]),('N',words(following)[:24])]:
        add(name+'stem',[t[:4] for t in piece[:18]])
        add(name+'pair',[x[:4]+'_'+y[:4] for x,y in zip(piece[:13],piece[1:14])])
        for i,t in enumerate(piece[:4]):
            add(name+'pos'+str(i),[t,t[:4]])
        if name in ('L','R'):
            phrase=' '.join(piece[:6])
            add(name+'char',[phrase[i:i+4] for i in range(len(phrase)-3)])
            add(name+'qty',[str(min(len(piece),8)),str(len(piece)==0)+vertical])
    add('edge',[s[max(0,a-1):a]+'@'+s[b:b+1],s[b:b+4].lower()])
    add('position',[min(pos,6),str(min(total-pos-1,6))+'end'])
    add('punc',[s[-1:]+'end'+vertical])
    return result
def records(rows,root):
    feats=[];meta=[];labels=[]
    for i,(_,v,ms,t) in enumerate(rows):
        for j,m in enumerate(ms):
            if m['side']:continue
            s=m['text'];prev=ms[j-1]['text'] if j else ''
            nxt=next((x['text'] for x in ms[j+1:j+5] if x['side']),'')
            for a,b in candidates(s,root):
                c=s[a:b]
                if not c.strip() or c!=c.strip():continue
                feats.append(featurize(s,(a,b),prev,nxt,v,j,len(ms)));meta.append((i,c))
                labels.append(c==t)
    return feats,meta,labels
def rank(train,rows):
    root=build_trie(train)
    fs,_,y=records(train,root)
    vec=DictVectorizer(dtype=np.float32);x=vec.fit_transform(fs);del fs
    keep=np.asarray(x.sum(axis=0)).ravel()>=2
    model=LogisticRegression(solver='liblinear',C=.3,max_iter=150,random_state=33)
    model.fit(x[:,keep],y);del x
    fs,meta,_=records(rows,root);xx=vec.transform(fs)[:,keep];del fs
    p=model.predict_proba(xx)[:,1]
    opts=[{} for _ in rows]
    for (i,c),z in zip(meta,p):opts[i][c]=max(opts[i].get(c,0),z)
    return [[r[0],sorted(o.items(),key=lambda x:-x[1])[:8]] for r,o in zip(rows,opts)]

def main():
    parser = argparse.ArgumentParser(description="Rank alternative buyer spans for manual review.")
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train = [row for path in args.train for row in load_rows(path)]
    rows = load_rows(args.input)
    votes = learn(train)
    with threadpool_limits(limits=3):
        ranked = rank(train, rows)
    with args.output.open("w", encoding="utf-8") as stream:
        for row, (chat_id, options) in zip(rows, ranked):
            matches = [list(match[:4]) for match in evidence(row, votes)]
            result = {"chat_id": chat_id, "candidates": options, "template_votes": matches}
            stream.write(json.dumps(result, ensure_ascii=False) + chr(10))


if __name__ == "__main__":
    main()
