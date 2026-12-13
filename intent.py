"""Independent audit of buyer intent, using the conversation around each number."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

NUM = re.compile(r'\d+(?:(?:[.,]\d+)|(?:[ \xa0]\d{3}(?!\d)))*')
MONEY = re.compile(r'\s*(?:тр|тыщ\w*|т\.?р\.?|р|руб\w*|к|тыс\w*|млн|миллион\w*|лям\w*|мл)\b|\s*[₽$]')
MASK = re.compile(r'<[^>]+>|https?://\S+|\\u[0-9a-f]{4}', re.I)
PATTERNS = [
    r'готов|предл[оа]гаю|возьм|давай|соглас|предложить|даю|могу дать|предлагаем',
    r'заб[еи]р|забра|куп[ли]|выкуп|покуп|приобр|сниму|снять|арендов|заказа',
    r'бюджет|рас+чит|в пределах|на рук|потян|хотел|улож|предел|потолок|максим|миним|рас+мат',
    r'договор|обсуд|рас+мотр|уступ|торг|обговор|скин|сниз|запла|устро|отдад|продад|сдадите',
    r'не могу|нет\b|не инт|маловато|не готов|не полу|мало\b|не смо|дешев|не уст|низк|не отд|не прод|откаж|не хоч|не выйд|слишком|не буд',
    r'залог|первый взнос|рассроч|обмен|доплат|первонач|доставк|кредит|комисси|остат',
    r'дорог|подума|спасибо|уже не|понимаю|верно|правильн|понял|подуман|думал|устраив',
    r'сколько|почем|сумм|стоимо|цена|оцен|ценник|стоит|прайс|какой|посчит|расчет|входит|стоят',
    r'по цене|за сколько|сколько хот|за какую|сумму|ваш бюджет|стоимост[ьи] хот|какую цен|на что рас|продать|ваша цена|сколько дад',
    r'продаю|предлагали|предложили|предложил|делала|делали|давали|сказали|давали|раньше|нашел|нашла|нашли|продам|у других|в другом|продал|выставляли',
    r'напиш|рас+мотр|надума|приед|налич|если что|подъед|интерес|отда[лмшт]|нал\b|сегодня|срочн',
    r'могу|можно|можете|сможем|сможете|возмож|давайте|взять|сдела|нужно|завтра',
    r'площад|метр|час|скажи|размер|литр|лет\b|дата|кило|года|фото|цвет|вес|сколько|в наличии|высот|количест|оплат',
    r'здравств|привет|добры|салам|салям',
    r'тыс|[₽$]|\bруб|\bцен[еу]|скидк|\d\s*[ткр]\b|миллион|млн|денег|кра[йя]|окончат',
    r'забирай|хорошо|соглас|договорил|когда|приезжа|подход|брони|устро|оставьте|адрес|пишите',
]
CUES = [re.compile(p) for p in PATTERNS]


def features(vertical, messages):
    texts = [MASK.sub(lambda m: ' ' * len(m[0]), x['text'].lower().replace('ё','е')) for x in messages]
    sides = [x['side'] for x in messages]
    nums = [list(NUM.finditer(s)) for s in texts]
    buyers = [j for j in range(len(texts)) if not sides[j] and texts[j].strip()]
    sellers = [j for j in range(len(texts)) if sides[j] and texts[j].strip()]
    for i in buyers:
        if not nums[i]:
            continue
        earlier = [t for t in sellers if t < i]
        later = [t for t in sellers if t > i]
        previous = ' '.join(texts[t] for t in earlier[-2:])[-190:]
        following = ' '.join(texts[t] for t in later[:2])[:190]
        before = ' '.join(texts[t] for t in buyers if t < i)[-160:]
        after = ' '.join(texts[t] for t in buyers if t > i)[:160]
        s = texts[i]
        for z in nums[i]:
            a,b = z.span()
            dig = re.sub(r'\D', '', z[0])
            if len(dig) > 10:
                continue
            unit = MONEY.match(s,b)
            left,right = s[:a].strip()[-95:], s[unit.end() if unit else b:].strip()[:95]
            spans = (left, right, previous, following, before, after)
            f = {'vertical='+vertical:1}
            for j,part in enumerate(spans):
                for p,pat in enumerate(CUES):
                    if pat.search(part):
                        f[f'{j}:cue{p}'] = 1
                words = re.findall(r'[а-яa-z]+|\d+|[?!%₽]',part)
                if j in (0,2,4):
                    words.reverse()
                stem = ['#' if x.isdigit() else x[:5] for x in words[:14]]
                for w in set(stem):
                    f[f'{j}:word={w}']=1
                for k,w in enumerate(stem[:3]):
                    f[f'{j}:{k}:{w}']=1
                f[f'{j}:size{len(words).bit_length()}']=1
                f[f'{j}:digit{len(NUM.findall(part))}']=1
            shape = [
                min(8,len(dig)), min(4,len(dig)-len(dig.rstrip('0'))), int(bool(unit)),
                len(nums[i]), len(texts).bit_length(), i.bit_length(), (len(texts)-i).bit_length(),
                len(buyers).bit_length(), sum(len(nums[t]) for t in buyers).bit_length(),
                int(bool(re.search(r'\bза$',left))), int(bool(re.search(r'\b(?:до|по|на)$',left))),
                int(re.match(r'(?:м[²2]|см|шт|месяц|года?|мин|км|час|проц|кг)\b',right) is not None),
                int(s[a-1:a].isalpha()), int(s[b:b+1].isalpha()),
                int(dig in NUM.findall(previous)), int(dig in NUM.findall(following)),
                int(s.count('?')>0), int(i==buyers[0]), int(i==buyers[-1]),
                int(bool(earlier)), int(bool(later)), int(len(left)<3 and len(right)<3),
                int(dig.endswith('5')), int(1900<int(dig)<2035),
            ]
            for k,val in enumerate(shape):
                f[f's{k}={val}']=1
            yield i,a,b,f


def score_intent(train, rows):
    train_features, y, owners, others = [], [], [], []
    for _,v,ms,gold in train:
        for i,a,b,f in features(v,ms):
            raw = ms[i]['text']
            if gold != 'NONE' and not any(m.start() <= a and b <= m.end() for m in re.finditer(re.escape(gold),raw)):
                continue
            train_features.append(f)
            y.append(int(gold != 'NONE'))
    for idx,(_,v,ms,_) in enumerate(rows):
        for i,a,b,f in features(v,ms):
            owners.append((idx,i,a,b))
            others.append(f)
    vec = DictVectorizer(dtype=np.float32)
    x = vec.fit_transform(train_features)
    xx = vec.transform(others)
    del train_features,others
    freq = np.asarray(x.sum(axis=0)).ravel()
    mask = freq>=4
    linear = LogisticRegression(C=.12,solver='liblinear',max_iter=250,random_state=8)
    p = linear.fit(x[:,mask],y).predict_proba(xx[:,mask])[:,1]
    dense = freq>=max(70,len(y)*.006)
    forest = ExtraTreesClassifier(n_estimators=140,max_features=.12,min_samples_leaf=3,
                                  random_state=8,n_jobs=2)
    forest.fit(x[:,dense].toarray(),y)
    q = forest.predict_proba(xx[:,dense].toarray())[:,1]
    results = defaultdict(list)
    for (idx,i,a,b),u,v in zip(owners,p,q):
        results[idx].append((i,a,b,round(float(u),5),round(float(v),5)))
    return [results[j] for j in range(len(rows))]


def main():
    from solve import load_rows
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,nargs='+',required=True)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in [args.input,*args.train]}:
        parser.error('Output must differ from inputs')
    rows = load_rows(args.input)
    train = [r for f in args.train for r in load_rows(f)]
    with threadpool_limits(limits=2):
        result = score_intent(train,rows)
    with args.output.open('w',encoding='utf-8') as stream:
        for row,entries in zip(rows,result):
            stream.write(json.dumps({'chat_id':row[0],'scores':entries})+'\n')


if __name__ == '__main__':
    main()
