"""Extract buyer offers. Python 3.11+, numpy, scipy, scikit-learn.
Usage: python solve.py PATH_TO_CSV_DIRECTORY [--output answer.csv]
"""
import argparse
from functools import lru_cache
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
NUM_WORDS = r'од(?:ин|на|ну)|дв(?:а|е|ух)|тр[ииеё]х?|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|пятьсят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|полтор[аы]|полтинник|десятку|сотк[ауи]|пят[её]рку|сотен|сотни|единичку|полмиллиона'
MAG = r'тысяч(?:ами|ам|ей|и|а|у)?|тыщ(?:и|а|у)?|миллион(?:ов|а|ы)?|милион(?:а|ов)?|мильон|лям(?:ов|он|а)?|лимон(?:а)?'
CURRENCY = r'руб(?:лей|ля|ль)?|р|₽|€|\$|доллар(?:ов|а)?|рэ'
SHORT = r'т[.]?\s*р[.]?|тыс[.]?|млн[.]?|мил[.]?|мл|тыр|кк|[ткkmм]'
UNIT = rf'(?:(?:{MAG}|{SHORT})(?:[ \xa0]*[.]?[ \xa0]*(?:{CURRENCY}))?|(?:{CURRENCY}))(?![а-яa-zё])'
NUM = r'\d+(?:[.,’' + "'" + r']\d+|[ \u00a0\u202f]\d{3}(?!\d))*'
WNUM = rf'(?:{NUM_WORDS}|{MAG})'
STEM = re.compile(rf'{NUM}|(?<!\w){WNUM}(?!\w)', re.I)
TAIL = re.compile(rf'[ \t\u00a0\u202f]*(?:{UNIT})', re.I)
EXTRA = re.compile(rf'(?:[ \xa0]+(?:{WNUM})(?!\w)|[ \xa0]+\d+|[ \xa0]+(?:{CURRENCY})(?!\w))', re.I)
JUNK = re.compile(r'<[^<>]*>|\\u[0-9a-fA-F]{4}|https?://\S+')
WORDS = re.compile(r'[а-яa-zё]+|\d+|[?!%₽:+\-.,/]', re.I)
POS = r'заб[еи]р|возьм|б[её]ру|куп(?:ил|лю|ить|им)|бюджет|рассчит|расчит|рассматрив|предл[оа]ж|устроит|уступ|отда(?:шь|те|дите|дут)|отдад|продад|продат|договорим|готов|соглас|предлага|налич|потолок|максимум|потян|улож|торг|дорог|плачу|дам\b|интересно|реальн|сойдет|скин'
NEG = r'обмен|доплат|скидк|доставк|первонач|артикул|километр|пробег|размер|объ[её]м|год[ау]?\b|лет\b|метр|квадрат|кредит|ипотек|процент|скинуть|сброс|час|вариант|соток|ремонт|стоит|поч[её]м|сколько'
TOKEN = re.compile(r'[а-яёa-z]+|\d+|[^\w\s]', re.I)


def load_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [(r['chat_id'], r['vertical'], json.loads(r['payload']), r.get('target')) for r in csv.DictReader(f)]


def spans(s):
    """Map candidate character offsets to the end of the longest matching price."""
    hidden = JUNK.sub(lambda m: ' '*len(m[0]), s)
    found = {}
    for match in STEM.finditer(hidden):
        start, end = match.span()
        opts = {end}
        numeric = match[0][0].isdigit()
        unit = TAIL.match(hidden, end)
        if unit and not re.search(r'\d\s*м\s*²', hidden[start:unit.end()+1], re.I) and unit[0].strip():
            opts.add(unit.end())
            if unit[0].endswith('.'):
                opts.add(unit.end()-1)
        if not numeric or (unit and re.fullmatch(r'\s*(?:'+MAG+r'|млн[.]?|мил|м)\s*', unit[0], re.I)):
            p = unit.end() if unit else end
            for _ in range(5):
                nxt = EXTRA.match(hidden, p)
                if not nxt:
                    break
                p = nxt.end()
                opts.add(p)
                subunit = TAIL.match(hidden, p)
                if subunit:
                    opts.add(subunit.end())
        for stop in tuple(opts):
            tail = re.match(
                r'(?:\s*/\s*(?:мес(?:яц)?|час|кг)|[ \xa0]+в[ \xa0]+месяц|[ \xa0]*\+[ \xa0]*(?:ку|коммуналка|счетчики))(?!\w)', hidden[stop:], re.I)
            if tail:
                opts.add(stop+tail.end())
            if re.search(r'(?:руб|тыс|млн)$', hidden[start:stop], re.I) and hidden[stop:stop+1] == '.':
                opts.add(stop+1)
        if numeric and end-start > 1 and not match[0].isdigit():
            # A dot or space may separate adjacent non-price numbers.
            opts.add(start+len(re.match(r'\d+', match[0])[0]))
        for stop in opts:
            found[start, stop] = max(opts)
    return found


# Pairs of lexical and syntactic cues. Distance and side matter in phrases such
# as "за 12 заберу" and "скидка 12, за 100 заберу".
LEFT = [
    r'\bза\s*$', r'\bдо\s*$', r'\bпо\s*$', r'\bот\s*$',
    r'\b(?:в|на|к)\s*$', r'(?:готов\w*|могу|можем)\s+(?:дать|предложить|купить|заплатить|платить|на|за)\s*$',
    r'предл[оа]ж\w*\s*(?:вам|за)?\s*$', r'предлага\w*\s*(?:вам|за)?\s*$',
    r'(?:бюджет|потолок|максимум|предел|располага\w*|рассчитыва\w*|расчитыва\w*|рассчит\w*|расчит\w*)[^.!?\d]{0,40}$',
    r'(?:меня|нас|собой|руках|наличными)\s*(?:есть|только|всего|максимум)?\s*$',
    r'(?:давайте|давай|даю|дам|даём|даем|возьму|заберу|куплю|беру|соглас\w*)\s*(?:за|по|хотя бы|на)?\s*$',
    r'(?:можно|возможно|сможете|можете|отдадите|уступите|продадите)\s*(?:ли\s*)?(?:за|до|по)?\s*$',
    r'(?:наш[её]л|продали|покупал\w*|купил\w*|обошл\w*|брал\w*|стоит|выставл\w*)\s*(?:за|по|от)?\s*$',
    r'(?:скидк\w*|доплат\w*|аванс\w*|задат\w*|залог\w*|взнос\w*|скин\w*|сбро\w*)[^,.!?\d]{0,22}$',
    r'(?:доставк\w*|дорог\w*|проезд\w*|ремонт\w*)\s*(?:еще|за|в|выйдет|стоит|будет)?\s*$',
    r'(?:в район[еa]|в предел\w*|около|примерно|ближе к|впиш\w* в|улож\w* в|хотел\w* бы|кра[йя]\w*|сумм\w*|цену вижу в)\s*$',
    r'\d\s*[-–—]\s*$', r'\bс\s*$', r'\b(?:вместо|выше|ниже|меньше|дороже|больше)\s*$',
]
RIGHT = [
    r'^\s*[?]', r'^\s*$', r'^\s*(?:заб[еи]р|возьм|б[её]ру|куп|да[мю]|даете|рассмотр|расматри|договор|договорим|уступ|устро|отда|отдо|прода|доставите|сдела|поедет|пойд|реально|можно|можете|сможете|никак|ни как)',
    r'^\s*(?:[.,:!?]\s*)?(?:готов|сегодня|сразу|сейчас|приед|подъед|приех|приеду|налич|на рук|в налич|на карт|на месте|завтра|без торга|самовывоз)',
    r'^\s*(?:это\s*)?(?:максимум|потолок|край|предел|бюджет|есть|устроит|норм|потян|предлож|интересн|подойдет|могу|соглас|оплачу|договор)',
    r'^\s*(?:это\s*)?(?:много|дорог|не готов|не потян|не осил|не выйдет|нету|не хват|нет)',
    r'^\s*(?:г(?:од|[. ])|лет\b|дня|дней|час|месяц|метр|сотк|соток|кв\b|км|мм|см|штук|шт\b|кил|человек|комнат|спальн|л[.]?с\b|гб|gb|л\b|куб|объ[её]м|размер|процент|минут|%)',
    r'^\s*(?:скидк|доплат|перв\w* взнос|залог|сброс|скин|уступите от)',
    r'^\s*(?:за|в|на|с|без|нал|плюс|\+|/)', r'^\s*[-–—]\s*\d', r'^\s*[,.!]\s*\S',
]
LEFT = [re.compile(p, re.I) for p in LEFT]
RIGHT = [re.compile(p, re.I) for p in RIGHT]


def normalized(s):
    return re.sub(r'\d+', ' NUM ', JUNK.sub(' ', s).lower().replace('ё', 'е'))


@lru_cache(maxsize=40000)
def values(s):
    n = re.search(NUM, s)
    if not n:
        return 0
    num = re.sub(r"[ '’\u202f\u00a0]", '', n[0]).replace(',', '.')
    bits = num.split('.')
    if len(bits) > 2 or (len(bits) == 2 and len(bits[1]) == 3):
        num = ''.join(bits)
    try:
        v = float(num)
    except (ValueError, OverflowError):
        return 0
    suffix = s[n.end():].lower().strip()
    if re.match(r'м|лям|лимон|кк', suffix):
        v *= 1e6
    elif re.match(r'т|[kк]', suffix):
        v *= 1e3
    return min(v, 1e15)


def features(row):
    """Yield the raw span, lexical indicators and numerical context per candidate."""
    cid, vertical, msgs, _ = row
    texts = [str(m['text']) for m in msgs]
    strings = [normalized(s) for s in texts]
    buyers = [not m['side'] for m in msgs]
    found = [spans(s) if b else {} for s, b in zip(texts, buyers)]
    anchors = sum(len({a for a, e in f}) for f in found)
    for i, sp in enumerate(found):
        if not sp:
            continue
        s = texts[i]
        prev = strings[i-1] if i else ''
        after = strings[i+1] if i+1 < len(msgs) else ''
        seller_next = next((strings[j] for j in range(i+1, min(i+5, len(msgs))) if not buyers[j]), '')
        for (a, e), longest in sorted(sp.items()):
            cand = s[a:e]
            l = normalized(s[:a])
            r = normalized(s[e:])
            lt = WORDS.findall(l)[-14:]
            rt = WORDS.findall(r)[:14]
            msg = (l+' OFFER '+r).lower()
            shape = re.sub(r'\d+', '#', cand.lower())
            val = values(cand)
            flags = {}

            def group(k, seq):
                for v in set(seq):
                    flags[k+'='+str(v)] = 1

            def context(k, seq):
                group(k, seq)
                group(k+'2', (' '.join(t) for t in zip(seq, seq[1:])))
                group(k+'stem', (w[:4] for w in seq if len(w) >= 4))
            context('l', lt)
            context('r', rt)
            context('next', WORDS.findall(seller_next)[:22])
            context('prev', WORDS.findall(prev)[-16:])
            group('dialogue', [m[0][:7] for st in strings[max(0, i-2):i+3]
                  for m in re.finditer(POS+'|'+NEG, st)])
            for tag, seq in [('L', lt[::-1]), ('R', rt)]:
                for j, w in enumerate(seq[:4]):
                    group(tag+str(j), [w, w[:4]])
                group(tag+'prefix', [' '.join(seq[:k]) for k in (1, 2, 3)])
                for w in seq[:6]:
                    if len(w) > 3:
                        group(tag+'gram', [w[j:j+3] for j in range(len(w)-2)])
            rawleft = s[:a].lower().replace('ё', 'е')
            rawright = s[e:].lower().replace('ё', 'е')
            cues = [bool(p.search(rawleft[-90:])) for p in LEFT] + \
                [bool(p.search(rawright[:85])) for p in RIGHT]
            money = bool(re.search(r'[₽а-я]', cand, re.I))
            for j, on in enumerate(cues):
                if on:
                    group('cue', [str(j), str(j)+vertical, str(j)+str(money)])
            near = s[max(0, a-1):a]+'@'+s[e:e+1]
            group('shape', [shape])
            group('extension', [re.sub(r'\d+', '#', s[e:longest].lower())])
            group('beside', [near.lower(), s[e:e+4].lower(), s[max(0, a-4):a].lower()])
            group('vertical', [vertical])
            large = int(np.log10(max(1, val)))
            digits = re.sub(r'\D', '', cand)
            cats = [large, len(digits), min(5, len(digits)-len(digits.rstrip('0'))), int(cand.isdigit()),
                    int(bool(re.search(r'[₽$а-яa-z]', cand, re.I))), int(e == longest), int(not digits)]
            for j, c in enumerate(cats):
                group('cat'+str(j), [c, vertical+str(c)])
            feature_texts = [l[-65:], r[:65], msg, prev[-100:], seller_next[:120]]
            sig = []
            for j, st in enumerate(feature_texts):
                matches = [m[0][:6] for m in re.finditer(POS+'|'+NEG, st)]
                group('sem'+str(j), matches)
                sig.extend([len(re.findall(POS, st)), len(re.findall(NEG, st))])
            structs = [*cats, np.log1p(val), len(cand), len(s), len(s[:a].strip()), len(s[e:].strip()),
                       len(msgs), i, len(msgs)-i -
                       1, anchors, len(sp), s.count('?'), int(s[a-1:a].isalpha()), int(s[e:e+1].isalpha()),
                       int(bool(re.search(r'\d\s*[-–—]\s*$', s[:a]))
                           ), int(bool(re.match(r'\s*[-–—]\s*\d', s[e:]))),
                       int(bool(re.search(r'за\s*$', l))), int(bool(re.search(r'до\s*$', l))),
                       int(bool(re.search(r'на\s*$', l))
                           ), int(bool(re.match(r'\s*(?:км|шт|метр|см|мм|год|лет|дн|час|соток|%|м2|кв|гб)', r))),
                       int(bool(re.search(r'нет|мало|не[ т]|увы|низк|дешев|маловато', seller_next))), int(cand in (
                           texts[i+1] if i+1 < len(texts) else '')), int(any(cand in x for j, x in enumerate(texts) if j != i and buyers[j])),
                       int(vertical == 'Goods'), int(vertical == 'Services'), int(vertical == 'Transport'), *sig]
            for j, v in enumerate(structs[8:]):
                group('bin'+str(j), [int(np.log2(1+max(0, v)))])
            structs.extend(map(int, cues))
            yield cand, flags, structs


def collect(rows):
    desc = []
    sparse = []
    dense = []
    y = []
    groups = []
    for idx, row in enumerate(rows):
        for cand, flags, nums in features(row):
            desc.append((idx, cand))
            sparse.append(flags)
            dense.append(nums)
            y.append(cand == row[3])
            groups.append(idx)
    return desc, sparse, np.asarray(dense, dtype=np.float32), np.array(y), np.array(groups)


def score(rows, guesses):
    result = {}
    for v in VERTICALS:
        pairs = [(r[-1], p) for r, p in zip(rows, guesses, strict=True) if r[1] == v]
        c = sum(t == p and t != 'NONE' for t, p in pairs)
        den = sum(int(t != 'NONE')+int(p != 'NONE') for t, p in pairs)
        result[v] = 2*c/max(den, 1)
    result['macro'] = sum(result.values()) / len(result)
    return {name: round(value, 5) for name, value in result.items()}


def choose(rows, desc, probs, cut):
    opts = [{} for _ in rows]
    for (idx, c), p in zip(desc, probs):
        c = c.strip()
        opts[idx][c] = max(opts[idx].get(c, 0), p)
    return [max(o, key=o.get) if o and max(o.values()) >= cut else 'NONE' for o in opts], opts


CUTOFF = {'Goods': .43, 'Transport': .43, 'Realty': .43, 'Services': .16}
BUDGET = re.compile(
    r'(?:\bмаксимум|\bбюджет(?:ом)?|\b(?:я|мы) рассчитыва[юе]\w*|'
    r'у (?:меня|нас) (?:максимум|потолок)|(?:могу|можем) предложить|'
    r'максимум(?: что)? (?:я )?могу предложить)\s*'
    r'(?:(?:на услугу|на покупку|на это|всего|условно|примерно|около|в районе|до|в|на|это)\s*)*[:=–—-]?\s*$', re.I)
PRICE_END = re.compile(r'^\s*(?:это\s+)?(?:мой максимум|край могу предложить|'
                       r'могу (?:дать|предложить|заплатить)|потолок|бюджет\b)', re.I)
REJECTED = re.compile(r'^\s*[,–—-]?\s*(?:(?:для меня|это|мне)\s+)?(?:не готов|не потяну|'
                      r'не могу себе позволить|дорого\b|дороговато|слишком дорого)', re.I)
ANCILLARY = re.compile(r'(?:доплат[ауые]|скидк[ауи]|стоимость доставки|скинете|сбросите)'
                       r'\s*(?:с моей стороны|в размере|на|около|будет)?\s*$', re.I)
NONPRICE_UNIT = re.compile(
    r'^\s*(?:%|лет\b|(?:человек|дн[яе]|года?|час|см|штук|квартир|месяц|сотк|метр|км|шт|gb|гб)\b)', re.I)


def decide(row, options):
    """Combine the learned exact-span score with explicit budget and rejection cues."""
    evidence = defaultdict(list)
    for message in row[2]:
        if message['side']:
            continue
        s = message['text']
        found = spans(s)
        for (start, end), longest in found.items():
            raw = s[start:end].strip()
            left = s[max(0, start-100):start]
            right = s[end:end+90]
            penalty = bool(REJECTED.search(right) or ANCILLARY.search(left))
            direct_offer = re.search(
                r'\bза\s*$', left, re.I) and re.match(r'^\s*(?:заберу|куплю|возьму)\b', right, re.I)
            explicit = bool(BUDGET.search(left) or PRICE_END.search(right) or direct_offer)
            complete = (len(s[start:longest].strip()) == len(raw))
            # At the upper bound "бюджет 50–60" inherits the budget cue.
            before_range = re.sub(r'\d+(?:[.,]\d+)?\s*[-–—]\s*$', '', left)
            if before_range != left and BUDGET.search(before_range):
                explicit = True
            if re.match(r'\s*[-–—]\s*\d', right):
                explicit = False
            if NONPRICE_UNIT.search(right):
                explicit = False
            evidence[raw].append((explicit and complete and bool(
                re.search(r'\d', raw) or len(raw) > 2), penalty))
    scores = dict(options)
    for text, mentions in evidence.items():
        current = scores.get(text, 0.)
        if all(rejected for _, rejected in mentions):
            scores[text] = current*.12
        elif any(explicit and not rejected for explicit, rejected in mentions):
            scores[text] = max(current, .66)+.06*current
    if not scores:
        return 'NONE'
    best = max(scores, key=scores.get)
    strong = [text for text in scores if any(ok and not reject for ok, reject in evidence[text])]
    # When several explicit offers use comparable units, return the highest.
    if best in strong and values(best) > 0:
        comparable = [text for text in strong if values(best) <= values(text) <= 10*values(best)]
        best = max(comparable, key=lambda text: (values(text), scores[text]))
    return best if scores[best] >= CUTOFF[row[1]] else 'NONE'


def relative_amount(a, b):
    if not a or not b:
        return None
    diff = np.log10(a/b)
    # Buyers often alternate between "250" and "255000" in the same chat.
    return diff-3*round(diff/3)


def competition(desc, logits):
    """Describe other plausible offers in this chat using out-of-fold scores."""
    result = np.zeros((len(desc), 12), dtype=np.float32)
    groups = defaultdict(list)
    for k, (g, c) in enumerate(desc):
        groups[g].append(k)
    for group in groups.values():
        top = sorted(group, key=lambda k: -logits[k])[:18]
        for k in group:
            candidate = desc[k][1]
            price = values(candidate)
            buckets = [-10.]*8
            for j in top:
                if j == k:
                    continue
                other = desc[j][1]
                delta = relative_amount(values(other), price)
                if delta is None:
                    continue
                if other == candidate:
                    bucket = 0
                elif delta > 0.00001:
                    bucket = 1 if delta < .32 else 2
                elif delta < -.00001:
                    bucket = 3 if delta > -.32 else 4
                else:
                    bucket = 5
                buckets[bucket] = max(buckets[bucket], logits[j])
                if candidate not in other and other not in candidate:
                    side = 6 if j > k else 7
                    buckets[side] = max(buckets[side], logits[j])
            result[k] = [*buckets, logits[k]-max(buckets[1:6]),
                         int(k in top[:2]), int(k == group[0]), int(k == group[-1])]
    return result


def model(train, others):
    desc, fs, ds, y, g = collect(train)
    desc2, fs2, ds2, _, _ = collect(others)
    vec = DictVectorizer(dtype=np.float32)
    x = vec.fit_transform(fs)
    del fs
    xx = vec.transform(fs2)
    del fs2
    keep = np.asarray(x.sum(axis=0)).ravel() >= 2
    x = x[:, keep]
    xx = xx[:, keep]
    selector = SelectKBest(chi2, k=min(460, x.shape[1]))
    z = selector.fit_transform(x, y).toarray()
    zz = selector.transform(xx).toarray()

    def linear():
        return LogisticRegression(C=.55, solver='liblinear', max_iter=160, random_state=2026)
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(4).split(x, y, g):
        lr = linear().fit(x[tr], y[tr])
        oof[va] = lr.decision_function(x[va])
    lr = linear().fit(x, y)
    logit = lr.decision_function(xx)
    boost = HistGradientBoostingClassifier(max_iter=190, learning_rate=.075, max_leaf_nodes=15,
                                           min_samples_leaf=22, l2_regularization=2, early_stopping=False, random_state=2026)
    boost.fit(np.column_stack((oof, competition(desc, oof), ds, z)), y)
    p = boost.predict_proba(np.column_stack((logit, competition(desc2, logit), ds2, zz)))[:, 1]
    pl = 1/(1+np.exp(-np.clip(logit, -40, 40)))
    return desc2, pl, .82*p+.18*pl


HEADER = ['chat_id', 'target_price']


def _prediction_map(records):
    result = {}
    for key, price in records:
        if not key.strip() or key in result:
            raise ValueError(f'Empty or duplicate ID: {key!r}')
        if not price or price != price.strip() or price.endswith('?'):
            raise ValueError(f'Invalid price for {key}')
        result[key] = price
    return result


def read_predictions(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError('Expected columns chat_id,target_price')
        return _prediction_map(reader)


def _buyer_prices(rows, predictions):
    for row, price in zip(rows, predictions, strict=True):
        if price != 'NONE' and not any(
                not m['side'] and price in m['text'] for m in row[2]):
            raise ValueError(f'Price outside buyer messages for {row[0]}')
        yield row[0], price


def write_output(rows, predict, path):
    records = _prediction_map(_buyer_prices(rows, predict))
    # Verify a private file before replacing a previous result on the same volume.
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / 'answer.csv'
        with pending.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(records.items())
        if read_predictions(pending) != records:
            raise ValueError('Predictions changed during CSV serialization')
        pending.replace(path)


def chat_text(row):
    """Prefix tokens by speaker; keep message boundaries and amount shapes."""
    words = []
    for msg in row[2]:
        side = 's' if msg['side'] else 'b'
        s = JUNK.sub(' ', msg['text'].lower().replace('ё', 'е'))
        tokens = TOKEN.findall(s)
        terms = []
        for t in tokens:
            if t.isdigit():
                terms.extend(['число', 'цифр'+str(min(len(t), 8))])
            else:
                terms.append(t[:6])
        words += [side+'='+t for t in terms]
        words += [side+'='+a+'_'+b for a, b in zip(terms, terms[1:])]
    words.append(row[1])
    return ' '.join(words)


def chat_probabilities(train, rows):
    """Estimate whether a chat contains any buyer offer."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None,
                            min_df=2, sublinear_tf=True, dtype=np.float32)
    x = tfidf.fit_transform(chat_text(r) for r in train)
    xx = tfidf.transform(chat_text(r) for r in rows)
    y = [r[3] != 'NONE' for r in train]
    classifier = LogisticRegression(C=8, solver='liblinear', max_iter=160, random_state=2026)
    return classifier.fit(x, y).predict_proba(xx)[:, 1]


def predictions(train, rows, baseline=False):
    descriptions, linear, combined = model(train, rows)
    if baseline:
        for name, estimates in [('Linear', linear), ('Ranker', combined)]:
            result, _ = choose(rows, descriptions, estimates, .43)
            print(name, score(rows, result), flush=True)
    _, options = choose(rows, descriptions, combined, 0)
    chat_scores = chat_probabilities(train, rows)
    output = []
    for row, candidates, prob in zip(rows, options, chat_scores):
        if row[1] != 'Transport':
            odds = (prob/(1-prob))**.15
            candidates = {c: odds*v/(1-v+odds*v) for c, v in candidates.items()}
        output.append(decide(row, candidates))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='Directory containing the CSV files')
    parser.add_argument('--output', type=Path, default=Path('answer.csv'))
    parser.add_argument('--validation-only', action='store_true',
                        help='Score train → val and write validation predictions')
    args = parser.parse_args()
    inputs = {(args.data / name).resolve() for name in ('train.csv', 'val.csv', 'test.csv')}
    if args.output.resolve() in inputs:
        parser.error('Choose an output path distinct from all inputs')
    train = load_rows(args.data/'train.csv')
    val = load_rows(args.data/'val.csv')
    with threadpool_limits(limits=3):
        if args.validation_only:
            rows = val
            output = predictions(train, rows, baseline=True)
            print('Final', score(rows, output), flush=True)
        else:
            rows = load_rows(args.data/'test.csv')
            output = predictions(train+val, rows)
    write_output(rows, output, args.output)
    print(f'{len(output)} rows written to {args.output}', flush=True)


if __name__ == '__main__':
    main()
