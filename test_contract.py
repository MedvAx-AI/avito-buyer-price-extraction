"""Regression tests for the extraction contract and exact-match scoring."""
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from apply_review import apply_review, fingerprint, read_predictions, reviewed_span
from freeze_review import locate
from inspect_intent import confidence
from solve import VERTICALS, decide, main, score, spans, write_output


def chat(*lines, key='007', vertical='Goods', target=None):
    return key, vertical, [dict(text=t, side=bool(i % 2)) for i, t in enumerate(lines)], target


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / 'answer.csv'
        self.rows = [chat('За 12,5к заберу', 'Могу за 14 тысяч'),
                     chat('Дорого', key='008')]

    def test_roundtrip(self):
        write_output(self.rows, ['12,5к', 'NONE'], self.file)
        self.assertIn('007,"12,5к"', self.file.read_text(encoding='utf-8'))
        self.assertEqual(read_predictions(self.file), {'007':'12,5к', '008':'NONE'})
        with self.file.open(encoding='utf-8', newline='') as stream:
            self.assertEqual(list(csv.reader(stream)), [
                ['chat_id','target_price'], ['007','12,5к'], ['008','NONE']])

    def test_malformed_predictions(self):
        for row in ['007,12,5к', ',NONE', '007, 12', '007,12 ', '007,  ',
                    '007,12?', '007,', '007', '007,12\n007,NONE', '007,"12', '007,"12"x']:
            with self.subTest(row=row):
                self.file.write_text('chat_id,target_price\n'+row+'\n', encoding='utf-8')
                with self.assertRaises((ValueError,csv.Error)):
                    read_predictions(self.file)

    def test_headers(self):
        self.file.write_text('chat_id,target\n007,12\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            read_predictions(self.file)

    def test_solver_protects_all_input_paths(self):
        data = self.file.parent
        for name in ('train.csv', 'val.csv', 'test.csv'):
            argv = ['solve.py', str(data), '--output', str(data / name)]
            err = io.StringIO()
            with self.subTest(name=name), patch.object(sys, 'argv', argv), redirect_stderr(err):
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn('output', err.getvalue())

    def test_failed_roundtrip_preserves_file(self):
        self.file.write_bytes(b'old')
        with patch('solve.read_predictions', return_value={}), self.assertRaises(ValueError):
            write_output(self.rows, ['12,5к', 'NONE'], self.file)
        self.assertEqual(self.file.read_bytes(), b'old')

    def test_second_write_is_identical(self):
        write_output(self.rows, ['12,5к', 'NONE'], self.file)
        first = self.file.read_bytes()
        write_output(self.rows, ['12,5к', 'NONE'], self.file)
        self.assertEqual(self.file.read_bytes(), first)

    def test_invalid_export_does_not_replace_result(self):
        self.file.write_bytes(b'old')
        cases = [(self.rows, ['14 тысяч','NONE']), (self.rows, ['NONE']),
                 (self.rows, ['','NONE']), (self.rows * 2, ['NONE'] * 4),
                 ([chat(' 12', key='')], [' 12']), ([chat('12?')], ['12?'])]
        for rows, prices in cases:
            with self.subTest(prices=prices):
                with self.assertRaises(ValueError):
                    write_output(rows, prices, self.file)
                self.assertEqual(self.file.read_bytes(), b'old')

    def test_reviews_validate_offsets(self):
        msgs = self.rows[0][2]
        self.assertEqual(reviewed_span(msgs,[0,3,8]),'12,5к')
        self.assertEqual(reviewed_span(msgs,None),'NONE')
        for bad in ([1,9,11], [-1,0,1], [True,0,1], [0,2,8], [0,3,3],
                    [0,0,90], [0,-1,3], [0,3], '12'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reviewed_span(msgs,bad)

    def test_review_order_and_foreign_review(self):
        key = fingerprint(self.rows[0])
        base = {'008':'NONE','007':'NONE'}
        self.assertEqual(apply_review(self.rows,base,{key:[0,3,8]}),['12,5к','NONE'])
        self.assertEqual(apply_review(self.rows[::-1],base,{key:[0,3,8]}),['NONE','12,5к'])
        with self.assertRaises(ValueError):
            apply_review(self.rows,base,{'unused':None})
        with self.assertRaises(ValueError):
            apply_review(self.rows,{'007':'NONE'},{})

    def test_locator_avoids_partial_matches(self):
        self.assertEqual(locate(chat('120, нет, 12')[2],'12'),[0,10,12])
        self.assertIsNone(locate([], 'NONE'))


class MetricTests(unittest.TestCase):
    def test_macro_is_rounded_only_once(self):
        rows = [chat('1',vertical=v,target='1') for v in VERTICALS]
        rows.extend([chat('1',vertical='Services',target='NONE')] * 9)
        result = score(rows,['1'] * 13)
        self.assertEqual(result['Services'],.18182)
        self.assertEqual(result['macro'],.79545)

    def test_wrong_spelling_and_none(self):
        rows = [chat('1',vertical=v,target='1') for v in VERTICALS]
        rows.extend([chat('1',target='1'),chat('Нет',target='NONE')])
        self.assertEqual(score(rows, ['1']*4+['1 ','NONE'])['Goods'], .5)

    def test_no_truncation(self):
        with self.assertRaises(ValueError):
            score([chat('1',target='1')], [])
        with self.assertRaises(ValueError):
            score([], ['NONE'])


class PriceTests(unittest.TestCase):
    def test_task_examples(self):
        for lines, expected in [
            (('За 12 тысяч заберу.', 'Могу за 14.', 'Ну максимум 13 тысяч.'), '13 тысяч'),
            (('Торг возможен?', 'За 14 тысяч отдам', 'Дорого'), 'NONE'),
            (('За 12,5к заберу?',), '12,5к'),
            (('Бюджет 50–60 тысяч',), '60 тысяч'),
            (('Мой бюджет 1 200 000 ₽',), '1 200 000 ₽'),
            (('Стоимость доставки 500',), 'NONE'),
        ]:
            with self.subTest(lines=lines):
                self.assertEqual(decide(chat(*lines),{}),expected)

    def test_fragment_preserves_original(self):
        for value in ('12,5К', '15 тысяч', '1 000 ₽', '18 тыс. руб', '1,5 млн', 'шесть сотен'):
            text = 'За '+value+'?'
            self.assertIn(value,{text[i:j] for i,j in spans(text)})

    def test_invalid_message_index(self):
        for i in (-1, 1):
            with self.subTest(i=i), self.assertRaises(ValueError):
                confidence(chat('100')[2], '100', [(i,0,3,1,1)])

    def test_repeated_numeric_offer(self):
        candidates = [(0, 0, 3, .1, .3), (0, 5, 8, .7, .9)]
        self.assertEqual(confidence(chat('100, 100')[2], '100', candidates), .8)

    def test_invalid_numeric_window(self):
        for start, end in [(-1, 2), (1, 1), (2, 1), (0, 4)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                confidence(chat('100')[2], '100', [(0, start, end, .3, .2)])
