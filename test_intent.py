"""Synthetic tests for intent auditing and category-level merging."""
import unittest
from inspect_intent import confidence, shortlist
from intent import features
from merge_predictions import merge


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {'side': True, 'text': 'Цена 8000'},
            {'side': False, 'text': 'За 7?'},
            {'side': False, 'text': 'Дам 7000 руб'},
        ]
        self.rows = [('001', 'Services', self.messages, None),
                     ('002', 'Goods', self.messages, None)]

    def test_numeric_occurrences(self):
        found = [(i, a, b) for i, a, b, _ in features('Services', self.messages)]
        self.assertEqual(found, [(1, 3, 4), (2, 4, 8)])
        candidates = [(1, 3, 4, 1, 1), (2, 4, 8, .2, .3)]
        self.assertEqual(confidence(self.messages, '7000 руб', candidates), .25)
        self.assertIsNone(confidence(self.messages, 'семь', candidates))
        with self.assertRaises(ValueError):
            confidence(self.messages, '8000', [(0, 5, 9, 1, 1)])

    def test_shortlist(self):
        pred = {'001':'7000 руб','002':'7000 руб'}
        scores = {k:[(2, 4, 8, .2, .3)] for k in pred}
        self.assertEqual(shortlist(self.rows, pred, scores), [('001', .25)])
        self.assertEqual(shortlist(self.rows, pred, scores, .2), [])
        with self.assertRaises(ValueError):
            shortlist(self.rows, pred, {})

    def test_merge(self):
        a = {'001':'7','002':'NONE'}
        b = {'001':'NONE','002':'7000 руб'}
        out, changes = merge(self.rows, a, b, ['Goods'])
        self.assertEqual(out, ['7','7000 руб'])
        self.assertEqual(len(changes), 2)
        with self.assertRaises(ValueError):
            merge(self.rows, a, {**b, '002':'8000'}, ['Goods'])


if __name__ == '__main__':
    unittest.main()
