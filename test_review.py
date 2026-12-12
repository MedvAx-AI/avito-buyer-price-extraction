"""Small synthetic cases. Run with python -m unittest test_review."""
import unittest

from apply_review import apply_review, fingerprint
from freeze_review import freeze
from refine import refine


def dialogue(*texts):
    return [{'side': bool(i % 2), 'text': text} for i, text in enumerate(texts)]


class PriceReviewTests(unittest.TestCase):
    def test_refine(self):
        cases = [
            (dialogue('За 12,5к заберу?'), '12,5к', '12,5к'),
            (dialogue('Торг возможен?', 'За 14 тысяч отдам', 'Дорого'), 'NONE', 'NONE'),
            (dialogue('Готов заплатить на 15 больше'), '15', 'NONE'),
            (dialogue('Какой запас хода 320 км?'), '320', 'NONE'),
            (dialogue('За 100тр. договоримся?'), '100тр.', '100тр'),
            (dialogue('Мой бюджет 30 т.р.'), '30 т.р.', '30 т.р.'),
            (dialogue('Если он хороший500', 'В каком виде?', 'Наличные'), 'NONE', '500'),
            (dialogue('Какая цена?', '1150', 'Это 1 150 000?'), '1 150 000', 'NONE'),
            (dialogue('Сколько?', 'Цена 800', 'За 800 заберу'), '800', '800'),
        ]
        for messages, price, expected in cases:
            with self.subTest(price=price, expected=expected):
                self.assertEqual(refine(messages, price), expected)

    def test_replay(self):
        rows = [('007', 'Goods', dialogue('Сколько?', '1200', 'Дам 1 000 ₽'), None),
                ('008', 'Goods', dialogue('Какая цена?'), None)]
        correct = {'007': '1 000 ₽', '008': 'NONE'}
        other = {'007': 'NONE', '008': 'NONE'}
        reviews = freeze(rows, correct, [other, correct], {fingerprint(rows[1]): None})
        self.assertEqual(reviews[fingerprint(rows[0])], [2, 4, 11])
        for baseline in (other, correct):
            self.assertEqual(apply_review(rows, baseline, reviews), ['1 000 ₽', 'NONE'])
        with self.assertRaises(ValueError):
            freeze(rows, dict(correct, **{'007': '1200'}), [other], {})
        with self.assertRaises(ValueError):
            freeze(rows, correct, [{}], {})


if __name__ == '__main__':
    unittest.main()
