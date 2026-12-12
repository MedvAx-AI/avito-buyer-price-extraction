"""Synthetic checks of automatic exclusions and review-only cases."""
import unittest
from precision import AUTO, classify


def check(vertical, price, *texts):
    messages = [dict(side=i % 2 == 1, text=t) for i, t in enumerate(texts)]
    return classify(vertical, messages, price)


class TestPrecision(unittest.TestCase):
    def test_duration(self):
        self.assertEqual(check('Transport', 'три', 'Можно в рассрочку на три месяца?'), 'duration')
        self.assertNotIn(check('Realty', '1000 руб', '1000 руб месяц, верно?'), AUTO)
        self.assertNotIn(check('Transport', 'три', 'За три отдадите?'), AUTO)

    def test_scope_and_clear_bid(self):
        self.assertIn(check('Goods', '900', '900 за штуку?'), AUTO)
        self.assertNotIn(check('Goods', '900', '900 за штуку?', 'Да', 'За 900 заберу'), AUTO)
        self.assertNotIn(check('Goods', '900', 'За 900 отдадите?', '900 за штуку?'), AUTO)
        self.assertEqual(check('Goods', 'NONE', 'Дорого'), '')

    def test_review(self):
        self.assertEqual(check('Services', '4000', 'Цена 4000?'), 'estimate')
        self.assertNotIn(check('Services', '4000', 'Цена 4000?'), AUTO)
        self.assertEqual(check('Services', '700', 'Мне 700 предложили'), 'other_quote')
        self.assertNotIn(check('Services', '700', 'Мне 700 предложили'), AUTO)
        self.assertEqual(check('Goods', '2400', 'Новый за 2400 есть предложение'), 'market_comparison')
        self.assertEqual(check('Services', '1000', 'Я делала за 1000'), 'past_price')


if __name__ == '__main__':
    unittest.main()
