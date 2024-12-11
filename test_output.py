import unittest
import pandas as pd
from check_output import validate


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.ids = list(map(str, range(25)))
        self.sample = pd.DataFrame({'QuestionId_Answer':['1_A'], 'MisconceptionId':[' '.join(self.ids)]})

    def test_valid(self):
        validate(self.sample, self.sample, set(self.ids))

    def test_key(self):
        with self.assertRaises(ValueError):
            validate(self.sample.assign(QuestionId_Answer='2_A'), self.sample, set(self.ids))

    def test_ids(self):
        for ids in (self.ids[:-1], self.ids[1:]+['1'], self.ids[1:]+['88']):
            with self.assertRaises(ValueError):
                validate(self.sample.assign(MisconceptionId=' '.join(ids)), self.sample, set(self.ids))
