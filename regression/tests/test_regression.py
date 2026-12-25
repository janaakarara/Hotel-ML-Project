"""Checks of the data, the features, the preprocessing and the saved model. Run from the project folder:
python -m unittest"""
import unittest

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import ART, OUT
from src.data.dataset import load, split
from src.features.engineering import EXTRA, INPUTS, add_features
from src.preprocessing.pipeline import pipeline


class TestRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_rows, cls.test_rows = split()

    def test_cleaning_and_split(self):
        self.assertEqual(len(load()), 53239)
        self.assertEqual((len(self.train_rows), len(self.test_rows)), (41833, 10454))
        self.assertTrue((self.train_rows.ADR > 0).all() and (self.test_rows.ADR > 0).all())  # free stays left out

    def test_no_column_known_only_later(self):
        later = {"ReservationStatus", "ReservationStatusDate", "IsCanceled", "AssignedRoomType", "BookingChanges",
                 "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "ADR"}
        self.assertEqual(later & set(INPUTS), set())

    def test_extra_features(self):
        rows = add_features(self.train_rows[INPUTS])
        self.assertEqual(rows[EXTRA].shape[1], 13)
        # only WeekendShare can be empty (stays of 0 nights); the median fills it in the pipeline
        self.assertFalse(rows[EXTRA].drop(columns="WeekendShare").isna().any().any())

    def test_preprocessing(self):
        prepared = pipeline(LinearRegression())[:2].fit_transform(self.train_rows[INPUTS])
        self.assertEqual(prepared.shape, (41833, 159))
        self.assertFalse(pd.isna(prepared).any())

    @unittest.skipUnless((OUT / "comparison.csv").exists(), "train the models and run compare first")
    def test_saved_model_predicts(self):
        name = pd.read_csv(OUT / "comparison.csv").query("selected").model.iloc[0]
        model_file = ART / f"{name}_tuned.joblib"
        if not model_file.exists():
            self.skipTest("train the models and run compare first")  # the trained models are not submitted
        predicted = joblib.load(model_file).predict(self.test_rows[INPUTS].head(100))
        self.assertTrue(((predicted > 0) & (predicted < 1000)).all())
