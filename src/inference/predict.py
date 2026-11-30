"""Predict the ADR of bookings with the saved selected model; nothing is trained here."""
import joblib
import pandas as pd

from src.config import ART, OUT
from src.data.dataset import split, tidy
from src.features.engineering import INPUTS


def predict(what):
    """what: a test booking number ("5") or a CSV file with H2.csv's columns."""
    name = pd.read_csv(OUT / "comparison.csv").query("selected").model.iloc[0]
    model = joblib.load(ART / f"{name}_tuned.joblib")
    if what.isdigit():
        test_rows = split()[1]
        booking = test_rows.iloc[[int(what)]]  # an error if the number is not between 0 and len(test_rows) - 1
        print(booking[INPUTS].T.to_string(header=False))
        print(f"\n{name}: predicted ADR {model.predict(booking[INPUTS])[0]:.2f}, real ADR {booking.ADR.iloc[0]:.2f}"
              f" (booking {what} of 0-{len(test_rows) - 1})")
    else:
        bookings = tidy(pd.read_csv(what))
        bookings["predicted_ADR"] = model.predict(bookings[INPUTS])
        bookings.to_csv(OUT / "predictions.csv", index=False)
        print(f"{name}: {len(bookings)} predictions saved in outputs/predictions.csv")
