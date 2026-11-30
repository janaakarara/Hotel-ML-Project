"""Load and check H2.csv, clean it, and split it."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_FILE, SEED, TEST_SIZE


def read():
    """H2.csv as it is, after checking it is the right file."""
    df = pd.read_csv(DATA_FILE)
    assert df.shape == (79330, 31), f"expected 79,330 rows x 31 columns, got {df.shape}"
    return df


def tidy(df):
    """Remove the padding spaces of text values ("HB       " -> "HB"). "CN" is not a country code: China is "CHN"."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()
    return df.replace({"Country": {"CN": "CHN"}})


def load():
    """The clean table. The rules learn nothing from the data, so they are safe before the split."""
    df = tidy(read()).drop_duplicates()  # there is no booking ID, so identical rows would leak into the test set
    keep = ((df.Adults + df.Children.fillna(0) + df.Babies > 0)        # at least one guest
            & (df.Babies <= 2)                                         # 9 and 10 babies are typos
            & (df.ADR <= 1000)                                         # one 5,400 value; the next highest is 510
            & (df.StaysInWeekendNights + df.StaysInWeekNights <= 24))  # stays longer than 24 nights
    return df[keep].reset_index(drop=True)


def split():
    """One fixed 80/20 split, the same one the classification models use (the same share of cancellations
    in both parts). Free stays (ADR 0) are then left out: their price does not come from the booking."""
    df = load()
    train_rows, test_rows = train_test_split(df, test_size=TEST_SIZE, random_state=SEED, stratify=df.IsCanceled)
    return train_rows[train_rows.ADR > 0], test_rows[test_rows.ADR > 0]
