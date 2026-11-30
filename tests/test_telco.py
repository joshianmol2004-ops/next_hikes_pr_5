
import sys
sys.path.insert(0, "/content")

import pandas as pd
from src.telco.data_prep import clean_data
from src.telco.feature_store import build_feature_store


def test_clean_data_removes_duplicates():
    df = pd.DataFrame({"x": [1, 1, 2]})
    result = clean_data(df)
    assert len(result) == 2


def test_clean_data_fills_missing():
    df = pd.DataFrame({"x": [1, None, 3]})
    result = clean_data(df)
    assert result["x"].isna().sum() == 0


def test_feature_store_aggregates_users():
    df = pd.DataFrame({
        "MSISDN/Number": [1, 1, 2],
        "value": [10, 20, 30]
    })

    result = build_feature_store(df)

    assert len(result) == 2
