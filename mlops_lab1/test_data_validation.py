from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).parent / "data.csv"


def test_data_schema():
    df = pd.read_csv(DATA_PATH)
    expected_columns = {"feature1", "feature2", "label"}
    assert expected_columns.issubset(df.columns)
