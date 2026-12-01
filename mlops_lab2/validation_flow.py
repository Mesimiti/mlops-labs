import pandas as pd
from prefect import flow, task


@task
def ingest_data(fix_data: bool = False):
    if fix_data:
        df = pd.DataFrame({
            "age": [25, 32, 35, 40],
            "bp": [120, 130, 125, 140],
        })
    else:
        df = pd.DataFrame({
            "age": [25, 32, -5, 40],
            "bp": [120, 130, None, 140],
        })
    return df


@task
def validate_data(df: pd.DataFrame):
    if (df["age"] <= 0).any():
        raise ValueError("Invalid age detected")
    if df.isnull().any().any():
        raise ValueError("Missing values detected")
    print("Data validation passed")
    return df


@flow
def validation_pipeline(fix_data: bool = False):
    df = ingest_data(fix_data=fix_data)
    validate_data(df)


if __name__ == "__main__":
    validation_pipeline(fix_data=True)
