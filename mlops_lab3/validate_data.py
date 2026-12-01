import great_expectations as gx
import pandas as pd


def main():
    df = pd.read_csv("data/data.csv")

    context = gx.get_context()
    data_source = context.data_sources.add_pandas(name="lab3_pandas_source")
    data_asset = data_source.add_dataframe_asset(name="lab3_data_asset")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("lab3_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    expectations = [
        gx.expectations.ExpectColumnToExist(column="feature1"),
        gx.expectations.ExpectColumnToExist(column="feature2"),
        gx.expectations.ExpectColumnToExist(column="label"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="label"),
    ]

    results = [batch.validate(exp) for exp in expectations]

    if all(res.success for res in results):
        print("Data validation passed")
    else:
        raise ValueError("Data validation failed")


if __name__ == "__main__":
    main()
