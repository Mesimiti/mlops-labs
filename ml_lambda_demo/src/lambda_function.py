import json
from model_utils import predict_label


def lambda_handler(event, context):
    try:
        if "body" in event:
            body = event["body"]
            if isinstance(body, str):
                body = json.loads(body)
        else:
            body = event

        if not isinstance(body, dict) or "x" not in body:
            raise ValueError("Missing required numeric field 'x' in request payload.")

        x = float(body["x"])
        result = predict_label(x)

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "input": x,
                "prediction": result["label"],
                "prob_high": result["prob_high"],
                "model_version": result["model_version"],
            }),
        }
    except Exception as exc:
        print(f"Error: {exc}")
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(exc)}),
        }


if __name__ == "__main__":
    test_event = {"body": json.dumps({"x": 11})}
    print(lambda_handler(test_event, None))
