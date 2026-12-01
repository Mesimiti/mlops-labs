#!/usr/bin/env bash
set -e
FUNCTION_NAME="ml-lambda-demo"
echo "Re-training model..."
python src/train_model.py
echo "Running tests..."
python -m pytest
echo "Zipping package..."
cd src
zip -q ../lambda_package.zip lambda_function.py model_utils.py model_params.json
cd ..
echo "Updating Lambda function code..."
aws lambda update-function-code \
  --function-name "$FUNCTION_NAME" \
  --zip-file fileb://lambda_package.zip
echo "Deployment complete."
