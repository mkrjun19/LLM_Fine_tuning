# Llama 3.2 Price Fine-Tuning on Amazon SageMaker

This repository fine-tunes **Llama 3.2 3B Instruct** on `output.jsonl` using SageMaker serverless supervised fine-tuning (SFT) with LoRA.

The complete workflow is implemented in [SageMaker_Llama32_Price_Tuning.ipynb](./SageMaker_Llama32_Price_Tuning.ipynb). Run the notebook from SageMaker Studio and execute the cells in order.

## Complete Notebook Workflow

```text
output.jsonl
    |
    v
01_prepare_sft_dataset.py
    |
    +-- train/dataset.jsonl        18,000 records
    +-- validation/dataset.jsonl      1,000 records
    +-- test/dataset.jsonl            1,000 records
    |
    v
02_launch_sft_training.py
    |
    +-- Upload JSONL files to S3
    +-- Register SageMaker datasets
    +-- Create or reuse the model package group
    +-- Launch serverless LoRA training
    +-- Write sagemaker_sft_run.json
    |
    v
03_monitor_sft_training.py
    |
    v
SageMaker model package
    |
    +-- 04_deploy_price_sft.py
    +-- 04b_deploy_price_base.py
    +-- 04c_ab_compare_price.py
    +-- 03_evaluate_price_sft.py
```

## Repository Files

| File | Notebook step | Purpose |
|---|---|---|
| [01_prepare_sft_dataset.py](./01_prepare_sft_dataset.py) | 1 | Validate, shuffle, and split `output.jsonl` |
| [02_launch_sft_training.py](./02_launch_sft_training.py) | 2 | Upload data, register datasets, and launch SFT |
| [03_monitor_sft_training.py](./03_monitor_sft_training.py) | 3 | Poll the SageMaker training job |
| [SageMaker_Llama32_Price_Tuning.ipynb](./SageMaker_Llama32_Price_Tuning.ipynb) | Main | Run the complete workflow |
| [04_deploy_price_sft.py](./04_deploy_price_sft.py) | 5 | Deploy, smoke-test, and tear down the fine-tuned model |
| [04b_deploy_price_base.py](./04b_deploy_price_base.py) | 6 | Deploy, test, and tear down the base model |
| [04c_ab_compare_price.py](./04c_ab_compare_price.py) | 6 | Compare base and fine-tuned predictions |
| [03_evaluate_price_sft.py](./03_evaluate_price_sft.py) | 7 | Run managed custom-scorer evaluation |
| [price_scorer.py](./price_scorer.py) | Supporting | Parse and score generated prices |
| [price_sft_config.py](./price_sft_config.py) | Supporting | Shared region, role, model, and naming settings |
| [output.jsonl](./output.jsonl) | Input | 20,000 prompt/completion records |

## Prerequisites

### SageMaker Studio

Open SageMaker Studio JupyterLab and clone this repository. Use a Python kernel and open [SageMaker_Llama32_Price_Tuning.ipynb](./SageMaker_Llama32_Price_Tuning.ipynb).

### Supported Region

Use a Region with SageMaker serverless model customization:

- `us-east-1`
- `us-west-2`
- `eu-west-1`
- `ap-northeast-1`

### IAM and Quotas

The Studio execution role needs permissions to:

- Create and describe SageMaker training jobs
- Create model-package groups and model packages
- Create and read SageMaker AI Registry datasets
- Read and write the SageMaker default S3 bucket
- Write SageMaker training output
- Write CloudWatch training logs

For deployment, the role also needs SageMaker endpoint, model, endpoint-config, and inference-component permissions.

Confirm that serverless customization and endpoint quota are available before continuing.

### Budget Safety

Create an AWS Budget or cost alert before running the training or deployment cells.

Training and endpoints are paid resources:

- Serverless training: pay for customization processing
- Fine-tuned/base endpoints: `ml.g5.xlarge` inference-hour billing
- S3 and CloudWatch: storage and log usage

## Run the Notebook

Open [SageMaker_Llama32_Price_Tuning.ipynb](./SageMaker_Llama32_Price_Tuning.ipynb) and execute the cells in this order.

### Notebook Setup

The setup cells:

1. Install `requirements.txt`
2. Verify that all required scripts and `output.jsonl` exist

```bash
python -m pip install -r requirements.txt
```

## 1. Prepare and Validate the Dataset

The input format is one JSON object per line:

```json
{
  "prompt": "What does this cost to the nearest dollar?\n\nTitle: ...\n\nPrice is $",
  "completion": "64.00"
}
```

The preparation script validates all source records, shuffles them with seed `42`, and creates three splits:

| Split | Records | Output |
|---|---:|---|
| Training | 18,000 | `price-sft-data/train/dataset.jsonl` |
| Validation | 1,000 | `price-sft-data/validation/dataset.jsonl` |
| Test | 1,000 | `price-sft-data/test/dataset.jsonl` |

Run directly:

```bash
python 01_prepare_sft_dataset.py
```

Custom counts:

```bash
python 01_prepare_sft_dataset.py \
  --train-count 18000 \
  --validation-count 1000 \
  --test-count 1000 \
  --seed 42
```

The script rejects invalid JSON, missing or extra fields, non-string values, empty values, and a requested split that is larger than the source dataset.

The notebook also counts and asserts the expected split sizes after preparation.

## 2. Launch Serverless LoRA SFT

Run the launch script:

```bash
python 02_launch_sft_training.py
```

The script performs these operations:

1. Uploads train, validation, and test JSONL files to S3
2. Registers or reuses SageMaker AI Registry datasets
3. Creates or reuses the model package group
4. Launches `meta-textgeneration-llama-3-2-3b-instruct`
5. Writes `sagemaker_sft_run.json`

The SageMaker launch cell starts paid serverless training.

### Default Hyperparameters

| Setting | Default | Purpose |
|---|---:|---|
| `max_epochs` | `1` | One pass through the training split |
| `global_batch_size` | `32` | Examples per optimizer step |
| `learning_rate` | `0.0001` | LoRA adapter update size |
| `lr_scheduler` | `cosine` | Learning-rate decay schedule |
| `lr_warmup_steps_ratio` | `0.01` | Learning-rate warmup fraction |
| `weight_decay` | `0.001` | L2 regularization |
| `gradient_clipping` | `true` | Prevents unstable large updates |
| `gradient_clipping_threshold` | `0.3` | Maximum gradient norm |
| `lora_rank` | `32` | LoRA adapter capacity |
| `lora_alpha` | `64` | LoRA update scaling |
| `lora_dropout` | `0.1` | LoRA regularization |
| `dataset_max_len` | `512` | Maximum prompt plus completion token length |
| `logging_steps` | `10` | Metric log interval |
| `seed` | `42` | Reproducibility seed |
| `merge_weights` | `true` | Merge the adapter into the final model |

Override settings:

```bash
python 02_launch_sft_training.py \
  --max-epochs 1 \
  --learning-rate 0.0001 \
  --lora-rank 32 \
  --lora-alpha 64 \
  --global-batch-size 32 \
  --logging-steps 10
```

View every supported option:

```bash
python 02_launch_sft_training.py --help
```

## 3. Monitor Training

The notebook runs:

```bash
python 03_monitor_sft_training.py --interval 60
```

It reads `sagemaker_sft_run.json` and waits for:

- `Completed`
- `Failed`
- `Stopped`

It also prints CloudWatch log commands where possible.

Run monitoring independently:

```bash
python 03_monitor_sft_training.py
```

Monitor an existing job:

```bash
python 03_monitor_sft_training.py \
  --job-name <training-job-name>
```

### SageMaker Console

Open **Amazon SageMaker AI > Training Jobs** and inspect:

- Training status
- Training and validation metrics
- CloudWatch logs
- S3 output location
- Output model package ARN

### CloudWatch Logs

Log group:

```text
/aws/sagemaker/TrainingJobs
```

Example:

```bash
aws logs tail /aws/sagemaker/TrainingJobs \
  --region us-east-1 \
  --follow \
  --log-stream-name-prefix <training-job-name>
```

### MLflow

The launch script names the experiment:

```text
<dataset-prefix>-experiments
```

Open the SageMaker MLflow experience in Studio to compare jobs.

## 4. Locate the Latest Model Package

After training completes, the notebook reads `sagemaker_sft_run.json`, queries the model package group, and prints the latest package ARN.

The notebook stores it in:

```python
LATEST_MODEL_PACKAGE_ARN
```

It also returns the package from:

```bash
aws sagemaker list-model-packages \
  --model-package-group-name <model-package-group> \
  --sort-by CreationTime \
  --sort-order Descending \
  --max-results 1
```

Do not deploy until training reports `Completed`.

## 5. Deploy and Smoke-Test the Fine-Tuned Model

This notebook step creates an `ml.g5.xlarge` endpoint and charges inference-hour pricing.

Deploy:

```bash
python 04_deploy_price_sft.py deploy
```

Smoke-test using the first test record:

```bash
python 04_deploy_price_sft.py test
```

The fine-tuned endpoint script:

- Resolves the latest model package
- Locates `/checkpoints/hf_merged/`
- Creates a SageMaker model
- Creates endpoint configuration
- Creates an endpoint
- Creates an inference component
- Invokes one test prompt
- Parses and compares the generated price

The smoke-test command does not stop the endpoint.

## 6. Optional Base and Fine-Tuned A/B Comparison

Deploy the untouched JumpStart Llama 3.2 3B model:

```bash
python 04b_deploy_price_base.py deploy
```

Run a local A/B comparison:

```bash
python 04c_ab_compare_price.py 100
```

The comparison:

- Reads test split records
- Invokes the base model
- Invokes the fine-tuned model
- Extracts numeric prices
- Reports exact-match, within-$1, validity, absolute-error, and reward metrics

Set the record count to a smaller value for quick testing:

```bash
python 04c_ab_compare_price.py 10
```

## 7. Optional Managed Custom-Scorer Evaluation

Managed evaluation requires:

- `MLFLOW_TRACKING_SERVER_ARN`
- `LAMBDA_ROLE_ARN`

Set the values in the notebook:

```python
import os

os.environ["MLFLOW_TRACKING_SERVER_ARN"] = (
    "arn:aws:sagemaker:<region>:<account>:"
    "mlflow-tracking-server/<name>"
)
os.environ["LAMBDA_ROLE_ARN"] = (
    "arn:aws:iam::<account>:role/<lambda-evaluator-role>"
)
```

Then launch managed evaluation:

```bash
python 03_evaluate_price_sft.py
```

The script uses [price_scorer.py](./price_scorer.py) to measure:

- Valid numeric response
- Exact price match
- Price within one dollar
- Absolute dollar error

The A/B script is the quota-free local alternative and does not require an MLflow tracking server.

## 8. Tear Down Resources

The notebook ends with teardown cells. Delete endpoints after testing:

```bash
python 04_deploy_price_sft.py teardown
python 04b_deploy_price_base.py teardown
```

The fine-tuned teardown removes:

- Inference component
- Endpoint
- Endpoint configuration
- Model

The base teardown removes the base endpoint and its endpoint resources.

Keep datasets and model packages when model lineage or rollback is required. Stop the Studio Jupyter application when not in use.

## Overfitting and Epoch Comparison

Use validation loss and test accuracy together:

- Validation loss decreasing with training loss: healthy training
- Validation loss increasing while training loss decreases: overfitting
- Both losses flat: increase learning capacity or review hyperparameters
- Training loss decreases sharply: reduce epochs or learning rate

The serverless SFT API does not expose Hugging Face-style `save_steps`, `save_strategy`, or `save_total_limit`. It does not provide intermediate checkpoints at every optimizer step.

For epoch comparison, train separate jobs:

```bash
python 02_launch_sft_training.py \
  --dataset-prefix llama32-price-sft-e1 \
  --base-job-name llama32-price-sft-e1 \
  --max-epochs 1
```

```bash
python 02_launch_sft_training.py \
  --dataset-prefix llama32-price-sft-e2 \
  --base-job-name llama32-price-sft-e2 \
  --max-epochs 2
```

Compare validation loss and test-set accuracy. Keep the epoch-1 model package if epoch 2 performs worse or validation loss rises.

Use SageMaker serverful Training Jobs or Training Session APIs for custom save/checkpoint intervals.

## Troubleshooting

### Role Cannot Assume Itself

Confirm `ROLE_ARN` points to the SageMaker execution role, including `/service-role/` when the role is stored under that IAM path.

### Unsupported Model ID

Confirm `meta-textgeneration-llama-3-2-3b-instruct` is supported in the selected Region.

### Dataset Registration Fails

Check:

- `price-sft-data/train`, `validation`, and `test` exist
- JSONL files contain valid prompt/completion records
- The execution role can access the SageMaker default S3 bucket
- SageMaker AI Registry access is enabled

### Training Fails Before the First Step

Check:

- Dataset field names
- Dataset sequence length
- Execution-role permissions
- Model EULA acceptance
- Active serverless customization quota

### Validation Loss Is Missing

Confirm `price-sft-data/validation/dataset.jsonl` was registered and passed as `validation_dataset`.

### Endpoint Deployment Fails

Check:

- Training is `Completed`
- A model package exists in the model package group
- Endpoint quota is available
- `ml.g5.xlarge` is available in the Region
- Execution role can retrieve and deploy the model artifacts

## Cleanup Checklist

- Stop the SageMaker Studio Jupyter application
- Delete fine-tuned and base endpoints
- Delete endpoint configurations and unused models
- Keep datasets and model packages that are required for reproducibility
- Review S3, CloudWatch, and SageMaker cost usage
