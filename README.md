# Llama 3.2 Price Fine-Tuning with Amazon SageMaker

This repository prepares `output.jsonl` and launches supervised fine-tuning (SFT) with LoRA for Llama 3.2 3B Instruct in Amazon SageMaker Studio.

## Workflow

```text
output.jsonl
    |
    v
prepare_sft_dataset.py
    |
    +-- price-sft-data/train/dataset.jsonl       18,000 examples
    +-- price-sft-data/validation/dataset.jsonl   1,000 examples
    +-- price-sft-data/test/dataset.jsonl         1,000 examples
    |
    v
launch_sft_training.py
    |
    +-- Upload JSONL files to Amazon S3
    +-- Register datasets in the SageMaker AI Registry
    +-- Create or reuse a SageMaker Model Package Group
    +-- Launch serverless LoRA SFT
    +-- Save run details to sagemaker_sft_run.json
    |
    v
monitor_sft_training.py
    |
    v
SageMaker Model Package
```

## Repository Files

| File | Purpose |
|---|---|
| [prepare_sft_dataset.py](./prepare_sft_dataset.py) | Validates, shuffles, and splits `output.jsonl` |
| [launch_sft_training.py](./launch_sft_training.py) | Uploads data, registers datasets, and launches training |
| [monitor_sft_training.py](./monitor_sft_training.py) | Polls and reports SageMaker training status |
| [SageMaker_Llama32_Price_Tuning.ipynb](./SageMaker_Llama32_Price_Tuning.ipynb) | Notebook entry point and model-package lookup |
| [output.jsonl](./output.jsonl) | Original 20,000-record price dataset |

## Prerequisites

### SageMaker Region

Use a Region that supports SageMaker serverless model customization:

- `us-east-1`
- `us-west-2`
- `eu-west-1`
- `ap-northeast-1`

### SageMaker Studio

Clone this repository into SageMaker Studio JupyterLab. Start a Python kernel and open a Studio terminal.

### IAM Permissions

The Studio execution role must allow:

- Creating and describing SageMaker training jobs
- Creating and describing model-package groups and model packages
- Creating and reading SageMaker AI Registry datasets
- Reading and writing the SageMaker default S3 bucket
- Writing SageMaker training output
- Logging to CloudWatch Logs

Do not continue until SageMaker Studio can use this role successfully.

### Budget Safety

Create an AWS Budget for SageMaker or set a budget alert before launching training. Serverless training does not use a persistent endpoint, but it is still a paid SageMaker job.

## 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 2. Prepare the Dataset

The source file is JSON Lines. Each record must contain exactly these fields:

```json
{
  "prompt": "What does this cost to the nearest dollar?\n\nTitle: ...\n\nPrice is $",
  "completion": "64.00"
}
```

Create the recommended split:

```bash
python prepare_sft_dataset.py
```

Default output:

| Split | Records | File |
|---|---:|---|
| Training | 18,000 | `price-sft-data/train/dataset.jsonl` |
| Validation | 1,000 | `price-sft-data/validation/dataset.jsonl` |
| Test | 1,000 | `price-sft-data/test/dataset.jsonl` |

The split is deterministic because the script uses seed `42`.

Customize the split or seed:

```bash
python prepare_sft_dataset.py \
  --train-count 18000 \
  --validation-count 1000 \
  --test-count 1000 \
  --seed 42
```

The script rejects invalid JSON, missing or extra fields, non-string values, empty prompts or completions, and requested row counts larger than the source dataset.

## 3. Launch the SageMaker Training Job

Run:

```bash
python launch_sft_training.py
```

The script:

1. Uploads all three dataset splits to the SageMaker default S3 bucket
2. Registers them as SFT datasets in the SageMaker AI Registry
3. Creates or reuses a model package group
4. Launches Llama 3.2 3B LoRA SFT
5. Writes job and model-package details to `sagemaker_sft_run.json`

Default model:

```text
meta-textgeneration-llama-3-2-3b-instruct
```

## 4. Training Configuration

The default settings translate the Colab Hugging Face parameters into SageMaker serverless SFT parameters.

| Setting | Default | Purpose |
|---|---:|---|
| `max_epochs` | `1` | One complete pass through the training split |
| `global_batch_size` | `32` | Examples processed in each optimizer step |
| `learning_rate` | `0.0001` | LoRA adapter update size |
| `lr_scheduler` | `cosine` | Gradually changes the learning rate |
| `lr_warmup_steps_ratio` | `0.01` | Fraction of training used to warm up the learning rate |
| `weight_decay` | `0.001` | L2 regularization |
| `gradient_clipping` | `true` | Prevents unstable large updates |
| `gradient_clipping_threshold` | `0.3` | Maximum gradient norm |
| `lora_rank` | `32` | LoRA adapter capacity |
| `lora_alpha` | `64` | LoRA update scaling |
| `lora_dropout` | `0.1` | LoRA regularization |
| `dataset_max_len` | `512` | Maximum prompt plus completion token length |
| `logging_steps` | `10` | Logs metrics every 10 optimizer steps |
| `seed` | `42` | Reproducibility seed |
| `temperature` | `0.7` | Evaluation generation temperature |
| `merge_weights` | `true` | Merge the LoRA adapter into the final model |

Override individual settings from the terminal:

```bash
python launch_sft_training.py \
  --max-epochs 1 \
  --learning-rate 0.0001 \
  --lora-rank 32 \
  --lora-alpha 64 \
  --global-batch-size 32 \
  --logging-steps 10
```

View every supported launch option:

```bash
python launch_sft_training.py --help
```

## 5. Monitor Training

Poll the job launched by this repository:

```bash
python monitor_sft_training.py
```

Monitor an existing job:

```bash
python monitor_sft_training.py \
  --job-name <training-job-name>
```

The monitor:

- Prints the SageMaker status and secondary status
- Prints the CloudWatch log command
- Exits successfully only after status becomes `Completed`
- Reports the failure reason if the job fails or stops

Do not launch another serverless customization job until the current job finishes. Serverless customization commonly has one active job per Region.

## 6. View Logs and Metrics

### SageMaker Console

Open **Amazon SageMaker AI > Training Jobs**, select the job, and inspect:

- Job status
- Training and validation metrics
- CloudWatch logs
- Output S3 location
- Output model package ARN

### CloudWatch Logs

The training log group is:

```text
/aws/sagemaker/TrainingJobs
```

For a live log stream:

```bash
aws logs tail /aws/sagemaker/TrainingJobs \
  --region us-east-1 \
  --follow \
  --log-stream-name-prefix <training-job-name>
```

Change `us-east-1` to the Region used for training.

### MLflow

The launch script registers an MLflow experiment name:

```text
<dataset-prefix>-experiments
```

Open the SageMaker MLflow experience in Studio to compare metrics across jobs.

## 7. Monitor for Overfitting

Compare training loss and validation loss throughout training:

- Validation loss decreasing with training loss: healthy training
- Validation loss increasing while training loss decreases: overfitting
- Both losses flat: learning rate or rank may be insufficient
- Training loss falls rapidly but validation loss is unstable: reduce epochs or learning rate



It therefore does not publish intermediate LoRA checkpoints at selected optimizer steps. The final successful model package is the primary output.

To compare epochs safely:

```bash
python launch_sft_training.py \
  --dataset-prefix llama32-price-sft-e1 \
  --base-job-name llama32-price-sft-e1 \
  --max-epochs 1
```

After the epoch-1 job completes, run:

```bash
python launch_sft_training.py \
  --dataset-prefix llama32-price-sft-e2 \
  --base-job-name llama32-price-sft-e2 \
  --max-epochs 2
```

Compare validation loss and test-set price accuracy. Use the epoch-1 package if epoch 2 performs worse or validation loss rises.

For intermediate checkpoints, use SageMaker serverful Training Jobs with a recipe or a custom training loop such as the SageMaker Training Session APIs.

## 8. Find the Final Model Package

After the training job completes, open [SageMaker_Llama32_Price_Tuning.ipynb](./SageMaker_Llama32_Price_Tuning.ipynb) and run the model-package lookup cell.

The final package is also discoverable from:

```bash
aws sagemaker list-model-packages \
  --model-package-group-name <model-package-group> \
  --sort-by CreationTime \
  --sort-order Descending \
  --max-results 1
```

The package group and training job name are saved in:

```text
sagemaker_sft_run.json
```

## 9. Deploy and Test

Deploy the latest model package from:

1. The SageMaker console
2. The SageMaker model-package lookup in the tuning notebook
3. A deployment script using the returned package ARN

Test prompt:

```text
What does this cost to the nearest dollar?

Title: Mini Electric Air Duster Fan
Category: Electronics
Brand: Kica
Description: Ultra-compact electric air duster with adjustable speed.
Details: Compact, rechargeable, and suitable for cleaning and inflation.

Price is $
```

Expected response shape:

```text
79.00
```

Delete the endpoint after testing to stop inference billing.

## 10. Cleanup

- Stop the SageMaker Studio Jupyter app when inactive
- Delete any inference endpoints
- Delete inference endpoint configurations if no longer needed
- Keep datasets and model packages while they are needed for lineage or rollback
- Remove or archive temporary local `price-sft-data/` files if storage is limited

## Troubleshooting

### Role Cannot Assume Itself

Confirm `ROLE_ARN` points to the SageMaker execution role, including its `/service-role/` path if the role is under that path.

### Unsupported Model ID

Confirm that the model ID is available in your Region and is listed by the SageMaker model customization supported-model table.

### Dataset Registration Fails

Confirm:

- `price-sft-data/` contains all three splits
- Each file has valid JSONL records
- The execution role can access the default S3 bucket
- SageMaker AI Registry access is enabled

### Training Fails Before the First Step

Check:

- Dataset field names
- Sequence length
- Execution-role permissions
- Model EULA acceptance
- Active serverless customization quota

### Validation Loss Is Missing

Confirm `validation_dataset` was registered and passed to `SFTTrainer`. The launch script always passes the validation dataset from `price-sft-data/validation/dataset.jsonl`.
