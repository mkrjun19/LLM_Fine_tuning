# Llama 3.2 Price Fine-Tuning on SageMaker Studio

This workspace prepares `output.jsonl` for SageMaker serverless SFT and launches LoRA fine-tuning of Llama 3.2 3B Instruct.

## 1. Open SageMaker Studio

Use one of these supported regions:

- `us-east-1`
- `us-west-2`
- `eu-west-1`
- `ap-northeast-1`

Clone this repository into SageMaker Studio JupyterLab.

## 2. Install dependencies

Open a notebook or Studio terminal:

```bash
python -m pip install -r requirements.txt
```

## 3. Prepare the dataset

The source dataset already uses SageMaker's required `prompt`/`completion` JSONL shape:

```json
{"prompt":"What does this cost...","completion":"64.00"}
```

Run:

```bash
python prepare_sft_dataset.py
```

This creates a deterministic 18,000/1,000/1,000 split in `price-sft-data/`.

To keep custom counts:

```bash
python prepare_sft_dataset.py \
  --train-count 18000 \
  --validation-count 1000 \
  --test-count 1000 \
  --seed 42
```

## 4. Verify Studio IAM access

Your Studio execution role needs:

- SageMaker training and model-package permissions
- S3 read/write access to SageMaker's default bucket
- AI Registry dataset access

Do not continue until the role can create SageMaker training and model-package resources.

## 5. Launch training

From Studio's terminal:

```bash
python launch_sft_training.py
```

This script:

1. Uploads train, validation, and test JSONL files to S3
2. Registers the three datasets
3. Creates or reuses the model package group
4. Launches serverless LoRA SFT
5. Writes `sagemaker_sft_run.json`

The default hyperparameters map to the Colab notebook:

| Setting | Value |
|---|---:|
| `global_batch_size` | 32 |
| `max_epochs` | 1 |
| `learning_rate` | 0.0001 |
| `lr_warmup_steps_ratio` | 0.01 |
| `lora_rank` | 32 |
| `lora_alpha` | 64 |
| `dataset_max_len` | 512 |

The SageMaker serverless trainer manages the LoRA setup and does not use local `bitsandbytes`.

## 6. Monitor training

```bash
python monitor_sft_training.py
```

For a known job:

```bash
python monitor_sft_training.py --job-name <training-job-name>
```

You can also monitor the job in the SageMaker console. Do not launch another serverless customization job while this job is running.

## 7. Confirm completion

The monitor exits successfully only after SageMaker reports `Completed`.

The tuned model is published into the model package group named in `sagemaker_sft_run.json`.

Use the SageMaker console or the model-package API to locate the latest package and deploy it. This repository's deployment section is provided by `SageMaker_Llama32_Price_Tuning.ipynb`.


#prepare_sft_dataset

output.jsonl

Original dataset

Read JSONL records

Read line by line

Validate records

Check JSON, keys, data types and empty values

Check dataset size

Ensure enough records are available

Shuffle records

Random seed = 42

Split dataset

Train / Validation / Test

Train
18K


Validation
1K


Test
1K



Save SageMaker SFT datasets

Three separate dataset.jsonl files


#lauch_sft_training


Prepared JSONL dataset

Created by your previous Python script

Upload datasets to Amazon S3

Train, validation and test files

Register datasets in SageMaker

Create SageMaker dataset resources

Create Model Package Group

Organize model versions

Configure SFTTrainer

Llama 3.2 3B + LoRA + hyperparameters

Launch SageMaker training job

Training runs on AWS infrastructure

Save job configuration

sagemaker_sft_run.json