# Quick Reference Card

## One-Liner Commands

### Setup
```bash
# Install all dependencies
pip install -r requirements.txt

# Test AWS configuration
python test_aws_config.py

# Check available models
python -c "from bedrock_models import get_available_models; import json; print(json.dumps(get_available_models(), indent=2))"
```

### Run Evaluations
```bash
# Single model evaluation
python -c "from evaluation import ModelEvaluator; e = ModelEvaluator(); r = e.run_evaluation('amazon.nova-lite-v1:0', 'medbullets', sample_size=10); print(f\"Accuracy: {r['metrics']['accuracy']:.2%}\")"

# Compare models
python -c "from evaluation import ModelEvaluator; e = ModelEvaluator(); c = e.compare_models(['amazon.nova-micro-v1:0', 'amazon.nova-lite-v1:0'], 'medbullets', sample_size=10); print(c)"

# Run with thinking mode
python -c "from evaluation import ModelEvaluator; e = ModelEvaluator(); r = e.run_evaluation('anthropic.claude-3-5-sonnet-20241022-v2:0', 'medbullets', sample_size=10, enable_thinking=True); print(f\"Accuracy: {r['metrics']['accuracy']:.2%}\")"
```

### Examples
```bash
# Run specific example
python example_usage.py 1  # Basic invocation
python example_usage.py 2  # Compare models
python example_usage.py 3  # Load dataset
python example_usage.py 4  # Run evaluation
```

## Code Snippets

### Basic Model Invocation
```python
from bedrock_models import BedrockModelInvoker

invoker = BedrockModelInvoker(region_name='us-east-1')
response = invoker.invoke_model(
    model_id='amazon.nova-lite-v1:0',
    prompt='Your question here',
    temperature=0.3,
    max_tokens=500
)

if response['success']:
    print(response['response'])
```

### Load and Format Dataset
```python
from dataset_loader import DatasetLoader

loader = DatasetLoader()
df = loader.load_medbullets(option_format='op4')
batch = loader.prepare_evaluation_batch(df, 'medbullets', sample_size=10)
```

### Run Evaluation
```python
from evaluation import ModelEvaluator

evaluator = ModelEvaluator(output_dir='evaluation_results')
results = evaluator.run_evaluation(
    model_id='amazon.nova-lite-v1:0',
    dataset_name='medbullets',
    sample_size=10,
    temperature=0.3
)

print(f"Accuracy: {results['metrics']['accuracy']:.2%}")
```

### Compare Multiple Models
```python
from evaluation import ModelEvaluator

evaluator = ModelEvaluator()
models = [
    'amazon.nova-micro-v1:0',
    'amazon.nova-lite-v1:0',
    'anthropic.claude-3-haiku-20240307-v1:0'
]

comparison = evaluator.compare_models(
    model_ids=models,
    dataset_name='medbullets',
    sample_size=10
)

print(comparison)
```

### Extended Thinking (Claude)
```python
from evaluation import ModelEvaluator

evaluator = ModelEvaluator()
results = evaluator.run_evaluation(
    model_id='anthropic.claude-3-5-sonnet-20241022-v2:0',
    dataset_name='medbullets',
    sample_size=10,
    enable_thinking=True  # Enable extended thinking
)
```

### Batch Processing
```python
from bedrock_models import BedrockModelInvoker

invoker = BedrockModelInvoker()
questions = ["Question 1", "Question 2", "Question 3"]

responses = invoker.batch_invoke(
    model_id='amazon.nova-lite-v1:0',
    prompts=questions,
    temperature=0.3,
    delay_between_calls=0.5
)

for q, r in zip(questions, responses):
    if r['success']:
        print(f"Q: {q}\nA: {r['response']}\n")
```

## Model IDs Reference

### Amazon Nova
```
amazon.nova-micro-v1:0    # Smallest, fastest
amazon.nova-lite-v1:0     # Balanced
amazon.nova-pro-v1:0      # Most capable
```

### Anthropic Claude
```
anthropic.claude-3-haiku-20240307-v1:0        # Fast, efficient
anthropic.claude-3-sonnet-20240229-v1:0       # Balanced
anthropic.claude-3-5-sonnet-20241022-v2:0     # Latest, best
anthropic.claude-3-opus-20240229-v1:0         # Most capable
```

### Mistral
```
mistral.mistral-7b-instruct-v0:2      # Lightweight
mistral.mistral-small-2402-v1:0       # Balanced
mistral.mixtral-8x7b-instruct-v0:1    # Mixture of experts
mistral.mistral-large-2402-v1:0       # Most capable
```

## Common Parameters

### Temperature
- `0.0-0.3`: Deterministic, consistent (recommended for medical QA)
- `0.4-0.7`: Balanced
- `0.8-1.0`: Creative, diverse

### Max Tokens
- `100-300`: Short answers
- `500-1000`: Detailed explanations (recommended)
- `2000+`: Very detailed

### Sample Size
- `10`: Quick testing
- `50-100`: Validation
- `None`: Full dataset

## File Locations

### Results
```
evaluation_results/
├── evaluation_summary.csv              # All runs
├── medbullets_<model>_<time>.json     # Detailed results
├── accuracy_comparison.png             # Visualizations
├── latency_vs_accuracy.png
└── token_usage.png
```

### Datasets
```
medbullets/
├── medbullets_op4.json    # 4 options
└── medbullets_op5.json    # 5 options

jama_raw.json              # After scraping
```

## AWS Configuration

### Environment Variables
```bash
export AWS_ACCESS_KEY_ID="your-key"
export AWS_SECRET_ACCESS_KEY="your-secret"
export AWS_DEFAULT_REGION="us-east-1"
```

### Required Permissions
```json
{
  "Action": [
    "bedrock:InvokeModel",
    "bedrock:InvokeModelWithResponseStream"
  ]
}
```

## Troubleshooting

### Error: NoCredentialsError
```bash
# Set AWS credentials
export AWS_ACCESS_KEY_ID="your-key"
export AWS_SECRET_ACCESS_KEY="your-secret"
```

### Error: AccessDeniedException
1. Go to AWS Bedrock Console
2. Enable model access
3. Verify IAM permissions

### Error: ThrottlingException
```python
# Add delays between calls
invoker.batch_invoke(..., delay_between_calls=1.0)
```

### Error: Low Accuracy
- Use lower temperature (0.2-0.3)
- Enable thinking mode for Claude
- Try more capable model

## Cost Estimation

### Per 1,000 Tokens (Input/Output)
```
Nova Micro:  $0.035 / $0.14
Nova Lite:   $0.06  / $0.24
Nova Pro:    $0.80  / $3.20

Claude Haiku:  $0.25  / $1.25  (per 1M)
Claude Sonnet: $3.00  / $15.00 (per 1M)
Claude Opus:   $15.00 / $75.00 (per 1M)

Mistral 7B:    $0.15  / $0.20  (per 1M)
Mistral Large: $4.00  / $12.00 (per 1M)
```

### Full Dataset (~1,500 questions)
```
Nova Micro:    $1-2
Nova Lite:     $2-4
Claude Haiku:  $5-10
Claude Sonnet: $15-25
Claude Opus:   $50-75
```

## Quick Links

- **Getting Started**: QUICKSTART.md
- **AWS Setup**: AWS_SETUP.md
- **Project Structure**: PROJECT_STRUCTURE.md
- **Main Docs**: README.md

## Support

1. Test configuration: `python test_aws_config.py`
2. Check examples: `python example_usage.py`
3. Run notebook: `jupyter notebook benchmark.ipynb`
4. Review docs: `cat QUICKSTART.md`
