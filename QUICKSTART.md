# Quick Start Guide: AWS Bedrock Model Evaluation

This guide will help you quickly start evaluating AWS Bedrock models on medical QA datasets.

## Quick Setup (5 minutes)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure AWS Credentials

Set environment variables (replace with your credentials):

```bash
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"
```

See [AWS_SETUP.md](AWS_SETUP.md) for detailed configuration options.

### 3. Enable Model Access

1. Go to AWS Bedrock Console
2. Click "Model access" → "Manage model access"
3. Select models you want to use
4. Click "Request model access"

### 4. Test Configuration

```python
python -c "
from bedrock_models import BedrockModelInvoker
invoker = BedrockModelInvoker()
response = invoker.invoke_model(
    model_id='amazon.nova-micro-v1:0',
    prompt='What is the capital of France?',
    max_tokens=50
)
print('Success!' if response['success'] else 'Failed')
print(response.get('response', response.get('error')))
"
```

## Quick Evaluation Examples

### Example 1: Evaluate Single Model on Sample

```python
from evaluation import ModelEvaluator

# Initialize evaluator
evaluator = ModelEvaluator()

# Run evaluation on 10 questions
results = evaluator.run_evaluation(
    model_id='amazon.nova-lite-v1:0',
    dataset_name='medbullets',
    sample_size=10,
    temperature=0.3
)

print(f"Accuracy: {results['metrics']['accuracy']:.2%}")
```

### Example 2: Compare Multiple Models

```python
from evaluation import ModelEvaluator

evaluator = ModelEvaluator()

models = [
    'amazon.nova-micro-v1:0',
    'amazon.nova-lite-v1:0',
    'anthropic.claude-3-haiku-20240307-v1:0',
]

comparison = evaluator.compare_models(
    model_ids=models,
    dataset_name='medbullets',
    sample_size=10
)

print(comparison)
```

### Example 3: Use Extended Thinking (Claude Models)

```python
from evaluation import ModelEvaluator

evaluator = ModelEvaluator()

# Enable thinking for better reasoning
results = evaluator.run_evaluation(
    model_id='anthropic.claude-3-5-sonnet-20241022-v2:0',
    dataset_name='medbullets',
    sample_size=10,
    temperature=0.3,
    enable_thinking=True  # Extended thinking mode
)

print(f"Accuracy with thinking: {results['metrics']['accuracy']:.2%}")
```

### Example 4: Custom Model Parameters

```python
from bedrock_models import BedrockModelInvoker

invoker = BedrockModelInvoker(region_name='us-east-1')

# Invoke with custom parameters
response = invoker.invoke_model(
    model_id='mistral.mistral-large-2402-v1:0',
    prompt="A 65-year-old patient presents with chest pain. What are the differential diagnoses?",
    system_prompt="You are an expert cardiologist.",
    temperature=0.2,  # Lower temperature for consistency
    max_tokens=1000,
    top_p=0.95
)

if response['success']:
    print(response['response'])
    print(f"\nLatency: {response['latency']:.2f}s")
    print(f"Tokens: {response['usage']}")
```

## Using the Jupyter Notebook

### Launch Jupyter

```bash
jupyter notebook benchmark.ipynb
```

Or with JupyterLab:

```bash
jupyter lab benchmark.ipynb
```

### Notebook Contents

The `benchmark.ipynb` notebook includes:
1. **Setup**: Installation and AWS configuration
2. **Dataset Loading**: Load Medbullets and JAMA datasets
3. **Model Testing**: Test individual model invocations
4. **Evaluation**: Run evaluations and comparisons
5. **Visualization**: Plot accuracy, latency, and token usage
6. **Analysis**: Detailed error analysis and insights

### Quick Run in Notebook

Execute all cells or run step by step:
- **Shift + Enter**: Run current cell and move to next
- **Ctrl + Enter**: Run current cell and stay
- **Cell → Run All**: Execute entire notebook

## Dataset Information

### Medbullets (Included)

- **Location**: `medbullets/` directory
- **Format**: JSON and CSV
- **Questions**: ~1,500 challenging medical questions
- **Options**: 4 or 5 answer choices
- **Ready to use**: No additional setup needed

### JAMA Clinical Challenge (Download Required)

1. **Check if downloaded**:
   ```bash
   ls jama_raw.json
   ```

2. **Download dataset**:
   ```bash
   python jama_scraper.py
   ```
   *Requires JAMA subscription or institutional access*

3. **Use in evaluation**:
   ```python
   evaluator.run_evaluation(
       model_id='amazon.nova-lite-v1:0',
       dataset_name='jama',  # Use JAMA instead of medbullets
       sample_size=10
   )
   ```

## Available Models

### Amazon Nova Models
- `amazon.nova-micro-v1:0` - Smallest, fastest, lowest cost
- `amazon.nova-lite-v1:0` - Balanced performance
- `amazon.nova-pro-v1:0` - Highest accuracy

### Anthropic Claude Models
- `anthropic.claude-3-haiku-20240307-v1:0` - Fast, cost-effective
- `anthropic.claude-3-sonnet-20240229-v1:0` - Balanced
- `anthropic.claude-3-5-sonnet-20241022-v2:0` - Latest, best reasoning
- `anthropic.claude-3-opus-20240229-v1:0` - Most capable

### Mistral Models
- `mistral.mistral-7b-instruct-v0:2` - Fast, lightweight
- `mistral.mistral-small-2402-v1:0` - Balanced
- `mistral.mixtral-8x7b-instruct-v0:1` - Mixture of experts
- `mistral.mistral-large-2402-v1:0` - Most capable

*Note: Model availability varies by AWS region. Check Bedrock console for your region.*

## Understanding Results

### Metrics Explained

- **Accuracy**: % of questions answered correctly
- **Success Rate**: % of API calls that succeeded
- **Answer Extraction Rate**: % of responses where answer was extracted
- **Avg Latency**: Average time per question (seconds)
- **Total Tokens**: Sum of input + output tokens

### Result Files

All results are saved in `evaluation_results/` directory:

```
evaluation_results/
├── evaluation_summary.csv          # Summary of all runs
├── medbullets_model_timestamp.json # Detailed results
├── accuracy_comparison.png         # Visualization
├── latency_vs_accuracy.png        # Performance plot
└── token_usage.png                # Cost analysis
```

### Reading Detailed Results

```python
import json

# Load detailed results
with open('evaluation_results/medbullets_amazon.nova-lite_20240101_120000.json', 'r') as f:
    results = json.load(f)

# Access metrics
print(f"Accuracy: {results['metrics']['accuracy']:.2%}")

# View individual questions
for item in results['results']:
    if not item['is_correct']:
        print(f"Question: {item['question']}")
        print(f"Predicted: {item['predicted_answer']}")
        print(f"Correct: {item['correct_answer']}")
        print("-" * 80)
```

## Common Parameters

### Temperature
- **0.0-0.3**: Deterministic, consistent (recommended for QA)
- **0.4-0.7**: Balanced creativity and consistency
- **0.8-1.0**: Creative, diverse (not recommended for medical QA)

### Max Tokens
- **100-300**: Short answers
- **500-1000**: Detailed explanations (recommended)
- **2000+**: Very detailed, may increase cost

### Enable Thinking (Claude only)
- **False**: Standard mode, faster
- **True**: Extended thinking, better reasoning on complex questions

## Tips for Best Results

1. **Start Small**: Use `sample_size=10` for testing
2. **Use Low Temperature**: 0.2-0.3 for consistent medical answers
3. **Enable Thinking**: For Claude models on complex questions
4. **Monitor Costs**: Start with cheaper models (Nova Micro, Claude Haiku)
5. **Save Results**: Always set `save_results=True` for analysis
6. **Add Delays**: Use `delay_between_calls=0.5` to avoid throttling

## Troubleshooting

### "NoCredentialsError"
→ Set AWS credentials (see step 2 above)

### "AccessDeniedException"
→ Enable model access in Bedrock console

### "ThrottlingException"
→ Add delays: `delay_between_calls=1.0`

### "ResourceNotFoundException"
→ Model not available in your region

### Low Accuracy
→ Try lower temperature, enable thinking, or use better model

For detailed troubleshooting, see [AWS_SETUP.md](AWS_SETUP.md).

## Cost Estimation

Approximate cost for 10 questions:
- **Nova Micro**: $0.01
- **Nova Lite**: $0.02
- **Claude Haiku**: $0.05
- **Claude Sonnet**: $0.10
- **Claude Opus**: $0.30

Full Medbullets evaluation (~1,500 questions):
- **Nova Micro**: $1-2
- **Nova Lite**: $2-4
- **Claude Haiku**: $5-10
- **Claude Sonnet**: $15-25
- **Claude Opus**: $50-75

Always start with small samples to estimate costs!

## Next Steps

1. ✓ Complete setup and test configuration
2. ✓ Run evaluation on small sample
3. ✓ Review results and visualizations
4. ✓ Compare multiple models
5. ✓ Evaluate on full dataset
6. ✓ Analyze cost vs. performance trade-offs
7. ✓ Share results and insights

## Need Help?

- **AWS Setup Issues**: See [AWS_SETUP.md](AWS_SETUP.md)
- **Code Examples**: Check `bedrock_models.py` docstrings
- **Dataset Questions**: See `dataset_loader.py` documentation
- **Evaluation Help**: Review `evaluation.py` comments

Happy evaluating! 🚀
