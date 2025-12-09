# Project Structure

## Overview
This repository contains tools for evaluating AWS Bedrock models on challenging medical QA datasets.

## File Organization

```
ChallengeClinicalQA/
├── README.md                    # Main repository documentation
├── QUICKSTART.md               # Quick start guide with examples
├── AWS_SETUP.md                # AWS credentials and permissions setup
├── PROJECT_STRUCTURE.md        # This file
├── requirements.txt            # Python dependencies
│
├── Core Modules:
│   ├── bedrock_models.py       # Model invocation logic
│   ├── dataset_loader.py       # Dataset loading and preparation
│   ├── evaluation.py           # Evaluation runner and metrics
│   └── test_aws_config.py      # AWS configuration testing
│
├── Examples:
│   ├── example_usage.py        # Example scripts for common tasks
│   └── benchmark.ipynb         # Interactive Jupyter notebook
│
├── Data Collection:
│   ├── jama_scraper.py         # JAMA dataset scraper
│   ├── fetch_jama_cases.py     # JAMA links updater
│   └── jama_links.json         # JAMA article URLs
│
├── Datasets:
│   └── medbullets/
│       ├── medbullets_op4.json # 4-option questions (JSON)
│       ├── medbullets_op4.csv  # 4-option questions (CSV)
│       ├── medbullets_op5.json # 5-option questions (JSON)
│       └── medbullets_op5.csv  # 5-option questions (CSV)
│
└── Results (generated):
    └── evaluation_results/
        ├── evaluation_summary.csv              # Summary of all runs
        ├── <dataset>_<model>_<timestamp>.json  # Detailed results
        └── *.png                               # Visualization plots
```

## Module Descriptions

### bedrock_models.py
**Purpose**: Unified interface for invoking AWS Bedrock models

**Key Classes**:
- `BedrockModelInvoker`: Main class for model invocation

**Key Functions**:
- `invoke_model()`: Invoke a single model
- `batch_invoke()`: Batch process multiple prompts
- `get_available_models()`: List supported models

**Supported Models**:
- Amazon Nova (Micro, Lite, Pro)
- Anthropic Claude (3.5 Sonnet, 3 Opus, 3 Sonnet, 3 Haiku)
- Mistral (7B, Mixtral 8x7B, Large, Small)

**Features**:
- Automatic payload formatting for each model family
- Extended thinking mode for Claude models
- Retry logic with exponential backoff
- Token usage tracking
- Error handling and logging

### dataset_loader.py
**Purpose**: Load and prepare medical QA datasets

**Key Classes**:
- `DatasetLoader`: Dataset loading and formatting

**Key Functions**:
- `load_medbullets()`: Load Medbullets dataset
- `load_jama()`: Load JAMA Clinical Challenge dataset
- `format_question_for_model()`: Format questions for model input
- `prepare_evaluation_batch()`: Prepare batch for evaluation
- `get_dataset_statistics()`: Compute dataset statistics

**Supported Formats**:
- JSON and CSV
- 4 or 5 answer options
- Multiple choice questions

### evaluation.py
**Purpose**: Run evaluations and compute metrics

**Key Classes**:
- `ModelEvaluator`: Main evaluation runner

**Key Functions**:
- `run_evaluation()`: Evaluate a model on a dataset
- `compare_models()`: Compare multiple models
- `compute_metrics()`: Calculate accuracy and other metrics
- `extract_answer_from_response()`: Parse model responses
- `save_evaluation_results()`: Save results to files

**Metrics Computed**:
- Accuracy
- Success rate
- Answer extraction rate
- Average latency
- Token usage

### test_aws_config.py
**Purpose**: Verify AWS configuration

**Key Functions**:
- `test_aws_configuration()`: Test credentials and Bedrock access
- `check_model_access()`: Verify model availability

**Tests Performed**:
- AWS credentials present
- Region configuration
- Bedrock client initialization
- Model invocation test
- Custom module imports

### benchmark.ipynb
**Purpose**: Interactive notebook for benchmarking

**Sections**:
1. Setup and Installation
2. AWS Configuration
3. Dataset Preparation (Medbullets, JAMA)
4. Model Configuration and Testing
5. Run Model Evaluation
6. Visualize Results
7. Advanced Evaluation
8. Analysis and Insights

**Included Visualizations**:
- Accuracy comparison bar chart
- Latency vs accuracy scatter plot
- Token usage analysis
- Performance history over runs

### example_usage.py
**Purpose**: Example scripts demonstrating common use cases

**Examples Included**:
1. Basic model invocation
2. Compare model families
3. Load and prepare dataset
4. Run evaluation on sample
5. Compare multiple models
6. Claude with extended thinking
7. Batch processing
8. Custom answer extraction

## Workflow

### Basic Evaluation Workflow

1. **Setup**:
   ```bash
   pip install -r requirements.txt
   export AWS_ACCESS_KEY_ID="your-key"
   export AWS_SECRET_ACCESS_KEY="your-secret"
   python test_aws_config.py
   ```

2. **Load Dataset**:
   ```python
   from dataset_loader import DatasetLoader
   loader = DatasetLoader()
   df = loader.load_medbullets()
   ```

3. **Run Evaluation**:
   ```python
   from evaluation import ModelEvaluator
   evaluator = ModelEvaluator()
   results = evaluator.run_evaluation(
       model_id='amazon.nova-lite-v1:0',
       dataset_name='medbullets',
       sample_size=10
   )
   ```

4. **Analyze Results**:
   ```python
   print(f"Accuracy: {results['metrics']['accuracy']:.2%}")
   ```

### Advanced Workflow

1. **Compare Multiple Models**:
   ```python
   models = ['amazon.nova-lite-v1:0', 'anthropic.claude-3-haiku-20240307-v1:0']
   comparison = evaluator.compare_models(models, 'medbullets', sample_size=10)
   ```

2. **Use Extended Thinking**:
   ```python
   results = evaluator.run_evaluation(
       model_id='anthropic.claude-3-5-sonnet-20241022-v2:0',
       dataset_name='medbullets',
       enable_thinking=True
   )
   ```

3. **Visualize Results**:
   - Run `benchmark.ipynb` for interactive visualizations
   - Check `evaluation_results/` for saved plots

## Dependencies

### Required Python Packages
- `boto3` - AWS SDK for Python
- `botocore` - AWS core functionality
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `matplotlib` - Plotting
- `seaborn` - Statistical visualizations
- `jupyter` - Interactive notebooks
- `tqdm` - Progress bars

### For Data Collection
- `cloudscraper` - Web scraping (JAMA)
- `beautifulsoup4` - HTML parsing

## AWS Requirements

### IAM Permissions
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": "*"
    }
  ]
}
```

### Model Access
Enable access in AWS Bedrock Console:
- Amazon Nova models
- Anthropic Claude models
- Mistral models

### Supported Regions
- us-east-1 (recommended)
- us-west-2
- ap-southeast-1
- ap-northeast-1
- eu-central-1

## Output Files

### evaluation_results/
- `evaluation_summary.csv`: Summary of all evaluations
- `<dataset>_<model>_<timestamp>.json`: Detailed results for each run
- `accuracy_comparison.png`: Bar chart comparing model accuracy
- `latency_vs_accuracy.png`: Scatter plot of performance trade-offs
- `token_usage.png`: Token usage analysis
- `performance_history.png`: Performance over multiple runs

### Generated Data
- `jama_raw.json`: JAMA dataset (after scraping)
- `jama_raw.csv`: JAMA dataset CSV format
- `jama_links_updated.json`: Updated JAMA links

## Best Practices

### For Evaluation
1. Start with small samples (`sample_size=10`)
2. Use lower temperature (0.2-0.3) for consistent answers
3. Enable extended thinking for complex reasoning tasks
4. Monitor costs before running full evaluations
5. Save results for later analysis

### For Cost Management
1. Test with smaller models first (Nova Micro, Claude Haiku)
2. Use `delay_between_calls` to avoid throttling
3. Set billing alerts in AWS Console
4. Estimate costs before full dataset evaluation

### For Reproducibility
1. Set random seeds in dataset sampling
2. Use consistent temperature and parameters
3. Save configuration in results
4. Document model versions used

## Troubleshooting

### Common Issues
1. **NoCredentialsError**: Set AWS environment variables
2. **AccessDeniedException**: Enable model access in Bedrock console
3. **ThrottlingException**: Add delays between requests
4. **Low accuracy**: Try lower temperature or better model
5. **Import errors**: Install dependencies with `pip install -r requirements.txt`

### Debug Steps
1. Run `python test_aws_config.py` to verify setup
2. Check AWS CloudTrail logs for detailed errors
3. Verify model availability in your region
4. Test with minimal examples before full evaluation

## Documentation

- **README.md**: Main documentation and overview
- **QUICKSTART.md**: Quick start guide with examples
- **AWS_SETUP.md**: Detailed AWS configuration guide
- **This file**: Project structure and organization

## Citation

If you use this code, please cite the original paper:
```bibtex
@inproceedings{chen-etal-2025-benchmarking,
    title = "Benchmarking Large Language Models on Answering and Explaining Challenging Medical Questions",
    author = "Chen, Hanjie and Fang, Zhouxiang and Singla, Yash and Dredze, Mark",
    booktitle = "Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)",
    year = "2025",
    pages = "3563--3599"
}
```

## License

See the main repository for license information.

## Support

For issues or questions:
1. Check documentation files (README.md, QUICKSTART.md, AWS_SETUP.md)
2. Review example_usage.py for code examples
3. Run test_aws_config.py to verify configuration
4. Check AWS Bedrock documentation for model-specific issues
