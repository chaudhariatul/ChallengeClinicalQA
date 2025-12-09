"""
Example Usage Script

This script demonstrates how to use the AWS Bedrock model evaluation tools.
Uncomment sections as needed for your use case.
"""

# =============================================================================
# Example 1: Basic Model Invocation
# =============================================================================

def example_1_basic_invocation():
    """Invoke a single model with a simple prompt."""
    from bedrock_models import BedrockModelInvoker
    
    # Initialize invoker
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    # Invoke model
    response = invoker.invoke_model(
        model_id='amazon.nova-lite-v1:0',
        prompt='What are the main functions of the liver?',
        system_prompt='You are a medical expert.',
        temperature=0.7,
        max_tokens=500
    )
    
    if response['success']:
        print(f"Response: {response['response']}")
        print(f"Latency: {response['latency']:.2f}s")
        print(f"Tokens: {response['usage']}")
    else:
        print(f"Error: {response.get('error')}")


# =============================================================================
# Example 2: Compare Model Families
# =============================================================================

def example_2_compare_models():
    """Compare different model families on the same question."""
    from bedrock_models import BedrockModelInvoker
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    question = "A 45-year-old patient presents with acute chest pain. What are the key differential diagnoses?"
    
    models = [
        'amazon.nova-micro-v1:0',
        'anthropic.claude-3-haiku-20240307-v1:0',
        'mistral.mistral-7b-instruct-v0:2'
    ]
    
    print("Comparing models on medical question:")
    print("=" * 80)
    
    for model_id in models:
        response = invoker.invoke_model(
            model_id=model_id,
            prompt=question,
            temperature=0.3,
            max_tokens=300
        )
        
        if response['success']:
            print(f"\n{model_id}:")
            print(f"Response: {response['response'][:200]}...")
            print(f"Latency: {response['latency']:.2f}s")
        else:
            print(f"\n{model_id}: Failed - {response.get('error')}")


# =============================================================================
# Example 3: Load and Prepare Dataset
# =============================================================================

def example_3_load_dataset():
    """Load and explore the Medbullets dataset."""
    from dataset_loader import DatasetLoader
    
    # Initialize loader
    loader = DatasetLoader()
    
    # Load Medbullets dataset
    df = loader.load_medbullets(option_format='op4')
    
    print(f"Loaded {len(df)} questions")
    print(f"\nColumns: {list(df.columns)}")
    
    # Get statistics
    stats = loader.get_dataset_statistics(df, 'medbullets')
    print(f"\nStatistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Format a sample question
    sample = df.iloc[0]
    prompt = loader.format_question_for_model(sample, 'medbullets')
    
    print(f"\nSample formatted question:")
    print("=" * 80)
    print(prompt)
    print("=" * 80)
    print(f"Correct answer: {sample['answer_idx']}")


# =============================================================================
# Example 4: Run Evaluation on Sample
# =============================================================================

def example_4_run_evaluation():
    """Run a complete evaluation on a small sample."""
    from evaluation import ModelEvaluator
    
    # Initialize evaluator
    evaluator = ModelEvaluator(
        output_dir='evaluation_results',
        aws_region='us-east-1'
    )
    
    # Run evaluation on 10 questions
    print("Running evaluation on 10 sample questions...")
    
    results = evaluator.run_evaluation(
        model_id='amazon.nova-lite-v1:0',
        dataset_name='medbullets',
        sample_size=10,
        temperature=0.3,
        max_tokens=500,
        save_results=True
    )
    
    # Print results
    print("\nEvaluation Results:")
    print("=" * 80)
    metrics = results['metrics']
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Success Rate: {metrics['success_rate']:.2%}")
    print(f"Answer Extraction Rate: {metrics['answer_extraction_rate']:.2%}")
    print(f"Average Latency: {metrics['avg_latency_seconds']:.2f}s")
    print(f"Total Tokens: {metrics['total_tokens']}")
    print(f"Correct: {metrics['correct_count']}/{metrics['total_count']}")


# =============================================================================
# Example 5: Compare Multiple Models
# =============================================================================

def example_5_compare_evaluations():
    """Compare multiple models on the same dataset."""
    from evaluation import ModelEvaluator
    
    evaluator = ModelEvaluator(output_dir='evaluation_results')
    
    # Define models to compare
    models = [
        'amazon.nova-micro-v1:0',
        'amazon.nova-lite-v1:0',
        'anthropic.claude-3-haiku-20240307-v1:0'
    ]
    
    print("Comparing models on Medbullets dataset...")
    print("This may take several minutes...\n")
    
    comparison = evaluator.compare_models(
        model_ids=models,
        dataset_name='medbullets',
        sample_size=10,
        temperature=0.3,
        max_tokens=500
    )
    
    print("\nComparison Results:")
    print("=" * 80)
    print(comparison.to_string(index=False))


# =============================================================================
# Example 6: Claude with Extended Thinking
# =============================================================================

def example_6_claude_thinking():
    """Use Claude with extended thinking mode for better reasoning."""
    from evaluation import ModelEvaluator
    
    evaluator = ModelEvaluator()
    
    claude_model = 'anthropic.claude-3-5-sonnet-20241022-v2:0'
    
    print("Evaluating Claude WITHOUT extended thinking...")
    results_no_thinking = evaluator.run_evaluation(
        model_id=claude_model,
        dataset_name='medbullets',
        sample_size=10,
        temperature=0.3,
        enable_thinking=False
    )
    
    print("\nEvaluating Claude WITH extended thinking...")
    results_with_thinking = evaluator.run_evaluation(
        model_id=claude_model,
        dataset_name='medbullets',
        sample_size=10,
        temperature=0.3,
        enable_thinking=True
    )
    
    print("\nComparison:")
    print("=" * 80)
    print(f"Without thinking: {results_no_thinking['metrics']['accuracy']:.2%} accuracy")
    print(f"With thinking:    {results_with_thinking['metrics']['accuracy']:.2%} accuracy")
    print(f"Improvement:      {(results_with_thinking['metrics']['accuracy'] - results_no_thinking['metrics']['accuracy']):.2%}")


# =============================================================================
# Example 7: Batch Processing
# =============================================================================

def example_7_batch_processing():
    """Process multiple prompts in batch."""
    from bedrock_models import BedrockModelInvoker
    
    invoker = BedrockModelInvoker()
    
    # Multiple medical questions
    questions = [
        "What is the mechanism of action of aspirin?",
        "Describe the cardiac conduction system.",
        "What are the stages of wound healing?",
        "Explain the renin-angiotensin-aldosterone system.",
        "What is the pathophysiology of diabetes mellitus type 2?"
    ]
    
    print("Processing batch of questions...")
    
    responses = invoker.batch_invoke(
        model_id='amazon.nova-lite-v1:0',
        prompts=questions,
        system_prompt='Provide concise medical explanations.',
        temperature=0.3,
        max_tokens=200,
        delay_between_calls=0.5
    )
    
    # Display results
    print("\nBatch Results:")
    print("=" * 80)
    for i, (question, response) in enumerate(zip(questions, responses), 1):
        print(f"\nQ{i}: {question}")
        if response['success']:
            print(f"A{i}: {response['response'][:150]}...")
        else:
            print(f"A{i}: Failed - {response.get('error')}")


# =============================================================================
# Example 8: Custom Answer Extraction
# =============================================================================

def example_8_custom_extraction():
    """Test answer extraction logic."""
    from evaluation import ModelEvaluator
    
    evaluator = ModelEvaluator()
    
    # Test responses
    test_responses = [
        "The correct answer is A because...",
        "Based on the clinical presentation, I would select option B.",
        "C. This is the most appropriate diagnosis.",
        "Answer: D",
        "I believe the answer is E due to..."
    ]
    
    print("Testing answer extraction:")
    print("=" * 80)
    for response in test_responses:
        extracted = evaluator.extract_answer_from_response(response, num_options=5)
        print(f"Response: {response[:50]}...")
        print(f"Extracted: {extracted}\n")


# =============================================================================
# Main Function
# =============================================================================

def main():
    """Run selected examples."""
    import sys
    
    examples = {
        '1': ('Basic Model Invocation', example_1_basic_invocation),
        '2': ('Compare Model Families', example_2_compare_models),
        '3': ('Load and Prepare Dataset', example_3_load_dataset),
        '4': ('Run Evaluation on Sample', example_4_run_evaluation),
        '5': ('Compare Multiple Models', example_5_compare_evaluations),
        '6': ('Claude with Extended Thinking', example_6_claude_thinking),
        '7': ('Batch Processing', example_7_batch_processing),
        '8': ('Custom Answer Extraction', example_8_custom_extraction),
    }
    
    print("\nAWS Bedrock Model Evaluation - Example Usage")
    print("=" * 80)
    print("\nAvailable examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    print("\nUsage:")
    print(f"  python {sys.argv[0]} <example_number>")
    print(f"  Example: python {sys.argv[0]} 1")
    print("\nNote: Ensure AWS credentials are configured before running examples.")
    print("See AWS_SETUP.md for configuration instructions.")
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
        if choice in examples:
            name, func = examples[choice]
            print(f"\n{'=' * 80}")
            print(f"Running Example {choice}: {name}")
            print('=' * 80)
            try:
                func()
            except Exception as e:
                print(f"\nError running example: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"\nInvalid example number: {choice}")
            print(f"Choose from: {', '.join(examples.keys())}")


if __name__ == '__main__':
    main()
