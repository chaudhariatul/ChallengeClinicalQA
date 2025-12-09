"""
Model Evaluation Runner

This module provides functionality to evaluate AWS Bedrock models on medical QA datasets
and analyze their performance.
"""

import json
import logging
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
from bedrock_models import BedrockModelInvoker, get_available_models
from dataset_loader import DatasetLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Evaluator for running models on medical QA datasets and computing metrics.
    """
    
    def __init__(
        self,
        output_dir: str = 'evaluation_results',
        aws_region: str = 'us-east-1'
    ):
        """
        Initialize model evaluator.
        
        Args:
            output_dir: Directory to save evaluation results
            aws_region: AWS region for Bedrock
        """
        self.output_dir = output_dir
        self.invoker = BedrockModelInvoker(region_name=aws_region)
        self.dataset_loader = DatasetLoader()
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"Initialized ModelEvaluator with output_dir: {output_dir}")
    
    def extract_answer_from_response(
        self,
        response_text: str,
        num_options: int = 4
    ) -> Optional[str]:
        """
        Extract the selected answer (A, B, C, D, or E) from model response.
        
        Args:
            response_text: Model's response text
            num_options: Number of answer options (4 or 5)
            
        Returns:
            Extracted answer letter or None if not found
        """
        if not response_text:
            return None
        
        # Try to find explicit answer patterns
        patterns = [
            r'answer\s+is\s+([A-E])',
            r'correct\s+answer\s+is\s+([A-E])',
            r'select\s+([A-E])',
            r'option\s+([A-E])',
            r'\b([A-E])\b\s+is\s+correct',
            r'^\s*([A-E])\.',  # Answer at start like "A."
            r'answer:\s*([A-E])',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response_text, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()
                valid_answers = ['A', 'B', 'C', 'D', 'E'][:num_options]
                if answer in valid_answers:
                    return answer
        
        # Look for standalone letter answers
        valid_letters = ['A', 'B', 'C', 'D', 'E'][:num_options]
        for letter in valid_letters:
            # Check if letter appears prominently (not in middle of word)
            pattern = r'\b' + letter + r'\b'
            if re.search(pattern, response_text):
                return letter
        
        return None
    
    def evaluate_single_question(
        self,
        question_data: Dict[str, Any],
        model_response: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Evaluate a single question response.
        
        Args:
            question_data: Dictionary with question and correct answer
            model_response: Dictionary with model's response
            
        Returns:
            Dictionary with evaluation results
        """
        num_options = 5 if 'ope' in question_data else 4
        predicted_answer = self.extract_answer_from_response(
            model_response.get('response', ''),
            num_options=num_options
        )
        
        correct_answer = question_data['correct_answer_idx']
        is_correct = predicted_answer == correct_answer if predicted_answer else False
        
        result = {
            'id': question_data['id'],
            'question': question_data['question'],
            'correct_answer': correct_answer,
            'predicted_answer': predicted_answer,
            'is_correct': is_correct,
            'model_response': model_response.get('response', ''),
            'latency': model_response.get('latency'),
            'success': model_response.get('success', False)
        }
        
        if model_response.get('usage'):
            result['usage'] = model_response['usage']
        
        return result
    
    def run_evaluation(
        self,
        model_id: str,
        dataset_name: str = 'medbullets',
        dataset_option: str = 'op4',
        sample_size: Optional[int] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        save_results: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run evaluation on a dataset with a specific model.
        
        Args:
            model_id: Bedrock model ID
            dataset_name: Name of dataset ('medbullets' or 'jama')
            dataset_option: For medbullets, 'op4' or 'op5'
            sample_size: Number of questions to evaluate (None for all)
            system_prompt: System prompt for the model
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            enable_thinking: Enable extended thinking mode (Claude only)
            save_results: Whether to save results to file
            **kwargs: Additional model parameters
            
        Returns:
            Dictionary with evaluation metrics and results
        """
        logger.info(f"Starting evaluation: {model_id} on {dataset_name}")
        
        # Load dataset
        if dataset_name == 'medbullets':
            df = self.dataset_loader.load_medbullets(option_format=dataset_option)
        elif dataset_name == 'jama':
            df = self.dataset_loader.load_jama()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Prepare evaluation batch
        questions = self.dataset_loader.prepare_evaluation_batch(
            df,
            dataset_type=dataset_name,
            sample_size=sample_size
        )
        
        # Default system prompt if not provided
        if system_prompt is None:
            system_prompt = (
                "You are an expert medical professional. Answer the following "
                "multiple choice question by selecting the best answer. "
                "Provide your selected answer (A, B, C, D, or E) and briefly explain your reasoning."
            )
        
        # Run inference on all questions
        prompts = [q['prompt'] for q in questions]
        responses = self.invoker.batch_invoke(
            model_id=model_id,
            prompts=prompts,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            **kwargs
        )
        
        # Evaluate each response
        results = []
        for question, response in zip(questions, responses):
            result = self.evaluate_single_question(question, response)
            result['dataset'] = dataset_name
            result['model_id'] = model_id
            results.append(result)
        
        # Compute metrics
        metrics = self.compute_metrics(results)
        
        # Add metadata
        evaluation_summary = {
            'model_id': model_id,
            'dataset': dataset_name,
            'timestamp': datetime.now().isoformat(),
            'total_questions': len(questions),
            'metrics': metrics,
            'config': {
                'temperature': temperature,
                'max_tokens': max_tokens,
                'enable_thinking': enable_thinking,
                'system_prompt': system_prompt
            },
            'results': results
        }
        
        # Save results if requested
        if save_results:
            self.save_evaluation_results(evaluation_summary)
        
        logger.info(f"Evaluation complete. Accuracy: {metrics['accuracy']:.2%}")
        
        return evaluation_summary
    
    def compute_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Compute evaluation metrics from results.
        
        Args:
            results: List of evaluation results
            
        Returns:
            Dictionary with metrics
        """
        total = len(results)
        successful = sum(1 for r in results if r['success'])
        correct = sum(1 for r in results if r['is_correct'])
        has_prediction = sum(1 for r in results if r['predicted_answer'] is not None)
        
        # Compute average latency (only for successful calls)
        latencies = [r['latency'] for r in results if r['latency'] is not None]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        
        # Compute token usage if available
        total_input_tokens = 0
        total_output_tokens = 0
        for r in results:
            if 'usage' in r and r['usage']:
                total_input_tokens += r['usage'].get('input_tokens', 0)
                total_output_tokens += r['usage'].get('output_tokens', 0)
        
        metrics = {
            'accuracy': correct / total if total > 0 else 0,
            'success_rate': successful / total if total > 0 else 0,
            'answer_extraction_rate': has_prediction / total if total > 0 else 0,
            'correct_count': correct,
            'total_count': total,
            'avg_latency_seconds': avg_latency,
            'total_input_tokens': total_input_tokens,
            'total_output_tokens': total_output_tokens,
            'total_tokens': total_input_tokens + total_output_tokens
        }
        
        return metrics
    
    def save_evaluation_results(self, evaluation_summary: Dict[str, Any]):
        """
        Save evaluation results to file.
        
        Args:
            evaluation_summary: Dictionary with evaluation results
        """
        # Create filename with timestamp and model info
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_name = evaluation_summary['model_id'].replace(':', '_').replace('/', '_')
        dataset = evaluation_summary['dataset']
        filename = f"{dataset}_{model_name}_{timestamp}.json"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(evaluation_summary, f, indent=2)
        
        logger.info(f"Saved evaluation results to {filepath}")
        
        # Also save a summary CSV
        summary_csv = os.path.join(self.output_dir, 'evaluation_summary.csv')
        summary_row = {
            'timestamp': evaluation_summary['timestamp'],
            'model_id': evaluation_summary['model_id'],
            'dataset': evaluation_summary['dataset'],
            'total_questions': evaluation_summary['total_questions'],
            'accuracy': evaluation_summary['metrics']['accuracy'],
            'success_rate': evaluation_summary['metrics']['success_rate'],
            'avg_latency': evaluation_summary['metrics']['avg_latency_seconds'],
            'temperature': evaluation_summary['config']['temperature'],
            'enable_thinking': evaluation_summary['config']['enable_thinking']
        }
        
        # Append to CSV or create new
        if os.path.exists(summary_csv):
            summary_df = pd.read_csv(summary_csv)
            summary_df = pd.concat([summary_df, pd.DataFrame([summary_row])], ignore_index=True)
        else:
            summary_df = pd.DataFrame([summary_row])
        
        summary_df.to_csv(summary_csv, index=False)
        logger.info(f"Updated summary CSV: {summary_csv}")
    
    def compare_models(
        self,
        model_ids: List[str],
        dataset_name: str = 'medbullets',
        sample_size: Optional[int] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Compare multiple models on the same dataset.
        
        Args:
            model_ids: List of model IDs to compare
            dataset_name: Dataset to evaluate on
            sample_size: Number of questions to evaluate
            **kwargs: Additional evaluation parameters
            
        Returns:
            DataFrame with comparison results
        """
        logger.info(f"Comparing {len(model_ids)} models on {dataset_name}")
        
        results = []
        for model_id in model_ids:
            try:
                eval_result = self.run_evaluation(
                    model_id=model_id,
                    dataset_name=dataset_name,
                    sample_size=sample_size,
                    **kwargs
                )
                
                results.append({
                    'model_id': model_id,
                    'accuracy': eval_result['metrics']['accuracy'],
                    'success_rate': eval_result['metrics']['success_rate'],
                    'avg_latency': eval_result['metrics']['avg_latency_seconds'],
                    'total_tokens': eval_result['metrics']['total_tokens']
                })
            except Exception as e:
                logger.error(f"Failed to evaluate {model_id}: {e}")
                results.append({
                    'model_id': model_id,
                    'accuracy': None,
                    'success_rate': None,
                    'avg_latency': None,
                    'total_tokens': None,
                    'error': str(e)
                })
        
        comparison_df = pd.DataFrame(results)
        
        # Save comparison
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        comparison_file = os.path.join(
            self.output_dir,
            f"model_comparison_{dataset_name}_{timestamp}.csv"
        )
        comparison_df.to_csv(comparison_file, index=False)
        logger.info(f"Saved model comparison to {comparison_file}")
        
        return comparison_df
    
    def load_evaluation_results(self, filepath: str) -> Dict[str, Any]:
        """
        Load previously saved evaluation results.
        
        Args:
            filepath: Path to evaluation results JSON file
            
        Returns:
            Dictionary with evaluation results
        """
        with open(filepath, 'r') as f:
            results = json.load(f)
        
        logger.info(f"Loaded evaluation results from {filepath}")
        return results


def demonstrate_evaluation():
    """
    Demonstrate basic evaluation workflow.
    """
    print("Model Evaluation Demo")
    print("=" * 50)
    
    # Show available models
    models = get_available_models()
    print("\nAvailable model families:")
    for family, model_list in models.items():
        print(f"  {family}: {len(model_list)} models")
    
    print("\nTo run an evaluation:")
    print("""
    from evaluation import ModelEvaluator
    
    # Initialize evaluator
    evaluator = ModelEvaluator(output_dir='evaluation_results')
    
    # Run evaluation on a single model
    results = evaluator.run_evaluation(
        model_id='anthropic.claude-3-5-sonnet-20241022-v2:0',
        dataset_name='medbullets',
        sample_size=10,  # Start with small sample
        temperature=0.3,
        enable_thinking=True  # Enable for reasoning tasks
    )
    
    print(f"Accuracy: {results['metrics']['accuracy']:.2%}")
    
    # Compare multiple models
    model_ids = [
        'amazon.nova-lite-v1:0',
        'anthropic.claude-3-5-sonnet-20241022-v2:0',
        'mistral.mistral-large-2402-v1:0'
    ]
    
    comparison = evaluator.compare_models(
        model_ids=model_ids,
        dataset_name='medbullets',
        sample_size=10
    )
    
    print(comparison)
    """)


if __name__ == '__main__':
    demonstrate_evaluation()
