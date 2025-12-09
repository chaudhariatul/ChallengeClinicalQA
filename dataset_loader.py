"""
Dataset Loader Module

This module provides functions to load and prepare the Medbullets and JAMA Clinical
Challenge datasets for model evaluation.
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Loader for medical QA datasets including Medbullets and JAMA Clinical Challenge.
    """
    
    def __init__(self, data_dir: str = '.'):
        """
        Initialize dataset loader.
        
        Args:
            data_dir: Base directory containing dataset files
        """
        self.data_dir = data_dir
        self.medbullets_dir = os.path.join(data_dir, 'medbullets')
        logger.info(f"Initialized DatasetLoader with data_dir: {data_dir}")
    
    def load_medbullets(
        self, 
        option_format: str = 'op4',
        file_format: str = 'json'
    ) -> pd.DataFrame:
        """
        Load Medbullets dataset.
        
        Args:
            option_format: Option format ('op4' for 4 options, 'op5' for 5 options)
            file_format: File format to load ('json' or 'csv')
            
        Returns:
            DataFrame with Medbullets questions
            
        Raises:
            FileNotFoundError: If dataset file doesn't exist
            ValueError: If invalid option_format or file_format
        """
        if option_format not in ['op4', 'op5']:
            raise ValueError(f"Invalid option_format: {option_format}. Must be 'op4' or 'op5'")
        
        if file_format not in ['json', 'csv']:
            raise ValueError(f"Invalid file_format: {file_format}. Must be 'json' or 'csv'")
        
        filename = f"medbullets_{option_format}.{file_format}"
        filepath = os.path.join(self.medbullets_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Medbullets dataset not found at {filepath}. "
                f"Please ensure the dataset is downloaded."
            )
        
        logger.info(f"Loading Medbullets dataset from {filepath}")
        
        if file_format == 'json':
            df = pd.read_json(filepath, orient='records')
        else:
            df = pd.read_csv(filepath)
        
        logger.info(f"Loaded {len(df)} questions from Medbullets ({option_format})")
        
        return df
    
    def load_jama(
        self,
        file_format: str = 'json',
        filename: str = 'jama_raw'
    ) -> pd.DataFrame:
        """
        Load JAMA Clinical Challenge dataset.
        
        Args:
            file_format: File format to load ('json' or 'csv')
            filename: Base filename without extension (default: 'jama_raw')
            
        Returns:
            DataFrame with JAMA questions
            
        Raises:
            FileNotFoundError: If dataset file doesn't exist
        """
        if file_format not in ['json', 'csv']:
            raise ValueError(f"Invalid file_format: {file_format}. Must be 'json' or 'csv'")
        
        full_filename = f"{filename}.{file_format}"
        filepath = os.path.join(self.data_dir, full_filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"JAMA dataset not found at {filepath}. "
                f"Please run 'python jama_scraper.py' to download the dataset."
            )
        
        logger.info(f"Loading JAMA dataset from {filepath}")
        
        if file_format == 'json':
            df = pd.read_json(filepath, orient='records')
        else:
            df = pd.read_csv(filepath)
        
        logger.info(f"Loaded {len(df)} questions from JAMA Clinical Challenge")
        
        return df
    
    def format_question_for_model(
        self,
        row: pd.Series,
        dataset_type: str = 'medbullets',
        include_options: bool = True,
        option_format: str = 'labeled'
    ) -> str:
        """
        Format a dataset row into a prompt suitable for model input.
        
        Args:
            row: DataFrame row containing question data
            dataset_type: Type of dataset ('medbullets' or 'jama')
            include_options: Whether to include answer options in the prompt
            option_format: Format for options ('labeled' for A/B/C/D or 'numbered' for 1/2/3/4)
            
        Returns:
            Formatted prompt string
        """
        question = row['question']
        
        if not include_options:
            return question
        
        # Get option columns based on dataset type
        if dataset_type == 'medbullets':
            options = [row['opa'], row['opb'], row['opc'], row['opd']]
            if 'ope' in row and pd.notna(row['ope']):
                options.append(row['ope'])
        elif dataset_type == 'jama':
            options = [row['opa'], row['opb'], row['opc'], row['opd']]
        else:
            raise ValueError(f"Unknown dataset_type: {dataset_type}")
        
        # Format options
        if option_format == 'labeled':
            labels = ['A', 'B', 'C', 'D', 'E']
            option_strs = [f"{labels[i]}. {opt}" for i, opt in enumerate(options)]
        elif option_format == 'numbered':
            option_strs = [f"{i+1}. {opt}" for i, opt in enumerate(options)]
        else:
            raise ValueError(f"Unknown option_format: {option_format}")
        
        options_text = '\n'.join(option_strs)
        
        prompt = f"{question}\n\nOptions:\n{options_text}\n\nProvide your answer and brief reasoning."
        
        return prompt
    
    def get_correct_answer(
        self,
        row: pd.Series,
        dataset_type: str = 'medbullets'
    ) -> Tuple[str, str]:
        """
        Get the correct answer for a question.
        
        Args:
            row: DataFrame row containing question data
            dataset_type: Type of dataset ('medbullets' or 'jama')
            
        Returns:
            Tuple of (answer_index, answer_text)
        """
        if dataset_type in ['medbullets', 'jama']:
            answer_idx = row['answer_idx']
            answer_text = row['answer']
            return answer_idx, answer_text
        else:
            raise ValueError(f"Unknown dataset_type: {dataset_type}")
    
    def prepare_evaluation_batch(
        self,
        df: pd.DataFrame,
        dataset_type: str = 'medbullets',
        sample_size: Optional[int] = None,
        random_seed: Optional[int] = 42,
        include_options: bool = True
    ) -> List[Dict[str, any]]:
        """
        Prepare a batch of questions for evaluation.
        
        Args:
            df: DataFrame with questions
            dataset_type: Type of dataset ('medbullets' or 'jama')
            sample_size: Number of questions to sample (None for all)
            random_seed: Random seed for sampling
            include_options: Whether to include answer options in prompts
            
        Returns:
            List of dictionaries containing prompts and metadata
        """
        if sample_size and sample_size < len(df):
            logger.info(f"Sampling {sample_size} questions from {len(df)} total")
            df = df.sample(n=sample_size, random_state=random_seed)
        
        batch = []
        for idx, row in df.iterrows():
            prompt = self.format_question_for_model(
                row, 
                dataset_type=dataset_type,
                include_options=include_options
            )
            answer_idx, answer_text = self.get_correct_answer(row, dataset_type)
            
            item = {
                'id': idx if 'id' not in row else row['id'],
                'prompt': prompt,
                'correct_answer_idx': answer_idx,
                'correct_answer_text': answer_text,
                'question': row['question'],
                'dataset': dataset_type
            }
            
            # Add options
            item['opa'] = row['opa']
            item['opb'] = row['opb']
            item['opc'] = row['opc']
            item['opd'] = row['opd']
            if 'ope' in row and pd.notna(row['ope']):
                item['ope'] = row['ope']
            
            # Add explanation if available
            if 'explanation' in row and pd.notna(row['explanation']):
                item['explanation'] = row['explanation']
            
            batch.append(item)
        
        logger.info(f"Prepared batch of {len(batch)} questions for evaluation")
        
        return batch
    
    def get_dataset_statistics(
        self,
        df: pd.DataFrame,
        dataset_type: str = 'medbullets'
    ) -> Dict[str, any]:
        """
        Get statistics about a dataset.
        
        Args:
            df: DataFrame with questions
            dataset_type: Type of dataset
            
        Returns:
            Dictionary with dataset statistics
        """
        stats = {
            'total_questions': len(df),
            'dataset_type': dataset_type
        }
        
        # Count answer distribution
        if 'answer_idx' in df.columns:
            answer_dist = df['answer_idx'].value_counts().to_dict()
            stats['answer_distribution'] = answer_dist
        
        # Field distribution for JAMA
        if dataset_type == 'jama' and 'field' in df.columns:
            field_dist = df['field'].value_counts().to_dict()
            stats['field_distribution'] = field_dist
        
        # Check for questions with images
        if 'HasImage' in df.columns:
            image_count = df['HasImage'].value_counts().to_dict()
            stats['has_image_distribution'] = image_count
        
        return stats


def download_jama_instructions() -> str:
    """
    Return instructions for downloading JAMA dataset.
    
    Returns:
        String with download instructions
    """
    instructions = """
    To download the JAMA Clinical Challenge dataset:
    
    1. Ensure you have a valid JAMA subscription or institutional access
    2. Install required dependencies:
       pip install -r requirements.txt
    
    3. Run the scraper:
       python jama_scraper.py
    
    4. The dataset will be saved as:
       - jama_raw.json
       - jama_raw.csv
    
    Note: You must have legal access to JAMA content to use this dataset.
    """
    return instructions


if __name__ == '__main__':
    # Example usage
    print("Dataset Loader Module")
    print("=" * 50)
    
    loader = DatasetLoader()
    
    # Try loading Medbullets
    try:
        medbullets_df = loader.load_medbullets(option_format='op4')
        print(f"\nMedbullets (4 options): {len(medbullets_df)} questions loaded")
        
        # Show statistics
        stats = loader.get_dataset_statistics(medbullets_df, 'medbullets')
        print(f"Statistics: {stats}")
        
        # Show sample question
        sample = medbullets_df.iloc[0]
        prompt = loader.format_question_for_model(sample, 'medbullets')
        print(f"\nSample question format:\n{prompt[:200]}...")
        
    except FileNotFoundError as e:
        print(f"\nMedbullets dataset not found: {e}")
    
    # Try loading JAMA
    try:
        jama_df = loader.load_jama()
        print(f"\nJAMA Clinical Challenge: {len(jama_df)} questions loaded")
        
        stats = loader.get_dataset_statistics(jama_df, 'jama')
        print(f"Statistics: {stats}")
        
    except FileNotFoundError as e:
        print(f"\nJAMA dataset not found.")
        print(download_jama_instructions())
