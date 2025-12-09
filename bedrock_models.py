"""
AWS Bedrock Model Invocation Module

This module provides a unified interface for invoking various AWS Bedrock models
including Amazon Nova, Anthropic Claude, and Mistral models with their specific
parameter requirements.

Required AWS Permissions:
- bedrock:InvokeModel
- bedrock:InvokeModelWithResponseStream (optional, for streaming)

Required Environment Variables or AWS Configuration:
- AWS_ACCESS_KEY_ID
- AWS_SECRET_ACCESS_KEY
- AWS_DEFAULT_REGION (e.g., us-east-1, us-west-2)
"""

import json
import logging
import time
from typing import Dict, Any, Optional, List
import boto3
from botocore.exceptions import ClientError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BedrockModelInvoker:
    """
    Unified interface for invoking different AWS Bedrock model families.
    """
    
    # Model family identifiers
    NOVA_MODELS = ['amazon.nova-micro', 'amazon.nova-lite', 'amazon.nova-pro']
    CLAUDE_MODELS = ['anthropic.claude-3-5-sonnet', 'anthropic.claude-3-opus', 
                     'anthropic.claude-3-sonnet', 'anthropic.claude-3-haiku',
                     'anthropic.claude-3-7-sonnet']
    MISTRAL_MODELS = ['mistral.mistral-7b', 'mistral.mixtral-8x7b', 
                      'mistral.mistral-large', 'mistral.mistral-small']
    
    def __init__(self, region_name: str = 'us-east-1'):
        """
        Initialize Bedrock client.
        
        Args:
            region_name: AWS region where Bedrock is available
        """
        try:
            self.client = boto3.client('bedrock-runtime', region_name=region_name)
            self.region_name = region_name
            logger.info(f"Initialized Bedrock client in region: {region_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock client: {e}")
            raise
    
    def _identify_model_family(self, model_id: str) -> str:
        """
        Identify which model family a model ID belongs to.
        
        Args:
            model_id: The Bedrock model ID
            
        Returns:
            Model family identifier ('nova', 'claude', 'mistral', or 'unknown')
        """
        model_id_lower = model_id.lower()
        
        if any(nova in model_id_lower for nova in ['nova']):
            return 'nova'
        elif any(claude in model_id_lower for claude in ['claude', 'anthropic']):
            return 'claude'
        elif any(mistral in model_id_lower for mistral in ['mistral']):
            return 'mistral'
        else:
            return 'unknown'
    
    def _prepare_nova_payload(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Prepare payload for Amazon Nova models using Messages API format.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            
        Returns:
            Dictionary with Nova-compatible request payload
        """
        messages = [{"role": "user", "content": prompt}]
        
        payload = {
            "messages": messages,
            "inferenceConfig": {
                "temperature": temperature,
                "max_new_tokens": max_tokens,
                "top_p": top_p
            }
        }
        
        if system_prompt:
            payload["system"] = [{"text": system_prompt}]
        
        return payload
    
    def _prepare_claude_payload(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        enable_thinking: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Prepare payload for Anthropic Claude models.
        Supports extended thinking mode for reasoning tasks.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            enable_thinking: Enable extended thinking mode for reasoning
            
        Returns:
            Dictionary with Claude-compatible request payload
        """
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        payload = {
            "anthropic_version": "bedrock-2023-05-31",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p
        }
        
        # Add system prompt with optional thinking parameter
        if system_prompt:
            if enable_thinking:
                # Extended thinking mode for reasoning tasks
                system_content = [
                    {
                        "type": "text",
                        "text": system_prompt
                    },
                    {
                        "type": "text",
                        "text": "Think deeply about this problem step by step.",
                        "cache_control": {"type": "ephemeral"}
                    }
                ]
                payload["system"] = system_content
            else:
                payload["system"] = system_prompt
        elif enable_thinking:
            # Default thinking prompt if no system prompt provided
            payload["system"] = "Think deeply about this problem step by step before answering."
        
        return payload
    
    def _prepare_mistral_payload(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Prepare payload for Mistral models.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            
        Returns:
            Dictionary with Mistral-compatible request payload
        """
        # Mistral uses a simpler prompt format
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"<s>[INST] {system_prompt}\n\n{prompt} [/INST]"
        else:
            full_prompt = f"<s>[INST] {prompt} [/INST]"
        
        payload = {
            "prompt": full_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p
        }
        
        return payload
    
    def invoke_model(
        self,
        model_id: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        enable_thinking: bool = False,
        retry_attempts: int = 3,
        retry_delay: float = 1.0,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Invoke a Bedrock model with appropriate payload format.
        
        Args:
            model_id: Full Bedrock model ID (e.g., 'anthropic.claude-3-5-sonnet-20241022-v2:0')
            prompt: User prompt/question
            system_prompt: Optional system prompt for context
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            enable_thinking: Enable extended thinking mode (Claude only)
            retry_attempts: Number of retry attempts on failure
            retry_delay: Delay between retries in seconds
            **kwargs: Additional model-specific parameters
            
        Returns:
            Dictionary containing:
                - response: The model's text response
                - model_id: The model ID used
                - usage: Token usage information (if available)
                - latency: Response time in seconds
                
        Raises:
            ValueError: If model family is not supported
            ClientError: If AWS Bedrock API call fails
        """
        family = self._identify_model_family(model_id)
        
        # Prepare payload based on model family
        if family == 'nova':
            payload = self._prepare_nova_payload(
                prompt, system_prompt, temperature, max_tokens, top_p, **kwargs
            )
        elif family == 'claude':
            payload = self._prepare_claude_payload(
                prompt, system_prompt, temperature, max_tokens, top_p, 
                enable_thinking, **kwargs
            )
        elif family == 'mistral':
            payload = self._prepare_mistral_payload(
                prompt, system_prompt, temperature, max_tokens, top_p, **kwargs
            )
        else:
            raise ValueError(f"Unsupported model family for model_id: {model_id}")
        
        # Invoke model with retry logic
        last_error = None
        for attempt in range(retry_attempts):
            try:
                start_time = time.time()
                logger.info(f"Invoking {model_id} (attempt {attempt + 1}/{retry_attempts})")
                
                response = self.client.invoke_model(
                    modelId=model_id,
                    body=json.dumps(payload),
                    contentType='application/json',
                    accept='application/json'
                )
                
                latency = time.time() - start_time
                
                # Parse response
                response_body = json.loads(response['body'].read())
                
                # Extract text based on model family
                text_response = self._extract_response_text(response_body, family)
                
                # Extract usage info if available
                usage_info = self._extract_usage_info(response_body, family)
                
                logger.info(f"Successfully invoked {model_id} in {latency:.2f}s")
                
                return {
                    'response': text_response,
                    'model_id': model_id,
                    'usage': usage_info,
                    'latency': latency,
                    'success': True
                }
                
            except ClientError as e:
                last_error = e
                error_code = e.response['Error']['Code']
                error_message = e.response['Error']['Message']
                logger.warning(
                    f"Attempt {attempt + 1} failed with {error_code}: {error_message}"
                )
                
                # Don't retry on certain errors
                if error_code in ['ValidationException', 'AccessDeniedException']:
                    break
                
                if attempt < retry_attempts - 1:
                    time.sleep(retry_delay * (2 ** attempt))  # Exponential backoff
            
            except Exception as e:
                last_error = e
                logger.warning(f"Attempt {attempt + 1} failed with error: {e}")
                if attempt < retry_attempts - 1:
                    time.sleep(retry_delay)
        
        # All retries failed
        logger.error(f"All retry attempts failed for {model_id}")
        return {
            'response': None,
            'model_id': model_id,
            'usage': None,
            'latency': None,
            'success': False,
            'error': str(last_error)
        }
    
    def _extract_response_text(self, response_body: Dict[str, Any], family: str) -> str:
        """
        Extract response text from model output based on family.
        
        Args:
            response_body: Parsed JSON response from Bedrock
            family: Model family identifier
            
        Returns:
            Extracted text response
        """
        try:
            if family == 'nova':
                # Nova uses output.message.content format
                return response_body['output']['message']['content'][0]['text']
            elif family == 'claude':
                # Claude uses content array
                return response_body['content'][0]['text']
            elif family == 'mistral':
                # Mistral uses outputs array
                return response_body['outputs'][0]['text']
            else:
                return str(response_body)
        except (KeyError, IndexError, TypeError) as e:
            logger.warning(f"Failed to extract text, returning raw response: {e}")
            return str(response_body)
    
    def _extract_usage_info(self, response_body: Dict[str, Any], family: str) -> Optional[Dict[str, int]]:
        """
        Extract token usage information from response.
        
        Args:
            response_body: Parsed JSON response from Bedrock
            family: Model family identifier
            
        Returns:
            Dictionary with usage info or None
        """
        try:
            if family == 'nova':
                usage = response_body.get('usage', {})
                return {
                    'input_tokens': usage.get('inputTokens', 0),
                    'output_tokens': usage.get('outputTokens', 0),
                    'total_tokens': usage.get('totalTokens', 0)
                }
            elif family == 'claude':
                usage = response_body.get('usage', {})
                return {
                    'input_tokens': usage.get('input_tokens', 0),
                    'output_tokens': usage.get('output_tokens', 0),
                    'total_tokens': usage.get('input_tokens', 0) + usage.get('output_tokens', 0)
                }
            elif family == 'mistral':
                # Mistral may not provide detailed usage info
                return None
        except Exception as e:
            logger.warning(f"Failed to extract usage info: {e}")
            return None
    
    def batch_invoke(
        self,
        model_id: str,
        prompts: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
        enable_thinking: bool = False,
        delay_between_calls: float = 0.5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Invoke a model multiple times for a batch of prompts.
        
        Args:
            model_id: Full Bedrock model ID
            prompts: List of prompts to process
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            enable_thinking: Enable extended thinking mode
            delay_between_calls: Delay between API calls to avoid throttling
            **kwargs: Additional model-specific parameters
            
        Returns:
            List of response dictionaries
        """
        results = []
        total = len(prompts)
        
        logger.info(f"Starting batch invocation of {total} prompts with {model_id}")
        
        for i, prompt in enumerate(prompts):
            logger.info(f"Processing prompt {i+1}/{total}")
            
            result = self.invoke_model(
                model_id=model_id,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                enable_thinking=enable_thinking,
                **kwargs
            )
            
            results.append(result)
            
            # Add delay to avoid throttling (except for last call)
            if i < total - 1:
                time.sleep(delay_between_calls)
        
        logger.info(f"Completed batch invocation: {sum(1 for r in results if r['success'])}/{total} successful")
        
        return results


def get_available_models() -> Dict[str, List[str]]:
    """
    Get a dictionary of available model families and their model IDs.
    Note: These are common model IDs, but availability depends on your AWS region.
    
    Returns:
        Dictionary mapping model families to lists of model IDs
    """
    return {
        'amazon_nova': [
            'amazon.nova-micro-v1:0',
            'amazon.nova-lite-v1:0',
            'amazon.nova-pro-v1:0'
        ],
        'anthropic_claude': [
            'anthropic.claude-3-5-sonnet-20241022-v2:0',
            'anthropic.claude-3-opus-20240229-v1:0',
            'anthropic.claude-3-sonnet-20240229-v1:0',
            'anthropic.claude-3-haiku-20240307-v1:0'
        ],
        'mistral': [
            'mistral.mistral-7b-instruct-v0:2',
            'mistral.mixtral-8x7b-instruct-v0:1',
            'mistral.mistral-large-2402-v1:0',
            'mistral.mistral-small-2402-v1:0'
        ]
    }


if __name__ == '__main__':
    # Example usage
    print("AWS Bedrock Model Invoker")
    print("=" * 50)
    print("\nAvailable Models:")
    
    models = get_available_models()
    for family, model_ids in models.items():
        print(f"\n{family}:")
        for model_id in model_ids:
            print(f"  - {model_id}")
    
    print("\n" + "=" * 50)
    print("\nRequired AWS Configuration:")
    print("  - AWS_ACCESS_KEY_ID")
    print("  - AWS_SECRET_ACCESS_KEY")
    print("  - AWS_DEFAULT_REGION")
    print("\nRequired IAM Permissions:")
    print("  - bedrock:InvokeModel")
    print("  - bedrock:InvokeModelWithResponseStream")
