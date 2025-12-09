"""
AWS Configuration Test Script

This script verifies that AWS credentials and Bedrock access are properly configured.
Run this before attempting to evaluate models.
"""

import boto3
from botocore.exceptions import ClientError, NoCredentialsError
import sys


def test_aws_configuration(region='us-east-1'):
    """
    Test AWS configuration and Bedrock access.
    
    Args:
        region: AWS region to test
        
    Returns:
        bool: True if all checks pass, False otherwise
    """
    print("AWS Bedrock Configuration Test")
    print("=" * 80)
    
    # Step 1: Check credentials
    print("\n1. Checking AWS credentials...")
    try:
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials is None:
            print("   ❌ No AWS credentials found")
            print("\n   To fix this, set environment variables:")
            print("   export AWS_ACCESS_KEY_ID='your-access-key'")
            print("   export AWS_SECRET_ACCESS_KEY='your-secret-key'")
            print("   export AWS_DEFAULT_REGION='us-east-1'")
            return False
        
        print(f"   ✓ AWS credentials found")
        print(f"   Access Key ID: {credentials.access_key[:8]}...")
        
    except Exception as e:
        print(f"   ❌ Error checking credentials: {e}")
        return False
    
    # Step 2: Check region
    print(f"\n2. Checking region configuration...")
    try:
        current_region = session.region_name or region
        print(f"   ✓ Region: {current_region}")
        
        supported_regions = ['us-east-1', 'us-west-2', 'ap-southeast-1', 
                           'ap-northeast-1', 'eu-central-1']
        if current_region not in supported_regions:
            print(f"   ⚠️  Warning: {current_region} may not support all Bedrock models")
            print(f"   Recommended regions: {', '.join(supported_regions)}")
        
    except Exception as e:
        print(f"   ⚠️  Warning: Could not verify region: {e}")
    
    # Step 3: Initialize Bedrock client
    print(f"\n3. Initializing Bedrock client...")
    try:
        bedrock = boto3.client('bedrock-runtime', region_name=current_region)
        print(f"   ✓ Bedrock client initialized successfully")
    except Exception as e:
        print(f"   ❌ Failed to initialize Bedrock client: {e}")
        return False
    
    # Step 4: Test model invocation
    print(f"\n4. Testing model invocation...")
    print("   Attempting to invoke amazon.nova-micro-v1:0...")
    
    try:
        import json
        
        # Prepare a minimal request
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": "Hello"
                }
            ],
            "inferenceConfig": {
                "max_new_tokens": 10,
                "temperature": 0.7
            }
        }
        
        response = bedrock.invoke_model(
            modelId='amazon.nova-micro-v1:0',
            body=json.dumps(payload),
            contentType='application/json',
            accept='application/json'
        )
        
        # Parse response
        response_body = json.loads(response['body'].read())
        
        print(f"   ✓ Model invocation successful!")
        print(f"   Response received (truncated): {str(response_body)[:100]}...")
        
    except ClientError as e:
        error_code = e.response['Error']['Code']
        error_message = e.response['Error']['Message']
        
        print(f"   ❌ Model invocation failed")
        print(f"   Error Code: {error_code}")
        print(f"   Error Message: {error_message}")
        
        if error_code == 'AccessDeniedException':
            print("\n   To fix this:")
            print("   1. Go to AWS Bedrock Console")
            print("   2. Navigate to 'Model access'")
            print("   3. Click 'Manage model access'")
            print("   4. Enable 'amazon.nova-micro-v1:0'")
            print("   5. Ensure your IAM user/role has 'bedrock:InvokeModel' permission")
            
        elif error_code == 'ResourceNotFoundException':
            print("\n   To fix this:")
            print("   1. Verify the model is available in your region")
            print("   2. Check the model ID is correct")
            print("   3. Enable model access in Bedrock console")
            
        return False
        
    except Exception as e:
        print(f"   ❌ Unexpected error: {e}")
        return False
    
    # Step 5: Test with custom modules
    print(f"\n5. Testing custom modules...")
    try:
        from bedrock_models import BedrockModelInvoker
        
        invoker = BedrockModelInvoker(region_name=current_region)
        print("   ✓ BedrockModelInvoker imported successfully")
        
        # Quick test
        test_response = invoker.invoke_model(
            model_id='amazon.nova-micro-v1:0',
            prompt='What is 2+2?',
            max_tokens=20
        )
        
        if test_response['success']:
            print("   ✓ Custom module test successful")
        else:
            print(f"   ⚠️  Custom module test returned error: {test_response.get('error')}")
            
    except ImportError as e:
        print(f"   ⚠️  Could not import custom modules: {e}")
        print("   Make sure you're running from the correct directory")
    except Exception as e:
        print(f"   ⚠️  Custom module test failed: {e}")
    
    # Success
    print("\n" + "=" * 80)
    print("✅ All checks passed! You're ready to run model evaluations.")
    print("\nNext steps:")
    print("  1. Run: python -c 'from evaluation import demonstrate_evaluation; demonstrate_evaluation()'")
    print("  2. Or open: jupyter notebook benchmark.ipynb")
    print("  3. See: QUICKSTART.md for examples")
    print("=" * 80)
    
    return True


def check_model_access(region='us-east-1', models=None):
    """
    Check which models are accessible.
    
    Args:
        region: AWS region
        models: List of model IDs to check (None for default list)
    """
    if models is None:
        models = [
            'amazon.nova-micro-v1:0',
            'amazon.nova-lite-v1:0',
            'anthropic.claude-3-haiku-20240307-v1:0',
            'anthropic.claude-3-5-sonnet-20241022-v2:0',
            'mistral.mistral-7b-instruct-v0:2',
        ]
    
    print("\nChecking Model Access")
    print("=" * 80)
    
    try:
        bedrock = boto3.client('bedrock-runtime', region_name=region)
        
        for model_id in models:
            try:
                import json
                payload = {
                    "messages": [{"role": "user", "content": "Hi"}],
                    "inferenceConfig": {"max_new_tokens": 5}
                }
                
                # Try to invoke
                bedrock.invoke_model(
                    modelId=model_id,
                    body=json.dumps(payload),
                    contentType='application/json',
                    accept='application/json'
                )
                
                print(f"✓ {model_id}")
                
            except ClientError as e:
                error_code = e.response['Error']['Code']
                if error_code == 'AccessDeniedException':
                    print(f"✗ {model_id} - Access denied (enable in console)")
                elif error_code == 'ResourceNotFoundException':
                    print(f"✗ {model_id} - Not found (unavailable in region)")
                else:
                    print(f"✗ {model_id} - {error_code}")
                    
            except Exception as e:
                print(f"✗ {model_id} - Unexpected error")
                
    except Exception as e:
        print(f"Error: {e}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test AWS Bedrock configuration')
    parser.add_argument('--region', default='us-east-1', help='AWS region')
    parser.add_argument('--check-models', action='store_true', 
                       help='Check access to specific models')
    
    args = parser.parse_args()
    
    success = test_aws_configuration(region=args.region)
    
    if args.check_models and success:
        print()
        check_model_access(region=args.region)
    
    sys.exit(0 if success else 1)
