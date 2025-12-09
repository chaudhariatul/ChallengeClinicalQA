# AWS Bedrock Setup Guide

This guide explains how to configure AWS credentials and permissions needed to run the model evaluation scripts.

## Prerequisites

1. **AWS Account**: You need an active AWS account
2. **AWS Bedrock Access**: Your AWS account must have access to AWS Bedrock
3. **Model Access**: Enable access to desired models in the AWS Bedrock console

## Required IAM Permissions

Your AWS IAM user or role must have the following permissions:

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

### Creating an IAM Policy

1. Go to AWS Console → IAM → Policies
2. Click "Create Policy"
3. Select JSON tab and paste the policy above
4. Name it `BedrockModelInvokePolicy`
5. Attach this policy to your IAM user or role

## AWS Credentials Configuration

### Option 1: Environment Variables (Recommended for Scripts)

Set the following environment variables:

```bash
export AWS_ACCESS_KEY_ID="your-access-key-id"
export AWS_SECRET_ACCESS_KEY="your-secret-access-key"
export AWS_DEFAULT_REGION="us-east-1"  # or your preferred region
```

For Windows (Command Prompt):
```cmd
set AWS_ACCESS_KEY_ID=your-access-key-id
set AWS_SECRET_ACCESS_KEY=your-secret-access-key
set AWS_DEFAULT_REGION=us-east-1
```

For Windows (PowerShell):
```powershell
$env:AWS_ACCESS_KEY_ID="your-access-key-id"
$env:AWS_SECRET_ACCESS_KEY="your-secret-access-key"
$env:AWS_DEFAULT_REGION="us-east-1"
```

### Option 2: AWS Credentials File (Recommended for Development)

Create or edit `~/.aws/credentials`:

```ini
[default]
aws_access_key_id = your-access-key-id
aws_secret_access_key = your-secret-access-key
```

Create or edit `~/.aws/config`:

```ini
[default]
region = us-east-1
output = json
```

### Option 3: IAM Role (Recommended for EC2/ECS)

If running on AWS infrastructure (EC2, ECS, Lambda), attach an IAM role with the required permissions. No credentials configuration needed.

## Enabling Model Access in Bedrock Console

1. Go to AWS Console → Amazon Bedrock
2. Navigate to "Model access" in the left sidebar
3. Click "Manage model access" or "Enable specific models"
4. Select the models you want to use:
   - **Amazon Nova**: nova-micro, nova-lite, nova-pro
   - **Anthropic Claude**: Claude 3.5 Sonnet, Claude 3 Opus, Claude 3 Sonnet, Claude 3 Haiku
   - **Mistral**: Mistral 7B Instruct, Mixtral 8x7B Instruct, Mistral Large, Mistral Small
5. Click "Request model access" and accept the terms
6. Wait for approval (usually instant for most models)

## Supported AWS Regions

AWS Bedrock is available in the following regions:
- **us-east-1** (US East - N. Virginia) - Recommended, most models available
- **us-west-2** (US West - Oregon)
- **ap-southeast-1** (Asia Pacific - Singapore)
- **ap-northeast-1** (Asia Pacific - Tokyo)
- **eu-central-1** (Europe - Frankfurt)

Check the [AWS Bedrock documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html) for the latest region availability.

## Testing Your Configuration

### Quick Test Script

Create a file `test_aws_config.py`:

```python
import boto3
from botocore.exceptions import ClientError, NoCredentialsError

def test_aws_configuration():
    try:
        # Test credentials
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials is None:
            print("❌ No AWS credentials found")
            return False
        
        print("✓ AWS credentials found")
        print(f"  Access Key ID: {credentials.access_key[:8]}...")
        
        # Test Bedrock access
        bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')
        print("✓ Bedrock client initialized")
        
        # Try to invoke a small model
        print("\nTesting model invocation...")
        response = bedrock.invoke_model(
            modelId='amazon.nova-micro-v1:0',
            body='{"messages":[{"role":"user","content":"Hi"}],"inferenceConfig":{"max_new_tokens":10}}',
            contentType='application/json',
            accept='application/json'
        )
        
        print("✓ Model invocation successful!")
        print("\n✅ All checks passed! You're ready to run evaluations.")
        return True
        
    except NoCredentialsError:
        print("❌ No AWS credentials configured")
        print("   Please set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
        return False
        
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == 'AccessDeniedException':
            print("❌ Access denied to Bedrock")
            print("   Please check IAM permissions")
        elif error_code == 'ResourceNotFoundException':
            print("❌ Model not found or not enabled")
            print("   Please enable model access in Bedrock console")
        else:
            print(f"❌ AWS Error: {error_code}")
            print(f"   {e.response['Error']['Message']}")
        return False
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == '__main__':
    test_aws_configuration()
```

Run the test:
```bash
python test_aws_config.py
```

### Using the Provided Modules

```python
from bedrock_models import BedrockModelInvoker

# Initialize invoker
invoker = BedrockModelInvoker(region_name='us-east-1')

# Test invocation
response = invoker.invoke_model(
    model_id='amazon.nova-micro-v1:0',
    prompt='What is machine learning?',
    temperature=0.7,
    max_tokens=100
)

if response['success']:
    print("✓ Configuration successful!")
    print(f"Response: {response['response']}")
else:
    print(f"✗ Error: {response.get('error')}")
```

## Common Issues and Solutions

### Issue 1: "NoCredentialsError"
**Cause**: AWS credentials not configured  
**Solution**: Set environment variables or configure ~/.aws/credentials file

### Issue 2: "AccessDeniedException"
**Cause**: IAM user/role lacks required permissions  
**Solution**: Attach the BedrockModelInvokePolicy to your IAM user/role

### Issue 3: "ResourceNotFoundException"
**Cause**: Model not enabled or model ID incorrect  
**Solution**: 
- Enable model access in Bedrock console
- Verify model ID is correct and available in your region

### Issue 4: "ThrottlingException"
**Cause**: Too many requests in a short time  
**Solution**: 
- Add delays between requests (use `delay_between_calls` parameter)
- Request quota increase in AWS Console

### Issue 5: "ValidationException"
**Cause**: Invalid request parameters  
**Solution**: 
- Check temperature (0.0-1.0)
- Verify max_tokens is within model limits
- Ensure prompt format matches model requirements

## Cost Considerations

AWS Bedrock charges based on:
1. **Input tokens**: Text you send to the model
2. **Output tokens**: Text the model generates

### Approximate Pricing (as of 2024)

**Amazon Nova:**
- Nova Micro: $0.035 / 1K input tokens, $0.14 / 1K output tokens
- Nova Lite: $0.06 / 1K input tokens, $0.24 / 1K output tokens
- Nova Pro: $0.80 / 1K input tokens, $3.20 / 1K output tokens

**Anthropic Claude:**
- Claude 3 Haiku: $0.25 / 1M input tokens, $1.25 / 1M output tokens
- Claude 3 Sonnet: $3 / 1M input tokens, $15 / 1M output tokens
- Claude 3.5 Sonnet: $3 / 1M input tokens, $15 / 1M output tokens
- Claude 3 Opus: $15 / 1M input tokens, $75 / 1M output tokens

**Mistral:**
- Mistral 7B: $0.15 / 1M input tokens, $0.20 / 1M output tokens
- Mistral Large: $4 / 1M input tokens, $12 / 1M output tokens

**Cost Estimation for Evaluation:**
- Medbullets dataset: ~1,500 questions
- Average prompt: ~500 tokens
- Average response: ~300 tokens
- Full evaluation cost: $5-50 depending on model

**Tips to Minimize Costs:**
1. Start with small samples (`sample_size=10`)
2. Use smaller models (Nova Micro, Claude Haiku) for testing
3. Monitor usage in AWS Cost Explorer
4. Set up billing alerts in AWS Console

## Security Best Practices

1. **Never commit credentials to Git**
   - Add `.aws/` to `.gitignore`
   - Use environment variables or AWS credentials file
   - Never hardcode credentials in scripts

2. **Use IAM roles when possible**
   - Preferred method for EC2, ECS, Lambda
   - Automatically rotated credentials

3. **Apply least privilege principle**
   - Only grant necessary permissions
   - Use resource-specific policies when possible

4. **Rotate credentials regularly**
   - Create new access keys periodically
   - Delete old access keys

5. **Enable MFA for IAM users**
   - Adds extra security layer
   - Especially important for production

## Support and Resources

- **AWS Bedrock Documentation**: https://docs.aws.amazon.com/bedrock/
- **Boto3 Documentation**: https://boto3.amazonaws.com/v1/documentation/api/latest/index.html
- **AWS Support**: https://console.aws.amazon.com/support/
- **Pricing Calculator**: https://calculator.aws/

## Troubleshooting Checklist

Before running evaluations, verify:
- [ ] AWS credentials are configured
- [ ] IAM permissions include `bedrock:InvokeModel`
- [ ] Model access is enabled in Bedrock console
- [ ] AWS region supports Bedrock and your models
- [ ] boto3 package is installed (`pip install boto3`)
- [ ] Test script runs successfully

If issues persist, check CloudTrail logs in AWS Console for detailed error information.
