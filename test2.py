"""
Test raw LiteLLM call to isolate the issue
"""

from litellm import completion
from azure.identity import DefaultAzureCredential

print("1️⃣ Getting Azure token...")
credentials = DefaultAzureCredential()
token = credentials.get_token("api://ai-proxy-uat-ar-api").token
print(f"   ✅ Token: {token[:50]}... ")

print("2️⃣ Calling LiteLLM...")
try:
    response = completion(
        base_url="https://ai-sharedinfra-uat-apim.azure-api.net/litellm",
        model="openai/gpt-3.5-turbo",  # Try this model first
        api_key=token,
        messages=[
            {"role": "user", "content": "Say 'Hello, this is a test!'"}
        ],
    )

    print("   ✅ Response received!")
    print(f"\n3️⃣ Response content:")
    print(f"   {response.choices[0].message.content}")

except Exception as e:
    print(f"   ❌ Error: {e}")
    import traceback

    traceback.print_exc()