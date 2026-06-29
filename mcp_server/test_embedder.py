import asyncio
import os
from dotenv import load_dotenv
from src.services.bedrock_embedder import BedrockEmbedderClient
from src.config.schema import EmbedderConfig, BedrockProviderConfig

async def main():
    load_dotenv()
    bedrock_cfg = BedrockProviderConfig(
        aws_region=os.getenv('AWS_REGION'),
        aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
        aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'),
        embedding_model=os.getenv('BEDROCK_EMBEDDING_MODEL', 'amazon.titan-embed-text-v2:0'),
        embedding_dimensions=1024,
    )
    embedder_config = EmbedderConfig(
        provider='bedrock',
        model=bedrock_cfg.embedding_model,
        dimensions=bedrock_cfg.embedding_dimensions,
    )
    # Manually set providers (the schema expects a nested structure)
    embedder_config.providers.bedrock = bedrock_cfg

    client = BedrockEmbedderClient(
        config=embedder_config,
        bedrock_config={
            'aws_region': bedrock_cfg.aws_region,
            'aws_access_key_id': bedrock_cfg.aws_access_key_id,
            'aws_secret_access_key': bedrock_cfg.aws_secret_access_key,
        }
    )
    vec = await client.create("John works at Acme Corp")
    print(f"Vector length: {len(vec)}")
    print(f"First 5 values: {vec[:5]}")
    print(f"Type: {type(vec)}")
    print(f"Is list of floats? {all(isinstance(x, float) for x in vec)}")

if __name__ == "__main__":
    asyncio.run(main())
