"""Bedrock LLM client using Anthropic's official Bedrock client."""

from anthropic import AsyncAnthropicBedrock
from graphiti_core.llm_client.anthropic_client import AnthropicClient
from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig


class BedrockAnthropicClient(AnthropicClient):
    """AnthropicClient that speaks to Claude models via AWS Bedrock."""

    def __init__(self, config: CoreLLMConfig, bedrock_config: dict):
        # The base AnthropicClient expects an AsyncAnthropic instance,
        # but we pass an AsyncAnthropicBedrock instance.
        super().__init__(config)

        # Override the client with Bedrock version.
        self.client = AsyncAnthropicBedrock(
            aws_region=bedrock_config["aws_region"],
            aws_access_key=bedrock_config.get("aws_access_key_id"),
            aws_secret_key=bedrock_config.get("aws_secret_access_key"),
            aws_session_token=bedrock_config.get("aws_session_token"),
            # Optional: default max_retries, timeout, etc.
        )
