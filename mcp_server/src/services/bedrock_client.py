"""Bedrock LLM client implementation for Graphiti MCP."""

import boto3
import json
import logging
import sys
from typing import List, Dict, Any, Union

from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig

logger = logging.getLogger(__name__)

# Map entity_type_id to type names (matching the config order in schema.py)
ENTITY_TYPE_NAMES = [
    "Preference", "Requirement", "Procedure", "Location",
    "Event", "Organization", "Document", "Topic", "Person", "Object"
]


class BedrockLLMClient(LLMClient):
    """AWS Bedrock client with guaranteed dict return and schema conversion."""

    @classmethod
    def create(cls, config):
        raise NotImplementedError("Use LLMClientFactory to create instances.")

    def __init__(self, config: CoreLLMConfig, bedrock_config: dict):
        # Log that this class is being instantiated
        logger.critical("!!! BEDROCK LLM CLIENT INSTANTIATED !!!")
        print("!!! BEDROCK LLM CLIENT INSTANTIATED !!!", file=sys.stderr)

        super().__init__(config)
        self.bedrock_config = bedrock_config

        session_kwargs = {
            "service_name": "bedrock-runtime",
            "region_name": bedrock_config["aws_region"],
        }
        if bedrock_config.get("aws_access_key_id"):
            session_kwargs["aws_access_key_id"] = bedrock_config["aws_access_key_id"]
            session_kwargs["aws_secret_access_key"] = bedrock_config["aws_secret_access_key"]
        if bedrock_config.get("aws_session_token"):
            session_kwargs["aws_session_token"] = bedrock_config["aws_session_token"]

        self.client = boto3.client(**session_kwargs)

        self.model = config.model or bedrock_config.get(
            "model", "anthropic.claude-haiku-4-5-20251001-v1:0"
        )
        self.temperature = config.temperature or bedrock_config.get("temperature", 0.1)
        self.max_tokens = config.max_tokens or bedrock_config.get("max_tokens", 4096)

    async def _generate_response(
        self,
        messages: List[Dict[str, Any]],
    ) -> str:
        """Call Bedrock Converse API and return raw text."""
        converse_messages = []
        system_text = None

        for msg in messages:
            if hasattr(msg, "role") and hasattr(msg, "content"):
                role = msg.role
                content = msg.content
            elif isinstance(msg, dict):
                role = msg.get("role", "user")
                content = msg.get("content", "")
            else:
                role = "user"
                content = str(msg)

            # Normalize content to text
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        text_parts.append(block.get("text", ""))
                    elif hasattr(block, "text"):
                        text_parts.append(block.text)
                    else:
                        text_parts.append(str(block))
                content = " ".join(text_parts)
            else:
                content = str(content)

            if role == "system":
                system_text = content
                continue

            converse_messages.append({
                "role": role,
                "content": [{"text": content}]
            })

        if system_text:
            if converse_messages and converse_messages[0]["role"] == "user":
                converse_messages[0]["content"][0]["text"] = (
                    system_text + "\n\n" + converse_messages[0]["content"][0]["text"]
                )
            else:
                converse_messages.insert(0, {
                    "role": "user",
                    "content": [{"text": system_text}]
                })

        if not converse_messages:
            converse_messages = [{"role": "user", "content": [{"text": "Hello"}]}]

        try:
            response = self.client.converse(
                modelId=self.model,
                messages=converse_messages,
                inferenceConfig={
                    "temperature": self.temperature,
                    "maxTokens": self.max_tokens,
                },
            )
        except Exception as e:
            logger.error(f"Bedrock API call failed: {e}")
            logger.error(f"Messages: {converse_messages}")
            raise

        output = response.get("output", {}).get("message", {})
        for block in output.get("content", []):
            if "text" in block:
                raw = block["text"]
                logger.info("Bedrock raw response (first 1000 chars): %s", raw[:1000])
                return raw

        logger.error("No text content in Bedrock response")
        return ""

    async def generate(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> Union[str, Dict[str, Any]]:
        """
        Override generate to convert Bedrock response to Graphiti's expected dict format.
        """
        # Force output to stderr – this will appear even if logging fails
        print(">>> BEDROCK GENERATE OVERRIDE ACTIVE <<<", file=sys.stderr)
        logger.critical(">>> BEDROCK GENERATE OVERRIDE ACTIVE <<<")

        raw_text = await self._generate_response(messages)

        if not raw_text:
            logger.warning("Empty response from Bedrock, returning empty dict.")
            return {"entities": [], "relationships": []}

        try:
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                return {"entities": parsed} if isinstance(parsed, list) else {"raw": str(parsed)}

            if "extracted_entities" in parsed:
                entities = []
                for e in parsed["extracted_entities"]:
                    entity_type_id = e.get("entity_type_id")
                    if isinstance(entity_type_id, int) and 0 <= entity_type_id < len(ENTITY_TYPE_NAMES):
                        entity_type = ENTITY_TYPE_NAMES[entity_type_id]
                    else:
                        entity_type = str(entity_type_id) if entity_type_id is not None else "Unknown"
                    entities.append({
                        "name": e.get("name", ""),
                        "entity_type": entity_type,
                        "description": "",
                    })
                relationships = parsed.get("extracted_relationships", [])
                return {
                    "entities": entities,
                    "relationships": relationships,
                }
            else:
                entities = parsed.get("entities", [])
                relationships = parsed.get("relationships", [])
                if not entities and not relationships:
                    return {"entities": entities, "relationships": relationships, "raw": parsed}
                return {"entities": entities, "relationships": relationships}

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse failed: {e}. Returning fallback dict.")
            return {"entities": [], "relationships": [], "error": str(e)}
