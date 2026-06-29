"""Factory classes for creating LLM, Embedder, and Database clients."""

from graphiti_core.embedder import EmbedderClient, OpenAIEmbedder
from graphiti_core.llm_client import LLMClient, OpenAIClient
from graphiti_core.llm_client.config import LLMConfig as GraphitiLLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

from ..config.schema import DatabaseConfig, EmbedderConfig, LLMConfig

# ---- Import Bedrock clients ----
from .bedrock_anthropic_client import BedrockAnthropicClient   # NEW
from .bedrock_embedder import BedrockEmbedderClient

# Try to import FalkorDriver if available
try:
    from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: F401
    HAS_FALKOR = True
except ImportError:
    HAS_FALKOR = False

# Try to import additional providers if available
try:
    from graphiti_core.embedder.azure_openai import AzureOpenAIEmbedderClient
    HAS_AZURE_EMBEDDER = True
except ImportError:
    HAS_AZURE_EMBEDDER = False

try:
    from graphiti_core.embedder.gemini import GeminiEmbedder
    HAS_GEMINI_EMBEDDER = True
except ImportError:
    HAS_GEMINI_EMBEDDER = False

try:
    from graphiti_core.embedder.voyage import VoyageAIEmbedder
    HAS_VOYAGE_EMBEDDER = True
except ImportError:
    HAS_VOYAGE_EMBEDDER = False

try:
    from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
    HAS_AZURE_LLM = True
except ImportError:
    HAS_AZURE_LLM = False

try:
    from graphiti_core.llm_client.anthropic_client import AnthropicClient
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    from graphiti_core.llm_client.gemini_client import GeminiClient
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

try:
    from graphiti_core.llm_client.groq_client import GroqClient
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False


def _validate_api_key(provider_name: str, api_key: str | None, logger) -> str:
    """Validate API key is present."""
    if not api_key:
        raise ValueError(
            f'{provider_name} API key is not configured. Please set the appropriate environment variable.'
        )
    logger.info(f'Creating {provider_name} client')
    return api_key


def is_non_openai_provider(base_url: str | None) -> bool:
    """Detect if the base_url points to a non-OpenAI provider."""
    if not base_url:
        return False
    openai_domains = ['api.openai.com', 'openai.azure.com']
    return not any(domain in base_url for domain in openai_domains)


def reasoning_effort_for_model(model: str) -> str | None:
    """Reasoning effort to send for a reasoning model, or None if not one."""
    if not model.startswith(('o1', 'o3', 'gpt-5')):
        return None
    return 'none' if model.startswith('gpt-5.5') else 'minimal'


class LLMClientFactory:
    """Factory for creating LLM clients based on configuration."""

    @staticmethod
    def create(config: LLMConfig) -> LLMClient:
        """Create an LLM client based on the configured provider."""
        import logging
        logger = logging.getLogger(__name__)

        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')
                api_key = config.providers.openai.api_key
                _validate_api_key('OpenAI', api_key, logger)
                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig
                small_model = config.model
                llm_config = CoreLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    small_model=small_model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    base_url=config.providers.openai.api_url,
                )
                use_generic_client = is_non_openai_provider(config.providers.openai.api_url)
                if use_generic_client:
                    return OpenAIGenericClient(config=llm_config, max_tokens=config.max_tokens)
                else:
                    effort = reasoning_effort_for_model(config.model)
                    if effort is not None:
                        return OpenAIClient(config=llm_config, reasoning=effort, verbosity='low')
                    return OpenAIClient(config=llm_config)

            case 'azure_openai':
                if not HAS_AZURE_LLM:
                    raise ValueError('Azure OpenAI LLM client not available')
                if not config.providers.azure_openai:
                    raise ValueError('Azure OpenAI provider configuration not found')
                azure_config = config.providers.azure_openai
                if not azure_config.api_url:
                    raise ValueError('Azure OpenAI API URL is required')
                api_key = azure_config.api_key
                _validate_api_key('Azure OpenAI', api_key, logger)
                from openai import AsyncOpenAI
                base_url = azure_config.api_url
                if not base_url.endswith('/'):
                    base_url += '/'
                if not base_url.endswith('openai/v1/'):
                    base_url += 'openai/v1/'
                azure_client = AsyncOpenAI(base_url=base_url, api_key=api_key)
                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig
                llm_config = CoreLLMConfig(
                    api_key=api_key,
                    base_url=base_url,
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                )
                effort = reasoning_effort_for_model(config.model)
                return AzureOpenAILLMClient(
                    azure_client=azure_client,
                    config=llm_config,
                    max_tokens=config.max_tokens,
                    reasoning=effort,
                    verbosity='low' if effort is not None else None,
                )

            case 'anthropic':
                if not HAS_ANTHROPIC:
                    raise ValueError('Anthropic client not available')
                if not config.providers.anthropic:
                    raise ValueError('Anthropic provider configuration not found')
                api_key = config.providers.anthropic.api_key
                _validate_api_key('Anthropic', api_key, logger)
                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                )
                return AnthropicClient(config=llm_config)

            case 'gemini':
                if not HAS_GEMINI:
                    raise ValueError('Gemini client not available')
                if not config.providers.gemini:
                    raise ValueError('Gemini provider configuration not found')
                api_key = config.providers.gemini.api_key
                _validate_api_key('Gemini', api_key, logger)
                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                )
                return GeminiClient(config=llm_config)

            case 'groq':
                if not HAS_GROQ:
                    raise ValueError('Groq client not available')
                if not config.providers.groq:
                    raise ValueError('Groq provider configuration not found')
                api_key = config.providers.groq.api_key
                _validate_api_key('Groq', api_key, logger)
                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    base_url=config.providers.groq.api_url,
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                )
                return GroqClient(config=llm_config)

            # ---- Bedrock LLM (using Anthropic's official Bedrock client) ----
            case 'bedrock':
                if not config.providers.bedrock:
                    raise ValueError('Bedrock provider configuration not found')
                bedrock_cfg = config.providers.bedrock

                if not bedrock_cfg.aws_region:
                    raise ValueError('AWS region is required for Bedrock')

                logger.info(
                    f'Creating Bedrock LLM client with model {config.model or bedrock_cfg.model}'
                )

                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig

                llm_config = CoreLLMConfig(
                    api_key=None,
                    model=config.model or bedrock_cfg.model,
                    small_model=config.model or bedrock_cfg.small_model,
                    temperature=config.temperature if config.temperature is not None else bedrock_cfg.temperature,
                    max_tokens=config.max_tokens or bedrock_cfg.max_tokens,
                    base_url=None,
                )

                # Build the bedrock config dict (needed by BedrockAnthropicClient)
                bedrock_settings = {
                    'aws_region': bedrock_cfg.aws_region,
                    'aws_access_key_id': bedrock_cfg.aws_access_key_id,
                    'aws_secret_access_key': bedrock_cfg.aws_secret_access_key,
                    'aws_session_token': bedrock_cfg.aws_session_token,
                }

                return BedrockAnthropicClient(config=llm_config, bedrock_config=bedrock_settings)

            case _:
                raise ValueError(f'Unsupported LLM provider: {provider}')


class EmbedderFactory:
    """Factory for creating Embedder clients based on configuration."""

    @staticmethod
    def create(config: EmbedderConfig) -> EmbedderClient:
        """Create an Embedder client based on the configured provider."""
        import logging
        logger = logging.getLogger(__name__)

        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')
                api_key = config.providers.openai.api_key
                _validate_api_key('OpenAI Embedder', api_key, logger)
                from graphiti_core.embedder.openai import OpenAIEmbedderConfig
                embedder_config = OpenAIEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model,
                    base_url=config.providers.openai.api_url,
                    embedding_dim=config.dimensions,
                )
                return OpenAIEmbedder(config=embedder_config)

            case 'azure_openai':
                if not HAS_AZURE_EMBEDDER:
                    raise ValueError('Azure OpenAI embedder not available')
                if not config.providers.azure_openai:
                    raise ValueError('Azure OpenAI provider configuration not found')
                azure_config = config.providers.azure_openai
                if not azure_config.api_url:
                    raise ValueError('Azure OpenAI API URL is required')
                api_key = azure_config.api_key
                _validate_api_key('Azure OpenAI Embedder', api_key, logger)
                from openai import AsyncOpenAI
                base_url = azure_config.api_url
                if not base_url.endswith('/'):
                    base_url += '/'
                if not base_url.endswith('openai/v1/'):
                    base_url += 'openai/v1/'
                azure_client = AsyncOpenAI(base_url=base_url, api_key=api_key)
                return AzureOpenAIEmbedderClient(
                    azure_client=azure_client,
                    model=config.model or 'text-embedding-3-small',
                )

            case 'gemini':
                if not HAS_GEMINI_EMBEDDER:
                    raise ValueError('Gemini embedder not available')
                if not config.providers.gemini:
                    raise ValueError('Gemini provider configuration not found')
                api_key = config.providers.gemini.api_key
                _validate_api_key('Gemini Embedder', api_key, logger)
                from graphiti_core.embedder.gemini import GeminiEmbedderConfig
                gemini_config = GeminiEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model or 'models/text-embedding-004',
                    embedding_dim=config.dimensions or 768,
                )
                return GeminiEmbedder(config=gemini_config)

            case 'voyage':
                if not HAS_VOYAGE_EMBEDDER:
                    raise ValueError('Voyage embedder not available')
                if not config.providers.voyage:
                    raise ValueError('Voyage provider configuration not found')
                api_key = config.providers.voyage.api_key
                _validate_api_key('Voyage Embedder', api_key, logger)
                from graphiti_core.embedder.voyage import VoyageAIEmbedderConfig
                voyage_config = VoyageAIEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model or 'voyage-3',
                    embedding_dim=config.dimensions or 1024,
                )
                return VoyageAIEmbedder(config=voyage_config)

            # ---- Bedrock Embedder ----
            case 'bedrock':
                if not config.providers.bedrock:
                    raise ValueError('Bedrock provider configuration not found')
                bedrock_cfg = config.providers.bedrock

                if not bedrock_cfg.aws_region:
                    raise ValueError('AWS region is required for Bedrock')

                logger.info(
                    f'Creating Bedrock embedder client with model {config.model or bedrock_cfg.embedding_model}'
                )

                # Prepare the Bedrock settings dict – use the schema config directly
                bedrock_settings = {
                    'aws_region': bedrock_cfg.aws_region,
                    'aws_access_key_id': bedrock_cfg.aws_access_key_id,
                    'aws_secret_access_key': bedrock_cfg.aws_secret_access_key,
                    'aws_session_token': bedrock_cfg.aws_session_token,
                    'embedding_model': config.model or bedrock_cfg.embedding_model,
                    'embedding_dimensions': config.dimensions or bedrock_cfg.embedding_dimensions,
                }

                # Pass the schema's EmbedderConfig as `config` to BedrockEmbedderClient
                return BedrockEmbedderClient(config=config, bedrock_config=bedrock_settings)

            case _:
                raise ValueError(f'Unsupported Embedder provider: {provider}')


class DatabaseDriverFactory:
    """Factory for creating Database drivers based on configuration."""

    @staticmethod
    def create_config(config: DatabaseConfig) -> dict:
        """Create database configuration dictionary based on the configured provider."""
        provider = config.provider.lower()

        match provider:
            case 'neo4j':
                if config.providers.neo4j:
                    neo4j_config = config.providers.neo4j
                else:
                    from ..config.schema import Neo4jProviderConfig  # fixed relative import
                    neo4j_config = Neo4jProviderConfig()
                import os
                uri = os.environ.get('NEO4J_URI', neo4j_config.uri)
                username = os.environ.get('NEO4J_USER', neo4j_config.username)
                password = os.environ.get('NEO4J_PASSWORD', neo4j_config.password)
                return {
                    'uri': uri,
                    'user': username,
                    'password': password,
                }

            case 'falkordb':
                if not HAS_FALKOR:
                    raise ValueError('FalkorDB driver not available')
                if config.providers.falkordb:
                    falkor_config = config.providers.falkordb
                else:
                    from ..config.schema import FalkorDBProviderConfig  # fixed relative import
                    falkor_config = FalkorDBProviderConfig()
                import os
                from urllib.parse import urlparse
                uri = os.environ.get('FALKORDB_URI', falkor_config.uri)
                password = os.environ.get('FALKORDB_PASSWORD', falkor_config.password)
                parsed = urlparse(uri)
                host = parsed.hostname or 'localhost'
                port = parsed.port or 6379
                return {
                    'driver': 'falkordb',
                    'host': host,
                    'port': port,
                    'password': password,
                    'database': falkor_config.database,
                }

            case _:
                raise ValueError(f'Unsupported Database provider: {provider}')
