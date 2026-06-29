"""Bedrock embedder client for Graphiti MCP."""
import boto3
import json
import logging
from typing import List, Union

from graphiti_core.embedder import EmbedderClient

logger = logging.getLogger(__name__)


class BedrockEmbedderClient(EmbedderClient):
    """
    AWS Bedrock embedder using Titan embedding models.

    Contract with graphiti_core:
      create(str)          -> List[float]           (search: single vector)
      create(["query"])    -> List[float]           (search: single-item list -> flat vector)
      create(["a","b",...])-> List[List[float]]     (write: multi-item -> list of vectors)
      create_batch([...])  -> List[List[float]]     (edge facts: always list of vectors)
    """

    def __init__(self, config, bedrock_config: dict):
        super().__init__()
        self.config = config
        self.bedrock_config = bedrock_config
        self._neo4j_driver = None  # set after init via set_driver()

        session_kwargs = {
            'service_name': 'bedrock-runtime',
            'region_name': bedrock_config['aws_region'],
        }
        if bedrock_config.get('aws_access_key_id'):
            session_kwargs['aws_access_key_id'] = bedrock_config['aws_access_key_id']
            session_kwargs['aws_secret_access_key'] = bedrock_config['aws_secret_access_key']
        if bedrock_config.get('aws_session_token'):
            session_kwargs['aws_session_token'] = bedrock_config['aws_session_token']

        self.client = boto3.client(**session_kwargs)
        self.model = config.model or bedrock_config.get(
            'embedding_model', 'amazon.titan-embed-text-v2:0'
        )
        self.dimensions = config.dimensions or bedrock_config.get('embedding_dimensions', 1024)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _generate_embedding(self, text: str) -> List[float]:
        """Call Bedrock Titan and return a plain List[float]."""
        # Titan rejects empty strings
        safe_text = text.strip() if text else " "
        if not safe_text:
            safe_text = " "

        body = json.dumps({"inputText": safe_text})
        response = self.client.invoke_model(
            modelId=self.model,
            contentType='application/json',
            accept='application/json',
            body=body,
        )
        response_body = json.loads(response['body'].read())

        if 'embedding' in response_body:
            raw = response_body['embedding']
        elif 'embeddings' in response_body and response_body['embeddings']:
            raw = response_body['embeddings'][0]
        else:
            raise ValueError(
                f"Unexpected Bedrock embedding response keys: {list(response_body.keys())}"
            )

        # Guarantee plain Python floats — Neo4j Bolt rejects numpy types and tuples
        return [float(x) for x in raw]

    # ------------------------------------------------------------------
    # EmbedderClient interface
    # ------------------------------------------------------------------

    async def create(self, input_data: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings.

        graphiti_core calls this in three ways:
          1. create("text")      -> search query          -> must return List[float]
          2. create(["text"])    -> single-item search    -> must return List[float]
          3. create(["a","b"..]) -> multi-item node write -> must return List[List[float]]
        """
        if isinstance(input_data, str):
            result = await self._generate_embedding(input_data)
            logger.debug(f"create(str) -> vector len={len(result)}")
            return result

        if isinstance(input_data, list):
            if not input_data:
                return []

            results = [await self._generate_embedding(str(t)) for t in input_data]

            if len(results) == 1:
                # Single-item list = search query.
                # graphiti passes ["query"] and expects flat List[float] as $search_vector.
                logger.debug(f"create([1 item]) -> flat vector len={len(results[0])}")
                return results[0]

            logger.debug(f"create([{len(results)} items]) -> list of {len(results)} vectors")
            return results

        raise ValueError(f"create() expects str or List[str], got {type(input_data)}")

    async def create_batch(self, input_data: List[str]) -> List[List[float]]:
        """
        Batch embed a list of strings.

        Called by graphiti_core's create_entity_edge_embeddings() for edge facts.
        Always returns List[List[float]] regardless of input size — never a flat vector.
        """
        if not input_data:
            return []
        results = [await self._generate_embedding(str(t)) for t in input_data]
        logger.debug(f"create_batch({len(input_data)}) -> {len(results)} vectors")
        return results

    # ------------------------------------------------------------------
    # Startup repair
    # ------------------------------------------------------------------

    async def repair_embeddings(self, driver) -> None:
        """
        Wipe all embedding properties from Neo4j on startup.

        Embeddings stored by older versions of this embedder (as tuples or nested
        lists) cause vector.similarity.cosine() to fail. Clearing them forces
        graphiti to regenerate them correctly on the next write/search.

        This runs in < 1 second and is safe to call on every startup.
        """
        queries = [
            "MATCH (n:Entity) WHERE n.name_embedding IS NOT NULL REMOVE n.name_embedding",
            "MATCH (n:Entity) WHERE n.summary_embedding IS NOT NULL REMOVE n.summary_embedding",
            "MATCH ()-[e:RELATES_TO]-() WHERE e.fact_embedding IS NOT NULL REMOVE e.fact_embedding",
            "MATCH ()-[e:MENTIONS]-() WHERE e.fact_embedding IS NOT NULL REMOVE e.fact_embedding",
        ]
        repaired = 0
        for query in queries:
            try:
                await driver.execute_query(query)
                repaired += 1
            except Exception as ex:
                logger.warning(f"repair_embeddings: query failed (non-fatal): {ex}")
        logger.info(f"repair_embeddings: cleared stale embeddings ({repaired}/{len(queries)} queries ok)")
