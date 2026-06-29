"""Monkey-patch graphiti_core search functions to debug vector type."""

import logging
import sys
from typing import List, Any

logger = logging.getLogger(__name__)

def patch_search_utils():
    """Replace node_similarity_search and edge_similarity_search with debug versions."""
    try:
        import graphiti_core.search.search_utils as su
        from graphiti_core.driver import Neo4jDriver

        original_node_similarity = su.node_similarity_search
        original_edge_similarity = su.edge_similarity_search

        async def node_similarity_search_debug(
            driver: Neo4jDriver,
            query: str,
            group_ids: List[str],
            search_filter: Any,
            embedding: List[float],
            min_score: float = 0.7,
            limit: int = 10,
        ):
            logger.info(f"node_similarity_search: query='{query}'")
            logger.info(f"embedding type: {type(embedding)}")
            logger.info(f"embedding length: {len(embedding)}")
            logger.info(f"embedding first 5: {embedding[:5]}")
            # ensure list of floats
            if not isinstance(embedding, list):
                logger.error(f"embedding is not a list! type={type(embedding)}")
            elif embedding and not isinstance(embedding[0], float):
                logger.error(f"embedding items are not floats! type={type(embedding[0])}")
            return await original_node_similarity(driver, query, group_ids, search_filter, embedding, min_score, limit)

        async def edge_similarity_search_debug(
            driver: Neo4jDriver,
            group_ids: List[str],
            search_filter: Any,
            embedding: List[float],
            min_score: float = 0.7,
            limit: int = 10,
        ):
            logger.info(f"edge_similarity_search: embedding type={type(embedding)}, len={len(embedding)}")
            if not isinstance(embedding, list):
                logger.error(f"embedding is not a list! type={type(embedding)}")
            elif embedding and not isinstance(embedding[0], float):
                logger.error(f"embedding items are not floats! type={type(embedding[0])}")
            return await original_edge_similarity(driver, group_ids, search_filter, embedding, min_score, limit)

        su.node_similarity_search = node_similarity_search_debug
        su.edge_similarity_search = edge_similarity_search_debug
        logger.info("Monkey-patched search_utils to debug vector type.")
    except Exception as e:
        logger.exception("Failed to patch search_utils")
