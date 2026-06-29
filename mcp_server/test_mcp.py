#!/usr/bin/env python3
"""
Test Graphiti MCP server with Bedrock.
"""

import asyncio
import json
import time

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def test_mcp():
    # Connect to the MCP server (HTTP endpoint)
    async with streamablehttp_client("http://localhost:8000/mcp/") as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Add a test memory
            print("📝 Adding test memory...")
            result = await session.call_tool(
                "add_memory",
                arguments={
                    "name": "Test Episode",
                    "episode_body": "John works at Acme Corp as a software engineer. He lives in New York.",
                    "source": "text",
                    "source_description": "test input",
                }
            )
            print(f"Result: {result}\n")

            # Wait for processing (episodes are processed asynchronously)
            print("⏳ Waiting 20 seconds for processing...")
            await asyncio.sleep(20)

            # 2. Search for nodes
            print("\n🔍 Searching for 'John'...")
            result = await session.call_tool(
                "search_nodes",
                arguments={
                    "query": "John",
                    "max_nodes": 5
                }
            )
            content = result.content
            if content and len(content) > 0:
                text = content[0].text
                try:
                    data = json.loads(text)
                    if "error" in data:
                        print(f"❌ Error: {data['error']}")
                    else:
                        print(f"Found nodes: {json.dumps(data, indent=2)}")
                except json.JSONDecodeError:
                    print(f"Raw response: {text}")
            else:
                print("No search results")

            # 3. Search facts
            print("\n🔍 Searching facts about 'Acme'...")
            result = await session.call_tool(
                "search_memory_facts",
                arguments={
                    "query": "Acme",
                    "max_facts": 5
                }
            )
            if result.content:
                text = result.content[0].text
                try:
                    data = json.loads(text)
                    if "error" in data:
                        print(f"❌ Error: {data['error']}")
                    else:
                        print(f"Facts found: {json.dumps(data, indent=2)}")
                except json.JSONDecodeError:
                    print(f"Raw response: {text}")

            # 4. Optional: get episodes to confirm
            print("\n📋 Getting episodes...")
            result = await session.call_tool(
                "get_episodes",
                arguments={"max_episodes": 3}
            )
            if result.content:
                print(result.content[0].text)

            print("\n✅ Test complete. Check the server logs for Bedrock API calls.")


if __name__ == "__main__":
    asyncio.run(test_mcp())
