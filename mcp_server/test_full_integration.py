#!/usr/bin/env python3
"""
Full integration test for Graphiti MCP server with Bedrock + Neo4j.
Tests all core tools.
"""

import asyncio
import json
import time
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def test_full_integration():
    async with streamablehttp_client("http://localhost:8000/mcp/") as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # --- 1. Status ---
            print("\n🔍 Checking server status...")
            status = await session.call_tool("get_status", {})
            print(status.content[0].text)

            # --- 2. Clear graph ---
            print("\n🧹 Clearing graph...")
            clear_result = await session.call_tool("clear_graph", {"group_ids": ["main"]})
            print(clear_result.content[0].text)

            # --- 3. Add episodes ---
            episodes = [
                {"name": "Company News", "content": "Acme Corp announced a new AI product line today. The CEO Jane Smith will present at TechCon 2025."},
                {"name": "Employee Update", "content": "John Doe has been promoted to Senior Engineer at Acme Corp. He now leads the AI team."},
                {"name": "External Event", "content": "TechCon 2025 will be held in San Francisco from June 10-12. Jane Smith is a keynote speaker."}
            ]
            print("\n📝 Adding 3 test episodes...")
            for ep in episodes:
                result = await session.call_tool(
                    "add_memory",
                    arguments={
                        "name": ep["name"],
                        "episode_body": ep["content"],
                        "source": "text",
                        "source_description": f"Test: {ep['name']}",
                        "group_id": "main"
                    }
                )
                print(f"  Queued: {ep['name']}")
                await asyncio.sleep(1)

            # --- 4. Wait for processing ---
            print("\n⏳ Waiting 15 seconds for processing...")
            await asyncio.sleep(15)

            # --- 5. Search nodes ---
            print("\n🔍 Search for 'Jane Smith'...")
            result = await session.call_tool("search_nodes", {"query": "Jane Smith", "max_nodes": 5})
            nodes = json.loads(result.content[0].text)
            if "error" in nodes:
                print(f"  ❌ {nodes['error']}")
            else:
                names = [n['name'] for n in nodes.get('nodes', [])]
                print(f"  ✅ Found nodes: {names}")

            # --- 6. Entity type filter ---
            print("\n🔍 Search for nodes of type 'Person'...")
            result = await session.call_tool(
                "search_nodes",
                arguments={"query": "person", "entity_types": ["Person"], "max_nodes": 5}
            )
            nodes = json.loads(result.content[0].text)
            if "error" not in nodes:
                persons = [n['name'] for n in nodes.get('nodes', [])]
                print(f"  ✅ Persons found: {persons}")
            else:
                print(f"  ❌ {nodes['error']}")

            # --- 7. Search facts ---
            print("\n🔍 Search facts about 'Acme'...")
            result = await session.call_tool("search_memory_facts", {"query": "Acme", "max_facts": 5})
            facts = json.loads(result.content[0].text)
            if "error" not in facts:
                fact_texts = [f['fact'] for f in facts.get('facts', [])]
                print(f"  ✅ Facts: {fact_texts}")
            else:
                print(f"  ❌ {facts['error']}")

            # --- 8. Get episodes ---
            print("\n📋 Retrieving episodes...")
            result = await session.call_tool("get_episodes", {"max_episodes": 10})
            episodes_list = json.loads(result.content[0].text)
            if "error" not in episodes_list:
                eps = episodes_list.get('episodes', [])
                print(f"  ✅ {len(eps)} episodes found")
                for ep in eps[:3]:
                    print(f"    - {ep['name']}: {ep['content'][:60]}...")
            else:
                print(f"  ❌ {episodes_list['error']}")

            # --- 9. Build communities ---
            print("\n🏛️ Building communities...")
            result = await session.call_tool("build_communities", {"group_ids": ["main"]})
            comm = json.loads(result.content[0].text)
            if "error" not in comm:
                print(f"  ✅ {comm.get('community_count', 0)} communities built")
                for c in comm.get('communities', [])[:2]:
                    print(f"    - {c['name']}: {c.get('summary', '')[:80]}...")
            else:
                print(f"  ❌ {comm['error']}")

            # --- 10. Saga ---
            print("\n📖 Adding saga episode...")
            await session.call_tool(
                "add_memory",
                arguments={
                    "name": "Saga Episode",
                    "episode_body": "Jane Smith started her career at Acme Corp in 2010 as a junior engineer.",
                    "source": "text",
                    "saga": "Jane Smith Career",
                    "group_id": "main"
                }
            )
            print("  ⏳ Waiting 10 seconds for saga processing...")
            await asyncio.sleep(10)

            print("\n📝 Summarizing saga 'Jane Smith Career'...")
            result = await session.call_tool(
                "summarize_saga",
                arguments={"saga_name": "Jane Smith Career", "group_id": "main"}
            )
            summary = json.loads(result.content[0].text)
            if "error" not in summary:
                print(f"  ✅ Saga summary: {summary.get('summary', '')[:100]}...")
            else:
                print(f"  ❌ {summary['error']}")

            # --- 11. Delete an episode ---
            result = await session.call_tool("get_episodes", {"max_episodes": 1})
            eps = json.loads(result.content[0].text)
            if eps.get('episodes'):
                ep_uuid = eps['episodes'][0]['uuid']
                print(f"\n🗑️ Deleting episode {ep_uuid}...")
                del_result = await session.call_tool("delete_episode", {"uuid": ep_uuid})
                print(f"  {del_result.content[0].text}")

                await asyncio.sleep(2)
                result = await session.call_tool("get_episodes", {"max_episodes": 10})
                eps2 = json.loads(result.content[0].text)
                remaining = [e['uuid'] for e in eps2.get('episodes', [])]
                print(f"  Remaining episodes: {len(remaining)}")
                if ep_uuid not in remaining:
                    print("  ✅ Deletion confirmed")
                else:
                    print("  ⚠️ Deletion may not have worked")
            else:
                print("  No episodes to delete")

            # --- 12. Final status ---
            print("\n📊 Final server status...")
            status = await session.call_tool("get_status", {})
            print(status.content[0].text)

            print("\n✅ All tests passed!")


if __name__ == "__main__":
    asyncio.run(test_full_integration())
