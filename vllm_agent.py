"""
vLLM Agent - LangGraph ReAct Agent with MCP Tools

Architecture:
- LLM: Local vLLM or Cloud API (user selectable)
- Tools: Multiple MCP servers
- Framework: LangGraph ReAct Agent
- Memory: Checkpointer with thread_id

Environment Variables (for cloud APIs):
- OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, etc.
- Loaded from .env file
"""

import asyncio
import click
import os
from datetime import datetime
from dotenv import load_dotenv

# Suppress gRPC logs to reduce noise
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"

from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# Load environment variables at the start
load_dotenv()
from llm_manager import (
    load_models_config,
    select_model_interactive,
    get_llm,
    create_system_prompt
)
from mcp_manager import get_mcp_client
from src.local_tools.local_tools import list_ocr_samples, create_ocr_workflow_tool


def print_welcome():
    """Print welcome banner"""
    print("\n" + "="*70)
    print("🤖 Local Qwen 2.5 with DeepSeek-OCR (vLLM & MCP)")
    print("="*70)
    print("💡 Features:")
    print("   - Support local vLLM and cloud API models")
    print("   - Multiple MCP servers for tools")
    print("   - Automatic conversation history management")
    print("   - ReAct agent with tool calling")
    print("="*70)


async def run_self_check(mcp_client, agent_executor):
    """
    Run self-check to verify MCP servers
    
    Args:
        mcp_client: RobustMCPClient instance
        agent_executor: LangGraph agent
    """
    print("\n" + "="*70)
    print("🔍 Running Self-Check")
    print("="*70)
    
    # Simple connectivity test - just try to get tools
    print("\n📋 MCP Server Status:")
    if mcp_client.successful_servers:
        print(f"  ✅ Connected servers ({len(mcp_client.successful_servers)}):")
        for server in mcp_client.successful_servers:
            print(f"     - {server}")
    
    if mcp_client.failed_servers:
        print(f"  ❌ Failed servers ({len(mcp_client.failed_servers)}):")
        for server in mcp_client.failed_servers:
            print(f"     - {server}")
    
    print(f"\n  🛠️  Total available tools: {len(mcp_client.available_tools)}")
    
    if len(mcp_client.available_tools) > 0:
        print("  📝 Sample tools:")
        for tool in mcp_client.available_tools[:3]:
            print(f"     - {tool.name}: {tool.description[:50]}...")
    
    print("\n" + "="*70)
    print("✅ Self-Check Complete")
    print("="*70)


async def interactive_chat_session(model_config: dict, enable_self_check: bool):
    """
    Main interactive chat session
    
    Args:
        model_config: Selected model configuration
        enable_self_check: Whether to run initial self-check
    """
    print(f"\n🧠 Initializing model: {model_config['name']}")
    
    try:
        # Step 1: Create LLM instance
        llm = get_llm(model_config)
        print("✅ LLM instance created")
        
        # Step 2: Load MCP tools
        print("\n🛠️  Loading MCP tools...")
        mcp_client = get_mcp_client()
        
        tools, successful_servers, failed_servers = await mcp_client.get_tools_with_fallback()
        
        # --- Smart Tool Logic for OCR ---
        # Find the remote OCR tool if it exists
        remote_ocr_tool = None
        filtered_tools = []
        for t in tools:
            if t.name == "deepseek_ocr_extract":
                remote_ocr_tool = t
            else:
                filtered_tools.append(t)
        
        # Enhance with local capabilities using factory
        if remote_ocr_tool:
            smart_ocr_tool = create_ocr_workflow_tool(remote_ocr_tool)
            filtered_tools.append(smart_ocr_tool)
            tools = filtered_tools
        
        # Add other local tools
        tools.append(list_ocr_samples)
        
        if len(tools) == 0:
            print("\n⚠️  Warning: No tools available!")
            print("   Agent will run in basic conversation mode.")
            print("   Check mcp_config.json and MCP server status.")
        
        # Step 3: Create checkpointer for memory
        checkpointer = MemorySaver()
        
        # Step 4: Create ReAct agent
        print("\n🤖 Creating ReAct Agent...")
        agent_executor = create_react_agent(
            model=llm,
            tools=tools,
            prompt=create_system_prompt(),
            checkpointer=checkpointer
        )
        print("✅ Agent created successfully")
        
        # Step 5: Run self-check if enabled
        if enable_self_check:
            await run_self_check(mcp_client, agent_executor)
        
    except Exception as e:
        import traceback
        print(f"\n❌ Setup failed: {e}")
        traceback.print_exc()
        return
    
    # Step 6: Interactive chat loop
    print("\n" + "="*70)
    print("💬 Interactive Chat Mode")
    print("="*70)
    print("Commands:")
    print("  /model  - Switch to a different model")
    print("  /new    - Start a new conversation (new thread)")
    print("  quit    - Exit the program")
    print("="*70)
    
    # Generate unique thread_id for this session
    thread_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    config = {"configurable": {"thread_id": thread_id}}
    
    print(f"\n💾 Session ID: {thread_id}")
    print("💡 All messages in this session will be remembered\n")
    
    while True:
        try:
            user_input = input("👤 You: ").strip()
            
            # Handle commands
            if user_input.lower() in ["quit", "exit", "q"]:
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == "/model":
                print("\n🔄 Switching model...")
                models = load_models_config()
                new_model_config = select_model_interactive(models)
                
                try:
                    llm = get_llm(new_model_config)
                    agent_executor = create_react_agent(
                        llm,
                        tools,
                        prompt=create_system_prompt(),
                        checkpointer=checkpointer
                    )
                    model_config = new_model_config
                    print(f"\n✅ Switched to: {model_config['name']}")
                    print("💡 Conversation history preserved\n")
                except Exception as e:
                    print(f"❌ Failed to switch model: {e}")
                    print("🔄 Keeping current model\n")
                
                continue
            
            if user_input.lower() == "/new":
                # Start new conversation with new thread_id
                thread_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                config = {"configurable": {"thread_id": thread_id}}
                print(f"\n🆕 New conversation started")
                print(f"💾 Session ID: {thread_id}\n")
                continue
            
            if not user_input:
                continue
            
            # Process user input with agent
            print("\n" + "─"*70)
            print("🤖 Agent is thinking...")
            print("─"*70)
            
            try:
                # Use streaming to show agent's process
                final_response = ""
                
                async for chunk in agent_executor.astream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                    stream_mode="updates"
                ):
                    # Extract agent's response
                    for key, value in chunk.items():
                        # DEBUG: Print raw chunk info to see what's happening
                        # print(f"DEBUG Chunk: key={key}, keys={list(value.keys())}")
                        
                        if isinstance(value, dict) and "messages" in value:
                            for msg in value["messages"]:
                                # DEBUG: Print message type
                                # print(f"DEBUG Msg: type={getattr(msg, 'type', 'unknown')}, content_len={len(str(msg.content))}")
                                
                                # Show tool calls
                                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                                    for tool_call in msg.tool_calls:
                                        print(f"🔧 Calling tool: {tool_call['name']}")
                                        if 'args' in tool_call:
                                            print(f"   Args: {tool_call['args']}")
                                
                                # Show tool outputs (NEW)
                                if hasattr(msg, 'type') and msg.type == 'tool':
                                    # Truncate long outputs for display
                                    content = str(msg.content)
                                    if len(content) > 500:
                                        display_content = content[:500] + f"... ({len(content)-500} more chars)"
                                    else:
                                        display_content = content
                                    print(f"✅ Tool Output: {display_content}")

                                # Update final response
                                if hasattr(msg, 'content') and msg.content and msg.type == 'ai':
                                    final_response = msg.content
                
                # Print final response
                print("\n" + "─"*70)
                if final_response:
                    clean_text = final_response
                    # The response content might be a string representation of a list of dicts
                    # or an actual list of dicts. We need to parse it to get the clean text.
                    if isinstance(final_response, str):
                        try:
                            import ast
                            parsed_response = ast.literal_eval(final_response)
                            if isinstance(parsed_response, list) and len(parsed_response) > 0:
                                first_item = parsed_response[0]
                                if isinstance(first_item, dict) and 'text' in first_item:
                                    clean_text = first_item['text']
                        except (ValueError, SyntaxError):
                            # It's just a normal string, do nothing
                            pass
                    elif isinstance(final_response, list) and len(final_response) > 0:
                        first_item = final_response[0]
                        if isinstance(first_item, dict) and 'text' in first_item:
                            clean_text = first_item['text']

                    print(f"🤖 Assistant:\n{clean_text}")
                else:
                    print("🤖 Assistant: (No response generated)")
                print("─"*70 + "\n")
                
            except Exception as e:
                import traceback
                print(f"\n❌ Error during agent execution: {e}")
                traceback.print_exc()
                print()
        
        except KeyboardInterrupt:
            print("\n\n👋 Session interrupted. Goodbye!")
            break
        except EOFError:
            print("\n\n👋 Goodbye!")
            break


@click.command()
@click.option(
    '--model',
    'model_id',
    default=None,
    help="Model ID to use (e.g., 'vllm/gpt-oss-20b', 'openai/gpt-4o')"
)
@click.option(
    '--no-self-check',
    'disable_self_check',
    is_flag=True,
    default=False,
    help="Disable initial self-check"
)
@click.option(
    '--temperature',
    type=float,
    default=0.7,
    help="Temperature for model generation (default: 0.7)"
)
def cli(model_id, disable_self_check, temperature):
    """
    Local Qwen 2.5 with DeepSeek-OCR (vLLM & MCP)
    
    Examples:
        python vllm_agent.py
        python vllm_agent.py --model vllm/qwen2.5-14b-instruct-awq
        python vllm_agent.py --no-self-check
        python vllm_agent.py --temperature 0.3
    """
    print_welcome()
    
    try:
        # Load available models
        models = load_models_config()
        
        if not models:
            print("❌ Error: No models found in models_config.json")
            return
        
        # Select model
        if model_id:
            # Find model by ID
            selected_model = None
            for model in models:
                if model['id'] == model_id:
                    selected_model = model
                    break
            
            if not selected_model:
                print(f"❌ Error: Model '{model_id}' not found")
                print(f"Available models: {[m['id'] for m in models]}")
                return
        else:
            # Interactive selection
            selected_model = select_model_interactive(models)
        
        print(f"\n✅ Selected: {selected_model['name']}")
        
        # Run interactive session
        enable_self_check = not disable_self_check
        asyncio.run(interactive_chat_session(selected_model, enable_self_check))
        
    except Exception as e:
        import traceback
        print(f"\n❌ Fatal error: {e}")
        traceback.print_exc()
    finally:
        print("\n✅ Agent session ended")


if __name__ == "__main__":
    cli()

