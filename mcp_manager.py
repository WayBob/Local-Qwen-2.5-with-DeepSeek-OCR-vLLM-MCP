import json
import pathlib
import asyncio
from typing import Dict, List, Tuple
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient


# Define paths relative to this file
current_dir = pathlib.Path(__file__).resolve().parent
MCP_CONFIG_PATH = current_dir / "mcp_config.json"


class RobustMCPClient:
    """
    Robust MCP client with fallback support
    
    Gracefully handles connection failures and provides detailed status reporting.
    Based on domainshifter's design pattern.
    """
    
    def __init__(self, server_configs: Dict):
        """
        Initialize with MCP server configurations
        
        Args:
            server_configs: Dict mapping server names to connection configs
        """
        self.server_configs = server_configs
        self.available_tools = []
        self.failed_servers = []
        self.successful_servers = []
    
    async def get_tools_with_fallback(self) -> Tuple[List[BaseTool], List[str], List[str]]:
        """
        Try to load tools from each server independently
        
        Returns:
            Tuple of (available_tools, successful_servers, failed_servers)
        """
        all_tools = []
        successful_servers = []
        failed_servers = []
        
        print("\n🔌 Connecting to MCP servers...")
        
        for server_name, config in self.server_configs.items():
            # Skip example configurations
            if server_name in ["comment", "examples"]:
                continue
            
            try:
                print(f"  - Attempting to connect: {server_name}...")
                
                # Create a clean config for the client, excluding custom keys
                client_config = config.copy()
                client_config.pop("description", None) # Safely remove 'description'

                # Create temporary client for single server
                single_server_config = {server_name: client_config}
                temp_client = MultiServerMCPClient(single_server_config)
                
                # Set timeout to avoid long waits
                # Increase timeout for slow MCP servers (e.g., npx downloads)
                tools = await asyncio.wait_for(
                    temp_client.get_tools(),
                    timeout=180.0  # Increased from 10s to 30s for npx
                )
                
                all_tools.extend(tools)
                successful_servers.append(server_name)
                
                description = config.get('description', 'No description')
                print(f"    ✅ Connected to {server_name}")
                print(f"       {description}")
                print(f"       Loaded {len(tools)} tools")
                
            except asyncio.TimeoutError:
                failed_servers.append(server_name)
                print(f"    ❌ Connection to {server_name} timed out (>10s)")
                
            except Exception as e:
                failed_servers.append(server_name)
                error_msg = str(e)[:100]
                print(f"    ❌ Connection to {server_name} failed: {error_msg}...")
        
        self.available_tools = all_tools
        self.successful_servers = successful_servers
        self.failed_servers = failed_servers
        
        return all_tools, successful_servers, failed_servers


def load_mcp_config() -> Dict:
    """
    Load MCP server configurations from JSON file
    
    Returns:
        Dict of server configurations with {PROJECT_ROOT} replaced
    """
    if not MCP_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"MCP configuration file not found: {MCP_CONFIG_PATH}\n"
            "Please create mcp_config.json"
        )
    
    with open(MCP_CONFIG_PATH, 'r', encoding='utf-8') as f:
        config_data = json.load(f)
    
    server_configs = config_data.get("mcpServers", {})
    
    if not server_configs:
        print("⚠️  Warning: No 'mcpServers' found in mcp_config.json")
        return {}
    
    # Replace {PROJECT_ROOT} placeholder with actual path
    project_root = current_dir
    
    for server_name, config in server_configs.items():
        # Skip metadata fields
        if server_name in ["comment", "examples"]:
            continue
        
        # Replace in command
        if "command" in config and isinstance(config["command"], str):
            config["command"] = config["command"].replace(
                "{PROJECT_ROOT}", 
                str(project_root)
            )
        
        # Replace in args
        if "args" in config and isinstance(config["args"], list):
            config["args"] = [
                arg.replace("{PROJECT_ROOT}", str(project_root)) 
                if isinstance(arg, str) else arg
                for arg in config["args"]
            ]
        
        # Replace in env
        if "env" in config and isinstance(config["env"], dict):
            for key, value in config["env"].items():
                if isinstance(value, str):
                    config["env"][key] = value.replace(
                        "{PROJECT_ROOT}", 
                        str(project_root)
                    )
    
    return server_configs


def get_mcp_client() -> RobustMCPClient:
    """
    Create a robust MCP client instance
    
    Returns:
        RobustMCPClient configured with servers from mcp_config.json
    """
    server_configs = load_mcp_config()
    
    # Remove metadata fields
    server_configs = {
        k: v for k, v in server_configs.items() 
        if k not in ["comment", "examples"]
    }
    
    if not server_configs:
        print("⚠️  Warning: No MCP servers configured")
    
    return RobustMCPClient(server_configs)


if __name__ == '__main__':
    """Test the MCP manager"""
    print("--- Testing MCP Manager ---\n")
    
    try:
        # Load configuration
        server_configs = load_mcp_config()
        print(f"✅ Loaded configuration for {len(server_configs)} servers")
        
        # Show configurations
        for name, config in server_configs.items():
            if name in ["comment", "examples"]:
                continue
            print(f"\n  📡 {name}:")
            print(f"     Transport: {config.get('transport')}")
            if 'url' in config:
                print(f"     URL: {config['url']}")
            if 'command' in config:
                print(f"     Command: {config['command']}")
        
        # Test client creation
        print("\n--- Creating Robust MCP Client ---")
        client = get_mcp_client()
        print(f"✅ Created RobustMCPClient with {len(client.server_configs)} servers\n")
        
        # Test tool loading
        async def test_connection():
            print("--- Testing MCP Server Connections ---")
            tools, successful, failed = await client.get_tools_with_fallback()
            
            print("\n📊 Connection Summary:")
            print(f"  ✅ Successful: {len(successful)} servers")
            for server in successful:
                print(f"     - {server}")
            
            if failed:
                print(f"  ❌ Failed: {len(failed)} servers")
                for server in failed:
                    print(f"     - {server}")
            
            print(f"\n  🛠️  Total tools loaded: {len(tools)}")
            if tools:
                print("\n  Available tools:")
                for tool in tools[:5]:  # Show first 5 tools
                    print(f"     - {tool.name}: {tool.description[:60]}...")
                if len(tools) > 5:
                    print(f"     ... and {len(tools) - 5} more")
        
        asyncio.run(test_connection())
        
    except Exception as e:
        import traceback
        print(f"\n❌ Error: {e}")
        traceback.print_exc()

