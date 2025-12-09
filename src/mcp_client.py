"""
MCP Client Module.
Handles multi-domain server orchestration and tool execution.
"""

import subprocess
import time
import requests
import yaml
from pathlib import Path
from typing import Dict, Any
from .config import Config


class MCPClient:
    """Multi-domain MCP client for tool execution across knowledge domains via FastMCP HTTP API."""

    def __init__(self, config_path: str = None):
        """
        Initialize MCPClient.
        
        Args:
            config_path: Path to servers config (default from config)
        """
        self.config_path = config_path or Config.SERVERS_CONFIG_PATH
        self.config: Dict[str, Any] = {}
        self.processes: Dict[str, subprocess.Popen] = {}
        self._load_config()

    def _load_config(self) -> None:
        """Load YAML configuration file."""
        try:
            with open(self.config_path, "r") as f:
                self.config = yaml.safe_load(f)
            print("[INFO] Servers config loaded")
        except Exception as e:
            raise RuntimeError(f"Failed to load config: {e}")

    def get_server_url(self, domain: str) -> str:
        """Get the server URL for a domain."""
        port = self.config["servers"][domain]["port"]
        return f"http://127.0.0.1:{port}"

    def start_server(self, domain: str) -> None:
        """
        Start a server process for a domain.
        
        Args:
            domain: Domain name (maths, physics, social)
            
        Raises:
            RuntimeError: If server fails to start
        """
        if domain in self.processes:
            return

        if domain not in self.config.get("servers", {}):
            raise ValueError(f"Domain '{domain}' not configured")

        server_path = self.config["servers"][domain]["server_path"]
        abs_path = Config.PROJECT_ROOT / server_path

        if not abs_path.exists():
            raise FileNotFoundError(f"Server file not found: {abs_path}")

        try:
            process = subprocess.Popen(
                ["python3", str(abs_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.processes[domain] = process
            time.sleep(1)
            print(f"[INFO] Started {domain} server")
        except Exception as e:
            raise RuntimeError(f"Failed to start {domain} server: {e}")

    def start_all(self) -> None:
        """Start all configured servers."""
        for domain in self.config.get("servers", {}):
            try:
                self.start_server(domain)
            except Exception as e:
                print(f"[WARN] Failed to start {domain}: {e}")

    def stop_all(self) -> None:
        """Stop all running servers."""
        for domain, proc in self.processes.items():
            try:
                proc.terminate()
                proc.wait(timeout=5)
                print(f"[INFO] Stopped {domain} server")
            except subprocess.TimeoutExpired:
                proc.kill()
                print(f"[WARN] Killed {domain} server (timeout)")
            except Exception as e:
                print(f"[WARN] Error stopping {domain}: {e}")

    def call_tool(
        self,
        domain: str,
        tool: str,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Call a tool on a FastMCP server via HTTP POST.
        
        Args:
            domain: Domain name
            tool: Tool function name
            params: Tool parameters
            
        Returns:
            Tool result dictionary
        """
        url = f"{self.get_server_url(domain)}/tools/{tool}"
        try:
            response = requests.post(url, json=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"error": f"Error calling {domain}.{tool} via FastMCP: {str(e)}"}

    def get_available_tools(self, domain: str) -> list:
        """
        Get available tools for a domain from FastMCP server.
        
        Args:
            domain: Domain name
            
        Returns:
            List of available tool definitions
        """
        url = f"{self.get_server_url(domain)}/tools"
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"[WARN] Error getting tools for {domain}: {e}")
            return []
