#!/bin/bash
# Start all MCP servers on their configured ports using FastMCP HTTP transport

set -e

# Maths server
export MCP_SERVER_PORT=8001
nohup python3 servers/maths_server.py > maths_server.log 2>&1 &
echo "Maths MCP server started on port 8001. Log: maths_server.log"

# Social server
export MCP_SERVER_PORT=8002
nohup python3 servers/social_server.py > social_server.log 2>&1 &
echo "Social MCP server started on port 8002. Log: social_server.log"

# Physics server
export MCP_SERVER_PORT=8003
nohup python3 servers/physics_server.py > physics_server.log 2>&1 &
echo "Physics MCP server started on port 8003. Log: physics_server.log"

sleep 2
echo "All MCP servers started."
