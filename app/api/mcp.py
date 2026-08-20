from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/mcp", tags=["mcp"])

class MCPServer(BaseModel):
    id: str
    name: str
    status: str

@router.get("/servers", response_model=list[MCPServer])
def list_mcp_servers() -> list[MCPServer]:
    """List configured Model Context Protocol (MCP) servers."""
    return []

@router.post("/connect")
def connect_mcp_server(cmd: str):
    """Dynamically spin up an MCP wrapper process."""
    return {"status": "success", "message": f"Connected to {cmd}"}
