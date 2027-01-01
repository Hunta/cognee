"""Node and relationship routes for the Octelium token layer (#390, HER-224).

The gateway's cognee_client stores ZTNA tokens and governance actions as graph nodes and links them with
relationships. These routes give it that surface on top of Cognee's graph engine:

  POST /api/v1/nodes            create or update a node
  POST /api/v1/relationships    create an edge between two nodes
  POST /api/v1/query/nodes      list nodes of a type matching property filters
"""

import hmac
import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from cognee.infrastructure.databases.graph import get_graph_engine

# Shared secret the gateway sends as "Authorization: Bearer <token>". Read from the environment only.
# If it is unset, every compat call is rejected (fail closed).
COMPAT_TOKEN_ENV = "COGNEE_COMPAT_TOKEN"


def require_compat_token(authorization: Optional[str] = Header(default=None)) -> None:
    """Reject any compat call that does not present the configured bearer token."""
    expected = os.environ.get(COMPAT_TOKEN_ENV, "")
    if not expected:
        raise HTTPException(status_code=401, detail="compat routes disabled: token not configured",
                            headers={"WWW-Authenticate": "Bearer"})
    scheme, _, presented = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not presented or not hmac.compare_digest(presented.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="invalid or missing bearer token",
                            headers={"WWW-Authenticate": "Bearer"})


router = APIRouter(dependencies=[Depends(require_compat_token)])


class GraphNode(BaseModel):
    """A node row for the Ladybug adapter: core fields plus free-form properties."""

    model_config = ConfigDict(extra="allow")

    id: str
    name: str
    type: str


class NodeIn(BaseModel):
    node_id: str
    node_type: str
    properties: Dict[str, Any] = Field(default_factory=dict)


class RelationshipIn(BaseModel):
    from_id: str
    to_id: str
    relationship_type: str
    properties: Dict[str, Any] = Field(default_factory=dict)


class NodeQueryIn(BaseModel):
    node_type: str
    filters: Dict[str, Any] = Field(default_factory=dict)
    limit: int = 100


@router.post("/nodes")
async def create_node(body: NodeIn):
    engine = await get_graph_engine()
    props = dict(body.properties)
    name = str(props.pop("name", body.node_id))
    props.pop("id", None)
    props.pop("type", None)
    row = GraphNode(id=body.node_id, name=name, type=body.node_type, **props)
    await engine.add_nodes([row])
    return {"node_id": body.node_id, "node_type": body.node_type, "status": "stored"}


@router.post("/relationships")
async def create_relationship(body: RelationshipIn):
    engine = await get_graph_engine()
    await engine.add_edges([(body.from_id, body.to_id, body.relationship_type, dict(body.properties))])
    return {"from_id": body.from_id, "to_id": body.to_id, "relationship_type": body.relationship_type, "status": "stored"}


@router.post("/query/nodes")
async def query_nodes(body: NodeQueryIn):
    engine = await get_graph_engine()
    nodes, _edges = await engine.get_graph_data()
    out = []
    for node_id, props in nodes:
        if props.get("type") != body.node_type:
            continue
        if all(props.get(k) == v for k, v in body.filters.items()):
            out.append({"node_id": str(node_id), "node_type": body.node_type, "properties": props})
            if len(out) >= body.limit:
                break
    return {"nodes": out}
