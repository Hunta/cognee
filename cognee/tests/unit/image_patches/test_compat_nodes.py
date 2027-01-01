"""Compat node routes and string graph ids, brought in from the live image."""

import importlib

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1 import compat_nodes
from cognee.api.v1.datasets.routers.get_datasets_router import GraphEdgeDTO, GraphNodeDTO


class FakeEngine:
    def __init__(self):
        self.nodes, self.edges = [], []

    async def add_nodes(self, rows):
        self.nodes.extend(rows)

    async def add_edges(self, edges):
        self.edges.extend(edges)

    async def get_graph_data(self):
        return [(row.id, row.model_dump()) for row in self.nodes], self.edges


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()

    async def get_engine():
        return fake

    monkeypatch.setattr(compat_nodes, "get_graph_engine", get_engine)
    return fake


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(compat_nodes.router, prefix="/api/v1")
    return TestClient(app)


AUTH = {"Authorization": "Bearer test-value"}
NODE = {"node_id": "t1", "node_type": "Token", "properties": {"name": "one", "owner": "a"}}


@pytest.mark.parametrize("path", ["/api/v1/nodes", "/api/v1/relationships", "/api/v1/query/nodes"])
def test_rejected_without_a_configured_token(monkeypatch, client, engine, path):
    monkeypatch.delenv(compat_nodes.COMPAT_TOKEN_ENV, raising=False)
    assert client.post(path, json={}, headers=AUTH).status_code == 401
    assert not engine.nodes and not engine.edges


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic test-value"}]
)
def test_rejected_with_a_bad_header(monkeypatch, client, engine, headers):
    monkeypatch.setenv(compat_nodes.COMPAT_TOKEN_ENV, "test-value")
    assert client.post("/api/v1/nodes", json=NODE, headers=headers).status_code == 401
    assert not engine.nodes


def test_store_link_and_query(monkeypatch, client, engine):
    monkeypatch.setenv(compat_nodes.COMPAT_TOKEN_ENV, "test-value")
    assert client.post("/api/v1/nodes", json=NODE, headers=AUTH).status_code == 200
    link = {"from_id": "t1", "to_id": "t2", "relationship_type": "ISSUED_BY"}
    assert client.post("/api/v1/relationships", json=link, headers=AUTH).status_code == 200
    assert engine.edges == [("t1", "t2", "ISSUED_BY", {})]
    query = {"node_type": "Token", "filters": {"owner": "a"}}
    found = client.post("/api/v1/query/nodes", json=query, headers=AUTH).json()["nodes"]
    assert [node["node_id"] for node in found] == ["t1"]
    query["filters"] = {"owner": "b"}
    assert client.post("/api/v1/query/nodes", json=query, headers=AUTH).json()["nodes"] == []


def test_app_registers_the_routes():
    app = importlib.import_module("cognee.api.client").app
    paths = set(app.openapi()["paths"])
    assert {"/api/v1/nodes", "/api/v1/relationships", "/api/v1/query/nodes"} <= paths


def test_graph_dtos_take_ids_that_are_not_uuids():
    assert GraphNodeDTO(id="t1", label="one", type="Token", properties={}).id == "t1"
    assert GraphEdgeDTO(source="t1", target="t2", label="ISSUED_BY").target == "t2"
