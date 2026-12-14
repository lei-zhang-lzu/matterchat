"""Check the demo client's HTTP methods and paths without importing the GPU stack.

Run from the repository root: python -m unittest discover -s tests
"""
import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "miniprogram/utils/api.js"
SERVER = ROOT / "MatterChat_code/api/main.py"


def client_routes(source):
    """Extract literal and template paths from the client's request helper calls."""
    calls = re.finditer(
        r"""\brequest\(\s*(['"`])(/api/[^'"`]+)\1\s*,\s*['"]([A-Z]+)['"]""",
        source,
    )
    return {(m[3], re.sub(r"\$\{[^}]+\}", "{}", m[2])) for m in calls}


def server_routes(source):
    routes = set()
    for node in ast.parse(source).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call) or not dec.args:
                continue
            method = dec.func
            if not (isinstance(method, ast.Attribute) and isinstance(method.value, ast.Name)
                    and method.value.id == "app"):
                continue
            path = dec.args[0]
            if isinstance(path, ast.Constant) and isinstance(path.value, str):
                routes.add((method.attr.upper(), re.sub(r"\{[^}]+\}", "{}", path.value)))
    return routes


class MiniprogramRoutes(unittest.TestCase):
    def test_demo_contract(self):
        required = {
            ("GET", "/api/health"),
            ("POST", "/api/session/upload-cif"),
            ("POST", "/api/session/fetch-mp"),
            ("POST", "/api/chat"),
            ("POST", "/api/chat/async"),
            ("GET", "/api/chat/jobs/{}"),
            ("POST", "/api/chat/jobs/{}/cancel"),
        }
        client = client_routes(CLIENT.read_text(encoding="utf-8-sig"))
        self.assertFalse(required - client, f"Missing demo calls: {required - client}")
        server = server_routes(SERVER.read_text(encoding="utf-8-sig"))
        self.assertFalse(client - server, f"No matching FastAPI route: {client - server}")

    def test_method_mismatch_is_detected(self):
        calls = client_routes('request(`/api/chat/jobs/${id}`, "GET", null)')
        routes = server_routes('@app.post("/api/chat/jobs/{job_id}")\nasync def job(): pass')
        self.assertEqual(calls - routes, {("GET", "/api/chat/jobs/{}")})


if __name__ == "__main__":
    unittest.main()
