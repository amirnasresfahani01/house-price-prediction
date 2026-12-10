"""Offline integration tests for the narrowly scoped publication path."""
import base64
import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit, parse_qs

from scripts import baseline_docs_pilot as pilot

HEAD = "a" * 40

# Stable offline fixtures model an approved source snapshot. The production
# source hashes deliberately remain unchanged when live documentation changes.
FIXTURES = {
    "README.md": b"# Housing baseline\n\n### Evaluation protocol\n\nHistorical notes.\n",
    ".github/workflows/baseline.yml": b"steps:\n  - run: python -B -m unittest discover -s tests -v\n",
    "tests/test_baseline.py": b"class BaselineTests(unittest.TestCase): pass\n",
}
EXPECTED = {name: pilot.blob(raw) for name, raw in FIXTURES.items()}

class MockGitHub:
    def __init__(self):
        self.files = dict(FIXTURES)
        self.protected = True
        self.branch_exists = False
        self.pr_exists = False
        self.writes = []
        self.readme = None
        self.corrupt_readback = False

    def open(self, request, timeout):
        url = urlsplit(request.full_url)
        assert url.scheme == "https" and url.netloc == "api.github.com"
        prefix = "/repos/" + pilot.REPO
        assert url.path.startswith(prefix)
        path = url.path[len(prefix):]
        method = request.get_method()
        body = json.loads(request.data) if request.data else None
        if method != "GET":
            self.writes.append((method, path, body))
        if method == "GET" and path == "":
            data = {"full_name": pilot.REPO, "default_branch": "main", "private": False}
        elif method == "GET" and path == "/branches/main":
            data = {"protected": self.protected, "commit": {"sha": HEAD}}
        elif method == "GET" and path == "/pulls":
            data = [{"number": 123}] if self.pr_exists else []
        elif method == "GET" and path.startswith("/contents/"):
            name = path.removeprefix("/contents/")
            ref = parse_qs(url.query)["ref"][0]
            if ref == pilot.BRANCH:
                assert name == "README.md" and self.readme is not None
                raw = self.readme + (b"corrupt" if self.corrupt_readback else b"")
            else:
                assert ref == HEAD
                raw = self.files[name]
            data = {"content": base64.b64encode(raw).decode(), "sha": pilot.blob(raw)}
        elif method == "GET" and path == "/git/ref/heads/" + pilot.BRANCH:
            if not self.branch_exists:
                raise HTTPError(request.full_url, 404, "Not found", {}, None)
            data = {"ref": "refs/heads/" + pilot.BRANCH}
        elif method == "POST" and path == "/git/refs":
            assert body == {"ref": "refs/heads/" + pilot.BRANCH, "sha": HEAD}
            self.branch_exists = True
            data = body
        elif method == "PUT" and path == "/contents/README.md":
            assert body["branch"] == pilot.BRANCH and body["sha"] == pilot.SOURCES["README.md"]
            self.readme = base64.b64decode(body["content"])
            data = {"commit": {"sha": "b" * 40}}
        elif method == "POST" and path == "/pulls":
            assert body["head"] == pilot.BRANCH and body["base"] == "main" and body["draft"] is True
            self.pr_exists = True
            data = {"draft": True, "base": {"ref": "main"}, "html_url": "https://github.com/" + pilot.REPO + "/pull/123"}
        else:
            raise AssertionError("Unexpected mock route: " + method + " " + path)
        return io.BytesIO(json.dumps(data).encode())


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.api = MockGitHub()
        self.sources_patch = patch.object(pilot, "SOURCES", EXPECTED)
        self.sources_patch.start()
        self.addCleanup(self.sources_patch.stop)
        self.env = {"GITHUB_REPOSITORY": pilot.REPO, "GITHUB_REF": "refs/heads/main",
                    "GITHUB_EVENT_NAME": "workflow_dispatch", "GH_TOKEN": "mock-only"}
        self.env_patch = patch.dict(os.environ, self.env, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.opener = patch.object(pilot.urllib.request, "build_opener", return_value=self.api)
        self.opener.start()
        self.addCleanup(self.opener.stop)

    def test_scoped_publish_and_idempotent_retry(self):
        pilot.publish()
        self.assertEqual([(m, p) for m, p, _ in self.api.writes],
                         [("POST", "/git/refs"), ("PUT", "/contents/README.md"), ("POST", "/pulls")])
        expected = FIXTURES["README.md"].replace(
            pilot.ANCHOR.encode(), pilot.ADDITION.encode() + pilot.ANCHOR.encode(), 1)
        self.assertEqual(self.api.readme, expected)
        self.assertEqual(self.api.readme.replace(pilot.ADDITION.encode(), b"", 1), self.api.files["README.md"])
        pilot.publish()
        self.assertEqual(len(self.api.writes), 3)

    def test_unprotected_main_refused(self):
        self.api.protected = False
        with self.assertRaises(SystemExit):
            pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_changed_source_refused(self):
        self.api.files["README.md"] += b"\nChanged"
        pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_changed_workflow_refused(self):
        self.api.files[".github/workflows/baseline.yml"] += b"\n# Changed"
        pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_changed_baseline_tests_refused(self):
        self.api.files["tests/test_baseline.py"] += b"\n# Changed"
        pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_already_documented_does_not_publish(self):
        self.api.files["README.md"] += b"\n" + pilot.COMMAND.encode()
        pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_existing_branch_refused(self):
        self.api.branch_exists = True
        with self.assertRaises(SystemExit):
            pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_wrong_event_refused(self):
        os.environ["GITHUB_EVENT_NAME"] = "pull_request"
        with self.assertRaises(SystemExit):
            pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_wrong_ref_refused(self):
        os.environ["GITHUB_REF"] = "refs/heads/another"
        with self.assertRaises(SystemExit):
            pilot.publish()
        self.assertEqual(self.api.writes, [])

    def test_corrupt_readback_does_not_create_pr(self):
        self.api.corrupt_readback = True
        with self.assertRaises(ValueError):
            pilot.publish()
        self.assertEqual(len(self.api.writes), 2)
        self.assertFalse(self.api.pr_exists)

if __name__ == "__main__":
    unittest.main()
