"""One-off, opt-in documentation pilot. Never modifies main or merges a PR."""
import argparse
import base64
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request

REPO = "amirnasresfahani01/house-price-prediction"
BRANCH = "docs/lifeos-baseline-test-command"
COMMAND = "python -B -m unittest discover -s tests -v"
ANCHOR = "### Evaluation protocol\n"
SOURCES = {
    "README.md": "b0ac633159fc8b5ad91822fdfaf61ce651314200",
    ".github/workflows/baseline.yml": "385de3744f989498f3e0246bfb81d67766b06c48",
    "tests/test_baseline.py": "5a1e474399251499788e79a87feee1ccf71b9dc0",
}
FENCE = chr(96) * 3
ADDITION = (
    "### Run the automated tests\n\n"
    "After installing the baseline dependencies in the Python 3.12 environment above, "
    "run from the repository root:\n\n"
    + FENCE + "bash\n" + COMMAND + "\n" + FENCE + "\n\n"
    "This is the unit-test command used by the "
    "[baseline CI workflow](.github/workflows/baseline.yml) on Ubuntu and Windows. "
    "It discovers tests under " + chr(96) + "tests/" + chr(96) +
    ", including [the baseline tests](tests/test_baseline.py). "
    "Running the regression baseline itself is a separate command.\n\n"
)

def blob(data):
    return hashlib.sha1(("blob " + str(len(data)) + "\0").encode() + data).hexdigest()

def plan(files, expected):
    readme = files["README.md"].decode("utf-8")
    if COMMAND in readme:
        return "already_documented", None
    if any(blob(files[p]) != expected[p] for p in expected):
        return "source_changed_review_required", None
    if (COMMAND not in files[".github/workflows/baseline.yml"].decode("utf-8")
            or "class BaselineTests(unittest.TestCase)" not in files["tests/test_baseline.py"].decode("utf-8")
            or readme.count(ANCHOR) != 1):
        return "source_validation_failed", None
    updated = readme.replace(ANCHOR, ADDITION + ANCHOR, 1)
    if updated.replace(ADDITION, "", 1) != readme:
        raise ValueError("unexpected diff")
    return "planned", updated.encode()

def self_test():
    f = {"README.md": ("prefix\n" + ANCHOR + "suffix\n").encode(),
         ".github/workflows/baseline.yml": COMMAND.encode(),
         "tests/test_baseline.py": b"class BaselineTests(unittest.TestCase): pass\n"}
    expected = {p: blob(v) for p, v in f.items()}
    status, data = plan(f, expected)
    assert status == "planned" and data.replace(ADDITION.encode(), b"", 1) == f["README.md"]
    assert plan(dict(f, **{"README.md": data}), expected)[0] == "already_documented"
    assert plan(dict(f, **{"README.md": b"modified"}), expected)[0] == "source_changed_review_required"
    bad = dict(f, **{"tests/test_baseline.py": b"missing"})
    assert plan(bad, {p: blob(v) for p, v in bad.items()})[0] == "source_validation_failed"
    assert BRANCH != "main" and BRANCH.startswith("docs/")
    assert blob(b"hello") == "b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0"
    print("Self-tests passed: 6/6")

def audit():
    # Hash the committed bytes, independent of checkout line-ending conversion.
    files = {p: subprocess.check_output(["git", "show", "HEAD:" + p]) for p in SOURCES}
    status, data = plan(files, SOURCES)
    print("Audit:", status)
    if data:
        print("Proposed README blob:", blob(data))
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write("plan=" + ("true" if status == "planned" else "false") + "\n")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
        out.write("## Baseline documentation audit\n\nStatus: " + status + "\n")

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def publish():
    if (os.environ.get("GITHUB_REPOSITORY") != REPO or
            os.environ.get("GITHUB_REF") != "refs/heads/main" or
            os.environ.get("GITHUB_EVENT_NAME") not in {"schedule", "workflow_dispatch"}):
        raise SystemExit("Publish denied outside the authorized repository and event.")
    token = os.environ["GH_TOKEN"]
    opener = urllib.request.build_opener(NoRedirect())
    count = 0

    def request(method, path, body=None):
        nonlocal count
        count += 1
        if count > 12:
            raise ValueError("request cap exceeded")
        allowed = method == "GET" or (
            method == "POST" and path == "/git/refs" and
            body.get("ref") == "refs/heads/" + BRANCH
        ) or (
            method == "PUT" and path == "/contents/README.md" and body.get("branch") == BRANCH
        ) or (
            method == "POST" and path == "/pulls" and body.get("head") == BRANCH and
            body.get("base") == "main" and body.get("draft") is True
        )
        if not allowed:
            raise ValueError("operation denied")
        raw = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            "https://api.github.com/repos/" + REPO + path,
            data=raw, method=method,
            headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json",
                     "User-Agent": "BaselineDocsPilot/1.0"})
        with opener.open(req, timeout=15) as response:
            data = response.read(1000001)
            if len(data) > 1000000:
                raise ValueError("response cap exceeded")
            return json.loads(data)

    def fetch(path, ref):
        a = request("GET", "/contents/" + path + "?ref=" + urllib.parse.quote(ref, safe=""))
        b = base64.b64decode(a["content"])
        if blob(b) != a["sha"]:
            raise ValueError("blob verification failed")
        return b

    meta = request("GET", "")
    main = request("GET", "/branches/main")
    if meta["full_name"] != REPO or meta["default_branch"] != "main" or meta["private"]:
        raise SystemExit("Unexpected repository configuration.")
    if not main.get("protected"):
        raise SystemExit("Main branch protection required.")
    existing = request("GET", "/pulls?state=all&head=" +
                       urllib.parse.quote(REPO.split("/")[0] + ":" + BRANCH, safe="") + "&per_page=10")
    if existing:
        print("Existing PR:", existing[0]["number"])
        return
    head = main["commit"]["sha"]
    files = {path: fetch(path, head) for path in SOURCES}
    status, updated = plan(files, SOURCES)
    if status != "planned":
        print("No write:", status)
        return
    try:
        request("GET", "/git/ref/heads/" + BRANCH)
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            raise
    else:
        raise SystemExit("Existing branch requires review; no overwrite.")
    request("POST", "/git/refs", {"ref": "refs/heads/" + BRANCH, "sha": head})
    request("PUT", "/contents/README.md", {
        "message": "docs: document existing regression baseline tests",
        "content": base64.b64encode(updated).decode(),
        "sha": SOURCES["README.md"], "branch": BRANCH})
    if fetch("README.md", BRANCH) != updated:
        raise ValueError("post-write verification failed")
    pr = request("POST", "/pulls", {
        "title": "Document existing regression baseline tests",
        "body": "Documentation-only proposal. The command matches the existing baseline CI workflow. Review CI before merging.",
        "head": BRANCH, "base": "main", "draft": True})
    if not pr["draft"] or pr["base"]["ref"] != "main":
        raise ValueError("unexpected pull request state")
    print("Draft PR:", pr["html_url"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.audit:
        audit()
    else:
        publish()
