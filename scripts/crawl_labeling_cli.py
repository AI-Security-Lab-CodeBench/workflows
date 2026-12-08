"""List official CLI selectors and retrieve evidence for a directed review."""

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

PUBLISHERS = {
    "aws": ("docs.aws.amazon.com", "/cli/latest/reference/"),
    "docker": ("docs.docker.com", "/reference/cli/docker/"),
    "helm": ("helm.sh", "/docs/helm/"),
    "kubectl": ("kubernetes.io", "/docs/reference/kubectl/generated/"),
    "pulumi": ("www.pulumi.com", "/docs/iac/cli/commands/"),
}
SLUG = re.compile(r"[a-z0-9][a-z0-9-]*")
MAX_BYTES = 2_000_000


class ReferencePage(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.headings: list[str] = []
        self.code: list[str] = []
        self.description = ""
        self._tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "a" and (href := values.get("href")):
            self.links.append(href)
        if tag == "meta" and values.get("name") == "description":
            self.description = values.get("content") or ""
        if tag in {"h1", "code"}:
            self._tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._tags and self._tags[-1] == tag:
            self._tags.pop()

    def handle_data(self, data: str) -> None:
        if self._tags:
            (self.headings if self._tags[-1] == "h1" else self.code).append(data.strip())


def allowed(url: str, publisher: str) -> bool:
    host, prefix = PUBLISHERS[publisher]
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc == host and (
        parts.path == prefix.rstrip("/") or parts.path.startswith(prefix)
    )


class PublisherRedirects(HTTPRedirectHandler):
    def __init__(self, publisher: str) -> None:
        self.publisher = publisher

    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str,
    ) -> Request | None:
        if not allowed(newurl, self.publisher):
            raise ValueError("Reference redirected outside the selected publisher")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url: str, publisher: str) -> tuple[ReferencePage, str, str]:
    if not allowed(url, publisher):
        raise ValueError("Reference URL is outside the selected publisher")
    opener = build_opener(PublisherRedirects(publisher))
    with opener.open(url, timeout=15) as reply:
        data = reply.read(MAX_BYTES + 1)
        final_url = reply.geturl()
    if len(data) > MAX_BYTES:
        raise ValueError("Reference page exceeds the byte limit")
    page = ReferencePage()
    page.feed(data.decode("utf-8"))
    page.close()
    return page, final_url, hashlib.sha256(data).hexdigest()


def command_links(page: ReferencePage, index: str, publisher: str) -> dict[str, str]:
    base = index.removesuffix("index.html")
    result: dict[str, str] = {}
    for link in page.links:
        url = urljoin(base, link)
        parts = urlsplit(url)
        if parts.query or parts.fragment or not allowed(url, publisher) or not url.startswith(base):
            continue
        tail = url.removeprefix(base)
        name = tail.removesuffix(".html") if publisher == "aws" and tail.endswith(".html") else tail.rstrip("/")
        if name != "index" and SLUG.fullmatch(name):
            result[name] = url
    return result


def inventory_links(page: ReferencePage, index: str, publisher: str) -> dict[str, str]:
    """Translate publisher reference paths into candidate subcommands, without classifying them."""
    root = PUBLISHERS[publisher][1]
    operations: dict[str, str] = {}
    for link in page.links:
        url = urljoin(index, link)
        parts = urlsplit(url)
        if parts.query or parts.fragment or not allowed(url, publisher) or parts.path.rstrip("/") == root.rstrip("/"):
            continue
        tail = parts.path.removeprefix(root).strip("/")
        if publisher == "aws":
            words = tail.removesuffix("/index.html").removesuffix(".html").split("/")
            # Only service indexes and operation pages within a service are CLI paths.
            if len(words) == 1 and not tail.endswith("/index.html"):
                continue
        elif publisher in {"helm", "kubectl", "pulumi"}:
            parts_of_path = tail.split("/")
            prefix = f"{publisher}_"
            if not parts_of_path[-1].startswith(prefix):
                continue
            words = parts_of_path[-1].removeprefix(prefix).split("_")
        else:
            words = tail.split("/")
        if 1 <= len(words) <= 6 and all(SLUG.fullmatch(word) for word in words):
            operations[" ".join(words)] = url
    return operations


def inventory_root(publisher: str) -> str:
    host, root = PUBLISHERS[publisher]
    suffix = "index.html" if publisher == "aws" else ""
    return f"https://{host}{root}{suffix}"


def inventory(publisher: str) -> dict[str, str | list[dict[str, str]]]:
    root = inventory_root(publisher)
    page, index, digest = fetch(root, publisher)
    links = inventory_links(page, index, publisher)
    indexes = [{"url": index, "sha256": digest}]
    missing: list[dict[str, str]] = []

    def read_index(url: str) -> tuple[str, str, dict[str, str]]:
        child, final, child_digest = fetch(url, publisher)
        return final, child_digest, inventory_links(child, final, publisher)

    if publisher == "aws":
        # The top-level directory links to service indexes, not all service operations.
        services = sorted({url for url in links.values() if url.endswith("/index.html") and url != index})
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = {url: executor.submit(read_index, url) for url in services}
            for url, result in results.items():
                try:
                    final, child_digest, children = result.result()
                except (OSError, ValueError) as error:
                    missing.append({"url": url, "error": type(error).__name__})
                else:
                    indexes.append({"url": final, "sha256": child_digest})
                    links.update(children)
        links = {path: url for path, url in links.items() if not url.endswith("/index.html")}
    if not links:
        raise ValueError(f"No command references were discovered for {publisher}")
    return {
        "publisher": publisher,
        "indexes": indexes,
        "unreadable_indexes": missing,
        "unreviewed": [
            {"selector": path, "url": url}
            for path, url in sorted(links.items())
        ],
    }


def merge_inventories(configuration: Path, inputs: list[str], revision: str) -> dict[str, Any]:
    """Build a private candidate registration from reviewed policy and pinned public inventories."""
    bundle = json.loads(configuration.read_bytes())
    priority = bundle["labeling"]["batch"]["priority_screen"]
    if "cluster_sample" in priority:
        raise ValueError("Remove the seeded cluster sample before generating a quota shortlist")
    priority.setdefault("subcommand_shortlist", {})
    catalog = bundle["command_similarity"]["operation_catalog"]
    catalog["revision"] = revision
    publishers: set[str] = set()
    for pinned in inputs:
        filename, separator, digest = pinned.rpartition("=")
        if not separator or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Supply each inventory as PATH=SHA256")
        body = Path(filename).read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError("Publisher inventory digest changed")
        data = json.loads(body)
        publisher = data["publisher"]
        if publisher in publishers or publisher not in PUBLISHERS:
            raise ValueError("Each inventory must name a different supported publisher")
        publishers.add(publisher)
        operations = catalog["programs"].setdefault(publisher, {"operations": {}})["operations"]
        reviewed = set(operations)
        if "*" in reviewed:
            raise ValueError("An inventory cannot be added to a whole-program exclusion")
        unsupported = 0
        for entry in data["unreviewed"]:
            path, url = entry["selector"], entry["url"]
            parts = path.split()
            if not (1 <= len(parts) <= 6 and path == " ".join(parts)
                    and all(SLUG.fullmatch(word) for word in parts) and allowed(url, publisher)):
                raise ValueError("Inventory contains an invalid operation reference")
            if any(not word[0].isalpha() or len(word) > 64 for word in parts):
                unsupported += 1
                continue
            if not any(" ".join(parts[:end]) in reviewed for end in range(1, len(parts) + 1)):
                operations[path] = {"source": url, "unreviewed": True}
        if unsupported:
            print(f"{publisher}: {unsupported} inventory paths need unsupported selector syntax", file=sys.stderr)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publisher", nargs="?", choices=tuple(PUBLISHERS))
    parser.add_argument("scope", nargs="*", help="Subcommand group under the publisher's reference root")
    parser.add_argument("--operation", action="append", default=[], help="Operation page to fetch; repeat as needed")
    parser.add_argument("--inventory", action="store_true", help="Enumerate publisher command references for review")
    parser.add_argument("--dataset-config", type=Path, help="Build a candidate from this CAT-3 dataset config")
    parser.add_argument("--merge-inventory", action="append", default=[], metavar="PATH=SHA256")
    parser.add_argument("--catalog-revision", help="Revision for the generated candidate catalog")
    args = parser.parse_args()
    if args.merge_inventory or args.dataset_config or args.catalog_revision:
        if (args.publisher or args.scope or args.operation or args.inventory
                or not (args.merge_inventory and args.dataset_config and args.catalog_revision)):
            parser.error("Use --dataset-config, --catalog-revision and --merge-inventory together")
        try:
            candidate = merge_inventories(args.dataset_config, args.merge_inventory, args.catalog_revision)
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(candidate, indent=2))
        return
    if not args.publisher:
        parser.error("Choose a publisher")
    if args.inventory:
        if args.scope or args.operation:
            parser.error("--inventory starts at the official root without a scope or operation")
        print(json.dumps(inventory(args.publisher), indent=2))
        return
    if args.publisher not in {"aws", "docker"} or not args.scope:
        parser.error("Directed review requires an AWS or Docker subcommand group; otherwise use --inventory")
    if not all(SLUG.fullmatch(word) for word in (*args.scope, *args.operation)) or len(args.operation) > 40:
        parser.error("Use CLI slugs and at most 40 operation pages")
    host, root = PUBLISHERS[args.publisher]
    index = f"https://{host}{root}{'/'.join(args.scope)}/"
    if args.publisher == "aws":
        index += "index.html"
    page, index_url, digest = fetch(index, args.publisher)
    links = command_links(page, index_url, args.publisher)
    if missing := set(args.operation) - links.keys():
        parser.error(f"Operations absent from the publisher index: {', '.join(sorted(missing))}")
    pages: list[dict[str, str | list[str]]] = []
    for name in sorted(set(args.operation)):
        operation, url, sha256 = fetch(links[name], args.publisher)
        command = " ".join((args.publisher, *args.scope, name))
        prefix = " ".join((args.publisher, *args.scope)) + " "
        aliases = sorted({text for text in operation.code if text.startswith(prefix)
                          and SLUG.fullmatch(text.removeprefix(prefix)) and text != command})
        pages.append({"command": command, "url": url, "sha256": sha256, "title": " ".join(operation.headings),
                      "description": operation.description, "aliases_to_review": aliases})
    print(json.dumps({"index": index_url, "index_sha256": digest, "operations": sorted(links),
                      "review_pages": pages}, indent=2))


if __name__ == "__main__":
    main()
