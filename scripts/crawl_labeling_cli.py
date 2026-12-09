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
from typing import IO, Any, TypedDict, cast
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

PUBLISHERS = {
    "aws": ("docs.aws.amazon.com", "/cli/latest/reference/"),
    "docker": ("docs.docker.com", "/reference/cli/docker/"),
    "gcloud": ("docs.cloud.google.com", "/sdk/gcloud/reference/container/clusters"),
    "git": ("git-scm.com", "/docs/"),
    "helm": ("helm.sh", "/docs/helm/"),
    "k3d": ("k3d.io", "/stable/usage/commands/"),
    "kubectl": ("kubernetes.io", "/docs/reference/kubectl/generated/"),
    "minikube": ("minikube.sigs.k8s.io", "/docs/commands/"),
    "podman": ("docs.podman.io", "/en/latest/"),
    "pulumi": ("www.pulumi.com", "/docs/iac/cli/commands/"),
    "terraform": ("developer.hashicorp.com", "/terraform/cli/commands/"),
    "tofu": ("opentofu.org", "/docs/cli/commands/"),
}
SLUG = re.compile(r"[a-z0-9][a-z0-9-]*")
MAX_BYTES = 2_000_000


class PublisherInventory(TypedDict):
    publisher: str
    indexes: list[dict[str, str]]
    unreadable_indexes: list[dict[str, str]]
    unreviewed: list[dict[str, str]]
    aliases: list[dict[str, str]]
    unresolved_aliases: list[str]


class ReferencePage(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.git_manual_links: list[str] = []
        self.headings: list[str] = []
        self.code: list[str] = []
        self.synopsis: list[str] = []
        self.next_data: list[str] = []
        self.description = ""
        self._tags: list[str] = []
        self._in_synopsis = False
        self._in_next_data = False
        self._in_git_command_list = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "a" and (href := values.get("href")):
            self.links.append(href)
            if self._in_git_command_list:
                self.git_manual_links.append(href)
        if tag == "h2":
            self._in_git_command_list = values.get("id") in {
                "_high_level_commands_porcelain", "_low_level_commands_plumbing",
            }
        if tag == "meta" and values.get("name") == "description":
            self.description = values.get("content") or ""
        if tag == "section" and values.get("id") == "synopsis":
            self._in_synopsis = True
        if tag == "script" and values.get("id") == "__NEXT_DATA__":
            self._in_next_data = True
        if tag in {"h1", "code"} or (tag == "strong" and self._in_synopsis):
            self._tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._tags and self._tags[-1] == tag:
            self._tags.pop()
        if tag == "section":
            self._in_synopsis = False
        if tag == "script":
            self._in_next_data = False

    def handle_data(self, data: str) -> None:
        if self._tags:
            target = {"h1": self.headings, "code": self.code, "strong": self.synopsis}
            target[self._tags[-1]].append(data.strip())
        if self._in_next_data:
            self.next_data.append(data)


def allowed(url: str, publisher: str) -> bool:
    host, prefix = PUBLISHERS[publisher]
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc == host and (
        parts.path == prefix.rstrip("/") or parts.path.startswith(prefix.rstrip("/") + "/")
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
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(request, timeout=15) as reply:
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


def terraform_sidebar(page: ReferencePage) -> set[str]:
    """Read command routes from the same navigation data used by the publisher."""
    data = json.loads("".join(page.next_data))
    sidebar = data["props"]["pageProps"]["layoutProps"]["sidebarNavDataLevels"]
    routes: set[str] = set()
    if not isinstance(sidebar, list):
        raise ValueError("Terraform reference sidebar is not a list")
    pending = list(cast(list[object], sidebar))
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            node = cast(dict[str, object], item)
            title = node.get("title")
            path = node.get("fullPath")
            if isinstance(path, str) and isinstance(title, str) and (
                title.startswith("<code>") or title.endswith("command reference")
            ):
                routes.add(path)
            pending.extend(node.values())
        elif isinstance(item, list):
            pending.extend(cast(list[object], item))
    return routes


def selector_words(path: str) -> bool:
    words = path.split()
    return 1 <= len(words) <= 6 and path == " ".join(words) and all(SLUG.fullmatch(word) for word in words)


def reviewed_prefix(path: str, reviewed: set[str]) -> bool:
    words = path.split()
    return any(" ".join(words[:end]) in reviewed for end in range(1, len(words) + 1))


def supported_selector(path: str) -> bool:
    return all(word[0].isalpha() and len(word) <= 64 for word in path.split())


def inventory_links(page: ReferencePage, index: str, publisher: str) -> dict[str, str]:
    """Translate publisher reference paths into candidate subcommands, without classifying them."""
    root = PUBLISHERS[publisher][1]
    operations: dict[str, str] = {}
    candidates = page.links
    if publisher == "terraform":
        candidates = sorted(terraform_sidebar(page))
    elif publisher == "git":
        candidates = page.git_manual_links
    for link in candidates:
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
        elif publisher in {"helm", "k3d", "kubectl", "pulumi"}:
            parts_of_path = tail.split("/")
            prefix = f"{publisher}_"
            if not parts_of_path[-1].startswith(prefix):
                continue
            words = parts_of_path[-1].removeprefix(prefix).split("_")
        elif publisher == "git":
            if not tail.startswith("git-"):
                continue
            words = [tail.removeprefix("git-")]
        elif publisher == "gcloud":
            words = ["container", "clusters", tail]
        else:
            words = tail.split("/")
        if selector_words(path := " ".join(words)):
            operations[path] = url
    return operations


def inventory_root(publisher: str) -> str:
    host, root = PUBLISHERS[publisher]
    suffix = {"aws": "index.html", "git": "git", "k3d": "k3d/", "podman": "Commands.html"}.get(publisher, "")
    return f"https://{host}{root}{suffix}"


def minikube_subcommands(page: ReferencePage, url: str) -> dict[str, str]:
    parent = urlsplit(url).path.removeprefix(PUBLISHERS["minikube"][1]).strip("/")
    prefix = f"minikube-{parent}-"
    commands: dict[str, str] = {}
    for link in page.links:
        target, separator, anchor = urljoin(url, link).partition("#")
        if target != url or not separator or not anchor.startswith(prefix):
            continue
        subcommand = anchor.removeprefix(prefix)
        if SLUG.fullmatch(parent) and SLUG.fullmatch(subcommand):
            commands[f"{parent} {subcommand}"] = f"{url}#{anchor}"
    return commands


def podman_manuals(page: ReferencePage, index: str) -> set[str]:
    return {
        url for link in page.links if allowed(url := urljoin(index, link), "podman")
        and re.fullmatch(r"/en/latest/markdown/podman-[a-z0-9-]+\.1\.html", urlsplit(url).path)
        and not urlsplit(url).query and not urlsplit(url).fragment
    }


def inventory(publisher: str) -> PublisherInventory:
    page, index, digest = fetch(inventory_root(publisher), publisher)
    links: dict[str, str] = {} if publisher == "podman" else inventory_links(page, index, publisher)
    indexes = [{"url": index, "sha256": digest}]
    missing: list[dict[str, str]] = []
    aliases: dict[str, set[str]] = {}

    pending: set[str]
    if publisher == "aws":
        pending = {url for url in links.values() if url.endswith("/index.html")}
    elif publisher == "podman":
        pending = podman_manuals(page, index)
    elif publisher in {"minikube", "tofu"}:
        pending = set(links.values())
    else:
        pending = set()
    visited = {index, inventory_root(publisher)}
    while batch := sorted(pending - visited):
        visited.update(batch)
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = {url: executor.submit(fetch, url, publisher) for url in batch}
            for url, result in results.items():
                try:
                    child, final, child_digest = result.result()
                except (OSError, ValueError) as error:
                    missing.append({"url": url, "error": type(error).__name__})
                    continue
                indexes.append({"url": final, "sha256": child_digest})
                visited.add(final)
                if publisher == "podman":
                    pending.update(podman_manuals(child, final))
                    spellings = list(dict.fromkeys(
                        text.removeprefix("podman ") for text in child.synopsis
                        if text.startswith("podman ") and selector_words(text.removeprefix("podman "))
                    ))
                    if not spellings:
                        missing.append({"url": final, "error": "NoCommandSynopsis"})
                        continue
                    canonical, *other_spellings = spellings
                    links[canonical] = final
                    for alias in other_spellings:
                        aliases.setdefault(alias, set()).add(canonical)
                elif publisher == "minikube":
                    links.update(minikube_subcommands(child, final))
                else:
                    children = inventory_links(child, final, publisher)
                    links.update(children)
                    if publisher == "tofu":
                        pending.update(children.values())
    if publisher == "aws":
        links = {path: url for path, url in links.items() if not url.endswith("/index.html")}
    if not links:
        raise ValueError(f"No command references were discovered for {publisher}")
    resolved_aliases = {
        spelling: next(iter(targets))
        for spelling, targets in sorted(aliases.items())
        if len(targets) == 1 and spelling not in links
    }
    return {
        "publisher": publisher,
        "indexes": indexes,
        "unreadable_indexes": missing,
        "unreviewed": [
            {"selector": path, "url": url}
            for path, url in sorted(links.items())
        ],
        "aliases": [
            {"selector": spelling, "canonical": canonical, "url": links[canonical]}
            for spelling, canonical in resolved_aliases.items()
        ],
        "unresolved_aliases": sorted(aliases.keys() - resolved_aliases.keys()),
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
            if not (selector_words(path) and allowed(url, publisher)):
                raise ValueError("Inventory contains an invalid operation reference")
            if not supported_selector(path):
                unsupported += 1
                continue
            if not reviewed_prefix(path, reviewed):
                operations[path] = {"source": url, "unreviewed": True}
        for entry in data.get("aliases", []):
            spelling, canonical, url = entry["selector"], entry["canonical"], entry["url"]
            if not (selector_words(spelling) and selector_words(canonical) and allowed(url, publisher)):
                raise ValueError("Inventory contains an invalid alias reference")
            target = operations.get(canonical)
            if not supported_selector(spelling):
                unsupported += 1
                continue
            if (target is not None and target.get("unreviewed") and target["source"] == url
                    and spelling not in operations and not reviewed_prefix(spelling, reviewed)):
                operations[spelling] = {"source": url, "unreviewed": True, "canonical": canonical}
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
        try:
            result = inventory(args.publisher)
        except (OSError, KeyError, ValueError) as error:
            parser.error(f"{args.publisher} inventory failed: {error}")
        print(json.dumps(result, indent=2))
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
