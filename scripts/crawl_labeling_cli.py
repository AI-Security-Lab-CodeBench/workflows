"""List official CLI selectors and retrieve evidence for a directed review."""

import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
from http.client import HTTPMessage
from typing import IO
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

PUBLISHERS = {
    "aws": ("docs.aws.amazon.com", "/cli/latest/reference/"),
    "docker": ("docs.docker.com", "/reference/cli/docker/"),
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
    return parts.scheme == "https" and parts.netloc == host and parts.path.startswith(prefix)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publisher", choices=tuple(PUBLISHERS))
    parser.add_argument("scope", nargs="+", help="Subcommand group under the publisher's reference root")
    parser.add_argument("--operation", action="append", default=[], help="Operation page to fetch; repeat as needed")
    args = parser.parse_args()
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
