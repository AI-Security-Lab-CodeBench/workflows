import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.crawl_labeling_cli import ReferencePage, inventory, inventory_root, merge_inventories


class LabelingCLIInventoryTests(TestCase):
    def test_cluster_cli_inventories_keep_publisher_paths_and_documented_subcommands(self) -> None:
        k3d = inventory_root("k3d")
        gcloud = inventory_root("gcloud")
        minikube = inventory_root("minikube")
        pages = {
            k3d: '<a href="../k3d_cluster_list/">List</a><a href="../../configuration/">Guide</a>',
            gcloud: (
                f'<a href="{gcloud}/describe">Describe</a>'
                f'<a href="{gcloud}-other/list">Other service</a>'
            ),
            minikube: '<a href="profile/">Profile</a><a href="delete/">Delete</a>',
            minikube + "profile/": '<a href="#minikube-profile-list">List profiles</a>',
            minikube + "delete/": "",
        }

        def fetch_page(url: str, _publisher: str) -> tuple[ReferencePage, str, str]:
            page = ReferencePage()
            page.feed(pages[url])
            return page, url, "fixture"

        with patch("scripts.crawl_labeling_cli.fetch", side_effect=fetch_page):
            for publisher, expected in {
                "k3d": [("cluster list", k3d.replace("k3d/", "k3d_cluster_list/"))],
                "gcloud": [("container clusters describe", gcloud + "/describe")],
                "minikube": [
                    ("delete", minikube + "delete/"),
                    ("profile", minikube + "profile/"),
                    ("profile list", minikube + "profile/#minikube-profile-list"),
                ],
            }.items():
                with self.subTest(publisher=publisher):
                    actual = inventory(publisher)
                    self.assertEqual(expected, [(op["selector"], op["url"]) for op in actual["unreviewed"]])
                    self.assertFalse(actual["unreadable_indexes"])

    def test_git_inventory_reads_command_sections_but_not_guides(self) -> None:
        page = ReferencePage()
        page.feed(
            '<h2 id="_high_level_commands_porcelain">Commands</h2><a href="/docs/git-status">status</a>'
            '<h2 id="_guides">Guides</h2><a href="/docs/git-workflows">workflows</a>'
        )
        with patch("scripts.crawl_labeling_cli.fetch", return_value=(page, "https://git-scm.com/docs/git", "fixture")):
            result = inventory("git")
        self.assertEqual(["status"], [entry["selector"] for entry in result["unreviewed"]])

    def test_hashicorp_inventory_uses_nested_command_routes_from_sidebar(self) -> None:
        page = ReferencePage()
        routes = [
            {"title": "<code>state list</code>", "fullPath": "/terraform/cli/commands/state/list"},
            {"title": "Global flags", "fullPath": "/terraform/cli/commands/stacks/global-flags"},
        ]
        props = {"layoutProps": {"sidebarNavDataLevels": [{"routes": routes}]}}
        data = json.dumps({"props": {"pageProps": props}})
        page.feed(f'<script id="__NEXT_DATA__" type="application/json">{data}</script>')
        with patch("scripts.crawl_labeling_cli.fetch", return_value=(
            page, "https://developer.hashicorp.com/terraform/cli/commands", "fixture",
        )):
            result = inventory("terraform")
        self.assertEqual(["state list"], [entry["selector"] for entry in result["unreviewed"]])

    def test_podman_walks_man_pages_and_merges_explicit_synopsis_aliases(self) -> None:
        root = "https://docs.podman.io/en/latest/"
        index = f"{root}Commands.html"
        image = f"{root}markdown/podman-image.1.html"
        inspect = f"{root}markdown/podman-image-inspect.1.html"
        pages = {
            index: '<a href="markdown/podman-image.1.html">image</a>',
            image: ('<section id="synopsis"><strong>podman image</strong></section>'
                    '<a href="podman-image-inspect.1.html">image inspect</a>'),
            inspect: ('<section id="synopsis"><strong>podman image inspect</strong>'
                      '<strong>podman inspect-image</strong></section>'
                      '<p><strong>podman version</strong></p>'),
        }

        def fetch_page(url: str, _publisher: str) -> tuple[ReferencePage, str, str]:
            page = ReferencePage()
            page.feed(pages[url])
            return page, url, "fixture"

        with patch("scripts.crawl_labeling_cli.fetch", side_effect=fetch_page):
            result = inventory("podman")
        self.assertEqual({
            "selector": "inspect-image", "canonical": "image inspect", "url": inspect,
        }, result["aliases"][0])
        self.assertEqual(["image", "image inspect"], [entry["selector"] for entry in result["unreviewed"]])

        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "inventory.json"
            body = json.dumps(result).encode()
            snapshot.write_bytes(body)
            base = Path(directory) / "cat3.json"
            base.write_text(json.dumps({
                "labeling": {"batch": {"priority_screen": {}}},
                "command_similarity": {"operation_catalog": {"programs": {}}},
            }))
            merged = merge_inventories(base, [f"{snapshot}={hashlib.sha256(body).hexdigest()}"], "fixture")
        operations = merged["command_similarity"]["operation_catalog"]["programs"]["podman"]["operations"]
        self.assertEqual({"unreviewed": True, "source": inspect, "canonical": "image inspect"},
                         operations["inspect-image"])
