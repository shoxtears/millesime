"""The demo's database holds no embeddings, so no program of this repository may take it for
the working one."""

import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from millesime.config import Settings

_ROOT = Path(__file__).parents[2]


def _resolved(*options):
    if shutil.which("docker") is None:
        pytest.skip("needs the docker command line; no daemon")
    command = ["docker", "compose", "--env-file", "/dev/null", *options, "config"]
    done = subprocess.run(
        [*command, "--format", "json"], cwd=_ROOT, capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


def test_the_demo_database_is_its_own_and_is_not_published():
    services = _resolved("--profile", "demo")["services"]
    host = urlsplit(services["api"]["environment"]["MILLESIME_DATABASE_URL"]).hostname

    assert host != "db"
    assert not services[host].get("ports")
    assert list(services["api"]["depends_on"]) == [host]
    mine = {volume["source"] for volume in services[host]["volumes"]}
    assert mine.isdisjoint(volume["source"] for volume in services["db"]["volumes"])


def test_make_demo_leaves_the_working_database_alone():
    done = subprocess.run(
        ["make", "-n", "demo", "demo-down"], cwd=_ROOT, capture_output=True, text=True, check=True
    )
    commands = [line for line in done.stdout.splitlines() if line.startswith("docker")]
    up, down = (next(line for line in commands if word in line) for word in (" up ", " down"))

    # Only the page and what it depends on; naming no service would start `db` too.
    assert up.endswith(" web")
    assert "-p millesime-demo" in down


def test_the_working_database_keeps_its_published_address():
    (port,) = _resolved()["services"]["db"]["ports"]

    address = urlsplit(Settings().database_url)
    assert (port["host_ip"], port["published"]) == (address.hostname, str(address.port))
