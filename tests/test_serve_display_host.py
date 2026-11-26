"""_cmd_serve prints a URL for the user to open in a browser.

Written BEFORE the fix. A colleague running the Docker image (which passes
--host 0.0.0.0, so uvicorn accepts connections from outside the container)
was told to open http://0.0.0.0:8000/ -- 0.0.0.0 is a bind address ("listen
on every interface"), not something a browser can connect to, and it
correctly refused to load. The message must say a reachable address instead.
"""
from sprayvae.__main__ import _display_host


def test_wildcard_bind_addresses_are_shown_as_localhost():
    assert _display_host("0.0.0.0") == "localhost"
    assert _display_host("::") == "localhost"


def test_a_real_host_is_shown_unchanged():
    assert _display_host("127.0.0.1") == "127.0.0.1"
    assert _display_host("192.168.1.5") == "192.168.1.5"
