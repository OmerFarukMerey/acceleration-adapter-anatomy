"""Block Python network fetches by the offline detector and its dependencies."""

import sys


def _offline(event, args):
    if event == "socket.getaddrinfo" or (event == "socket.connect" and isinstance(args[1], tuple)):
        raise PermissionError("S68 is local-cache only")


sys.addaudithook(_offline)
