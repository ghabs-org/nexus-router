"""Peer checks shared by HTTP entrypoints and the routing engine."""


def is_phone_peer(peer: object) -> bool:
    return isinstance(peer, str) and peer.casefold() == "hq_phone"
