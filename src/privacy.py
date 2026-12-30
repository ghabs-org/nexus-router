"""Peer checks shared by HTTP entrypoints and the routing engine."""


def is_phone_peer(peer: object) -> bool:
    return isinstance(peer, str) and peer.casefold() == "hq_phone"


def private_a2a(peer: object, channel: object) -> bool:
    """An absent peer alone says nothing about a caller's channel."""
    return is_phone_peer(peer) or (
        channel == "a2a" and (not isinstance(peer, str) or not peer.strip())
    )


def private_request(body: object) -> bool:
    return isinstance(body, dict) and private_a2a(body.get("a2a_peer"), body.get("channel"))
