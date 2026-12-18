"""RPC method compatibility check between a client and a Bittensor node.

Pure stdlib. Compares the RPC method names a client depends on with the
methods a node exposes and reports:

- ``missing``: client methods the node no longer exposes (no rename found)
- ``renamed``: client methods the node exposes under a new name
  (case/underscore differences or a version suffix such as ``_v2``)
- ``deprecated``: node methods flagged as deprecated by naming convention
  (a ``deprecated`` token at the start or end of the name, or a ``_deprecated``
  / ``deprecated_`` marker)
"""

import re

__all__ = ["check_rpc_method_compat"]

_VERSION_SUFFIX = re.compile(r"_v\d+$")
_DEPRECATED_MARK = re.compile(r"(^deprecated_|_deprecated$)")


def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _strip_version(name):
    return _VERSION_SUFFIX.sub("", name)


def _as_method_set(methods, label):
    if isinstance(methods, (str, bytes)):
        raise TypeError(f"{label} must be a collection of method names, not a string")
    result = set()
    for method in methods:
        if not isinstance(method, str):
            raise TypeError(f"{label} entries must be str, got {type(method).__name__}")
        name = method.strip()
        if name:
            result.add(name)
    return result


def _find_rename(client_name, candidates):
    """Return the node-side name that plausibly replaces ``client_name``."""
    key = _normalize(_strip_version(client_name))
    matches = [n for n in candidates if _normalize(_strip_version(n)) == key]
    if not matches:
        return None
    return sorted(matches)[0]


def check_rpc_method_compat(client_methods, node_methods):
    """Compare client-used RPC methods against a node's exposed methods.

    Returns a dict with keys ``compatible`` (bool, True when nothing is
    missing), ``missing`` (sorted list), ``renamed`` (sorted list of
    ``{"from": client_name, "to": node_name}``) and ``deprecated`` (sorted
    list of node method names that look deprecated).
    """
    client = _as_method_set(client_methods, "client_methods")
    node = _as_method_set(node_methods, "node_methods")

    exact_missing = client - node
    unmatched_node = node - client

    renamed = []
    missing = []
    claimed = set()
    for name in sorted(exact_missing):
        target = _find_rename(name, sorted(unmatched_node - claimed))
        if target is None:
            missing.append(name)
        else:
            claimed.add(target)
            renamed.append({"from": name, "to": target})

    deprecated = sorted(n for n in node if _DEPRECATED_MARK.search(n.lower()))

    return {
        "compatible": not missing,
        "missing": missing,
        "renamed": renamed,
        "deprecated": deprecated,
    }
