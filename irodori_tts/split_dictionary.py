"""The v5 split dictionary: its file format, its local copy and its updates.

The dictionary lists the words that v5 misreads as one token and how to split them (see
token_split.py). It grows more often than this package changes, so it lives in a repository
of its own, https://github.com/Rose3a/irodori-v5-split-dict, whose ``main`` branch is the
published version. The local copy is kept in ``.cache/`` at the repository root.

Every load of a model asks the server whether the published version differs from the copy, and
uses it if it does; an unchanged file is not sent again. This runs while the rest of the model
loads and is given up after a few seconds, so that a server that does not answer does not hold
the load up. Every failure leaves the copy in place and in use, and without a copy the text is
read unsplit: the dictionary improves some words, and inference must not depend on a download.
``HF_HUB_OFFLINE=1`` turns the lookup off.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import zlib
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from huggingface_hub import constants as hub_constants

DICTIONARY_URL = (
    "https://raw.githubusercontent.com/Rose3a/irodori-v5-split-dict/main/v5_token_splits.tsv"
)
CACHE_PATH = (
    Path(__file__).resolve().parents[1] / ".cache" / "irodori-v5-split-dict" / "v5_token_splits.tsv"
)
# For one network operation. A lookup takes several: connecting alone tries every address of
# the server in turn.
TIMEOUT_SECONDS = 10
# For the whole lookup, from its start.
WAIT_SECONDS = 5
MAX_BYTES = 8 << 20

# Word (one token of the vocabulary) -> the tokens it is split into.
TokenSplits = dict[str, tuple[str, ...]]
LogFn = Callable[[str], None]


def _print(message: str) -> None:
    print(message, flush=True)


def parse_token_splits(text: str) -> TokenSplits:
    """Read ``word<TAB>piece|piece[<TAB>note]`` lines; ``#`` lines and blank lines are skipped."""
    splits: TokenSplits = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        word, _, rest = line.partition("\t")
        pieces = tuple(rest.partition("\t")[0].split("|"))
        if len(pieces) < 2 or not all(pieces) or "".join(pieces) != word:
            raise ValueError(
                f"line {number} of the split dictionary: the pieces of {word!r} must be two or "
                "more, separated by '|', and join to the word"
            )
        splits[word] = pieces
    if not splits:
        raise ValueError("the split dictionary has no entries")
    return splits


class TokenSplitsLookup:
    """Looks for the newest dictionary while the caller loads the rest of the model."""

    def __init__(self, log_fn: LogFn = _print) -> None:
        self._log_fn = log_fn
        self._copy = _read_copy(log_fn)
        self._give_up_at = time.monotonic() + WAIT_SECONDS
        self._newer: Future[TokenSplits | None] = Future()
        if hub_constants.HF_HUB_OFFLINE:
            self._newer.set_result(None)
        else:
            threading.Thread(
                target=lambda: self._newer.set_result(_update(self._copy, log_fn)),
                name="split-dictionary-lookup",
                daemon=True,
            ).start()

    def result(self) -> TokenSplits:
        """The published dictionary, or the local copy if the server does not answer in time;
        empty if there is neither."""
        newer = None
        try:
            newer = self._newer.result(timeout=max(0.0, self._give_up_at - time.monotonic()))
        except TimeoutError:
            # The download goes on, and the next load finds what it stored.
            self._log_fn(f"[split-dict] no answer within {WAIT_SECONDS} s; not waiting any longer")
        splits = newer or self._copy
        if not splits:
            self._log_fn("[split-dict] no split dictionary; words that v5 misreads are not split")
        elif splits != self._copy:
            change = "updated to" if self._copy else "downloaded"
            self._log_fn(f"[split-dict] {change} {len(splits):,} words")
        return splits


def _read_copy(log_fn: LogFn) -> TokenSplits:
    try:
        return parse_token_splits(CACHE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        log_fn(f"[split-dict] ignoring the damaged copy {CACHE_PATH}: {error}")
        return {}


def _update(copy: TokenSplits, log_fn: LogFn) -> TokenSplits | None:
    """Fetch, store and return the published dictionary; None if it is the one of the copy or
    if this failed."""
    splits = None
    try:
        state = _read_state()
        # Ask for changes only relative to the file as it was received: a copy that was
        # deleted, damaged or edited is downloaded again.
        unchanged = copy and _file_digest(CACHE_PATH) == state.get("sha256")
        body, etag = _fetch(state.get("etag") if unchanged else None)
        if body is not None:
            splits = parse_token_splits(body.decode("utf-8"))
            _write(CACHE_PATH, body)
            state = {"etag": etag, "sha256": hashlib.sha256(body).hexdigest()}
            _write(_state_path(), json.dumps(state, indent=1).encode("utf-8"))
    except Exception as error:  # noqa: BLE001 - see the module docstring
        log_fn(f"[split-dict] could not update the local copy: {error}")
    return splits


def _fetch(etag: str | None) -> tuple[bytes | None, str | None]:
    """The published file and its ETag, or (None, etag) if it is still the one of ``etag``."""
    headers = {"User-Agent": "irodori-tts", "Accept-Encoding": "gzip"}
    if etag:
        headers["If-None-Match"] = etag
    try:
        with urlopen(Request(DICTIONARY_URL, headers=headers), timeout=TIMEOUT_SECONDS) as response:
            body = response.read(MAX_BYTES + 1)
            length = response.headers.get("Content-Length")
            compressed = response.headers.get("Content-Encoding", "").lower() == "gzip"
            new_etag = response.headers.get("ETag")
    except HTTPError as error:
        if error.code == 304 and etag:
            return None, etag
        raise
    complete = length is None or len(body) >= int(length)
    if compressed and len(body) <= MAX_BYTES:
        gunzip = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)
        body = gunzip.decompress(body, MAX_BYTES + 1)
        complete = complete and (gunzip.eof or len(body) > MAX_BYTES)
    if len(body) > MAX_BYTES:
        raise ValueError(f"the published file is larger than {MAX_BYTES} bytes")
    if not complete:
        raise ValueError("the download was cut off")
    return body, new_etag


def _state_path() -> Path:
    return CACHE_PATH.with_name("state.json")


def _read_state() -> dict:
    try:
        state = json.loads(_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _file_digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _write(path: Path, data: bytes) -> None:
    """Replace ``path`` in one step: other processes may read it, and this one may exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
