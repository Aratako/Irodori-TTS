"""The v5 split dictionary: parsing, the local copy, updates, and when a runtime loads it. The
published file is served by a local HTTP server; nothing is downloaded from the network."""

import gzip
import hashlib
import json
import socketserver
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from irodori_tts import inference_runtime, split_dictionary
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.split_dictionary import TokenSplitsLookup, parse_token_splits
from irodori_tts.token_split import SPLIT_TOKENIZER_REPO

OLD = "# note\n\nキン肉マン\tキン|肉|マン\ttested\n"
NEW = OLD + "源泉徴収票\t源泉|徴収|票\n"


class DictionaryHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        server = self.server
        server.requests.append(self.headers.get("If-None-Match"))
        if server.status != 200:
            self.send_error(server.status)
            return
        if self.headers.get("If-None-Match") == server.etag:
            self.send_response(304)
            self.end_headers()
            return
        body = gzip.compress(server.body) if server.compress else server.body
        self.send_response(200)
        if server.compress:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("ETag", server.etag)
        if server.send_length:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: len(body) - server.cut_bytes])

    def log_message(self, *args):
        pass


class ParseTests(unittest.TestCase):
    def test_comments_and_notes_are_skipped(self):
        self.assertEqual(
            parse_token_splits(NEW),
            {"キン肉マン": ("キン", "肉", "マン"), "源泉徴収票": ("源泉", "徴収", "票")},
        )

    def test_malformed_lines_name_the_line(self):
        for line in ("キン肉マン\tキン|肉", "キン肉マン\tキン肉マン", "キン肉マン", "ab\ta||b"):
            with self.subTest(line), self.assertRaisesRegex(ValueError, "line 2 "):
                parse_token_splits(f"# note\n{line}\n")
        with self.assertRaisesRegex(ValueError, "no entries"):
            parse_token_splits("# note\n")


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), DictionaryHandler)
        self.serve(NEW, etag='"new"')
        self.server.requests = []
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "cache" / "v5_token_splits.tsv"
        self.state_path = self.path.with_name("state.json")
        url = f"http://127.0.0.1:{self.server.server_address[1]}/v5_token_splits.tsv"
        for patcher in (
            patch.object(split_dictionary, "CACHE_PATH", self.path),
            patch.object(split_dictionary, "DICTIONARY_URL", url),
            patch.object(split_dictionary.hub_constants, "HF_HUB_OFFLINE", False),
            patch.dict("os.environ", {"no_proxy": "127.0.0.1"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.logs = []

    def serve(self, text, etag, **changes):
        self.server.body = text if isinstance(text, bytes) else text.encode("utf-8")
        self.server.etag = etag
        self.server.status = 200
        self.server.compress = True
        self.server.send_length = True
        self.server.cut_bytes = 0
        for name, value in changes.items():
            setattr(self.server, name, value)

    def load(self):
        """The words that one load of a model gets."""
        self.logs.clear()
        return list(TokenSplitsLookup(self.logs.append).result())

    def test_the_first_load_downloads_and_later_loads_ask_for_changes(self):
        self.assertEqual(self.load(), ["キン肉マン", "源泉徴収票"])
        self.assertEqual(self.logs, ["[split-dict] downloaded 2 words"])
        self.assertEqual(self.path.read_bytes(), NEW.encode("utf-8"))
        self.assertEqual(self.load(), ["キン肉マン", "源泉徴収票"])
        self.assertEqual(self.logs, [])
        self.assertEqual(self.server.requests, [None, '"new"'])

    def test_an_update_is_used_at_once(self):
        self.serve(OLD, etag='"old"')
        self.assertEqual(self.load(), ["キン肉マン"])
        self.serve(NEW, etag='"new"')
        self.assertEqual(self.load(), ["キン肉マン", "源泉徴収票"])
        self.assertEqual(self.logs, ["[split-dict] updated to 2 words"])
        self.assertEqual(
            sorted(p.name for p in self.path.parent.iterdir()), ["state.json", self.path.name]
        )

    def test_a_failed_update_keeps_the_copy(self):
        self.load()
        cases = {
            "not found": (OLD, {"status": 404}),
            "rate limit": (OLD, {"status": 429}),
            "malformed": ("ab\ta|c\n", {}),
            "empty": ("# note\n", {}),
            "not text": (b"\xff\xfe", {}),
            "cut off": (OLD, {"cut_bytes": 5}),
            "cut off, unknown length": (OLD, {"cut_bytes": 5, "send_length": False}),
            "cut off, not compressed": (OLD, {"cut_bytes": 5, "compress": False}),
        }
        for name, (text, changes) in cases.items():
            with self.subTest(name):
                self.serve(text, etag='"other"', **changes)
                self.assertEqual(self.load(), ["キン肉マン", "源泉徴収票"])
                self.assertEqual(len(self.logs), 1)
                self.assertIn("could not update", self.logs[0])
                self.assertEqual(self.path.read_bytes(), NEW.encode("utf-8"))
        self.serve(OLD, etag='"old"')
        self.assertEqual(self.load(), ["キン肉マン"])  # the next load asks again

    def test_an_oversized_file_is_refused(self):
        # One limit for the bytes on the wire and for the text they expand to.
        for limit in (20, len(NEW.encode("utf-8")) - 1):
            with self.subTest(limit), patch.object(split_dictionary, "MAX_BYTES", limit):
                self.assertEqual(self.load(), [])
                self.assertIn("larger than", self.logs[0])
                self.assertFalse(self.path.exists())

    def test_a_copy_that_cannot_be_read_is_downloaded_again(self):
        damaged = b"ab\ta|c\n"
        # The second one is recorded in the state as the file that the server still has.
        for digest in ("", hashlib.sha256(damaged).hexdigest()):
            with self.subTest(digest=digest):
                self.load()
                self.path.write_bytes(damaged)
                state = {"etag": self.server.etag, "sha256": digest}
                self.state_path.write_text(json.dumps(state), encoding="utf-8")
                self.server.requests.clear()
                self.assertEqual(self.load(), ["キン肉マン", "源泉徴収票"])
                self.assertIn("damaged", self.logs[0])
                self.assertEqual(self.server.requests, [None])

    def test_without_a_copy_or_a_download_nothing_is_split(self):
        self.server.status = 404
        self.assertEqual(self.load(), [])
        self.assertIn("are not split", self.logs[-1])
        self.server.status = 200
        self.assertEqual(len(self.load()), 2)  # the next load tries again

    def test_a_slow_server_does_not_hold_up_the_load(self):
        fetch = split_dictionary._fetch
        for copy, text in (([], OLD), (["キン肉マン"], NEW)):
            answer, stored = threading.Event(), threading.Event()
            self.addCleanup(answer.set)

            def slow_fetch(etag, answer=answer):
                answer.wait(10)
                return fetch(etag)

            def write(path, data, write=split_dictionary._write, stored=stored):
                write(path, data)
                if path == self.state_path:
                    stored.set()

            self.serve(text, etag=f'"{len(text)}"')
            with (
                self.subTest(copy=copy),
                patch.object(split_dictionary, "_fetch", slow_fetch),
                patch.object(split_dictionary, "_write", write),
                patch.object(split_dictionary, "WAIT_SECONDS", 0.01),
            ):
                self.assertEqual(self.load(), copy)
                self.assertIn("no answer within", self.logs[0])
                self.assertEqual(len(self.logs), 1 if copy else 2)
                answer.set()  # the download goes on, for the next load
                self.assertTrue(stored.wait(10))
        self.assertEqual(self.load(), ["キン肉マン", "源泉徴収票"])
        self.assertEqual(self.logs, [])

    def test_a_dictionary_that_cannot_be_stored_is_still_used(self):
        with patch.object(split_dictionary, "_write", side_effect=PermissionError("read-only")):
            self.assertEqual(self.load(), ["キン肉マン", "源泉徴収票"])
        self.assertIn("read-only", self.logs[0])

    def test_offline_mode_uses_the_copy_only(self):
        with patch.object(split_dictionary.hub_constants, "HF_HUB_OFFLINE", True):
            self.assertEqual(self.load(), [])
            self.path.parent.mkdir()
            self.path.write_text(NEW, encoding="utf-8")
            self.assertEqual(len(self.load()), 2)
        self.assertEqual(self.server.requests, [])


class RuntimeTests(unittest.TestCase):
    def loads(self, *, repo=SPLIT_TOKENIZER_REPO, **key):
        """Whether from_key looks for the dictionary; if so, the runtime gets its splits."""
        model = SimpleNamespace(
            cfg=SimpleNamespace(text_tokenizer_repo=repo, latent_dim=32), eval=lambda: None
        )
        splits = {"キン肉マン": ("キン", "肉", "マン")}
        with (
            patch.object(
                inference_runtime,
                "load_checkpoint",
                return_value=SimpleNamespace(state={}, train_config=None),
            ),
            patch.object(inference_runtime, "build_model"),
            patch.object(inference_runtime, "move_module", return_value=model),
            patch.object(inference_runtime, "load_tokenizer"),
            patch.object(
                inference_runtime.DACVAECodec, "load", return_value=SimpleNamespace(latent_dim=32)
            ),
            patch.object(inference_runtime, "TokenSplitsLookup") as lookup,
            patch.object(InferenceRuntime, "__init__", return_value=None) as init,
        ):
            lookup.return_value.result.return_value = splits
            InferenceRuntime.from_key(RuntimeKey(checkpoint="model.pt", model_device="cpu", **key))
        used = init.call_args.kwargs["token_splits"]
        self.assertEqual(used, splits if lookup.called else None)
        return lookup.called

    def test_the_dictionary_is_on_by_default_and_only_for_its_tokenizer(self):
        self.assertTrue(self.loads())
        self.assertFalse(self.loads(split_rare_tokens=False))
        self.assertFalse(self.loads(repo="another/tokenizer"))


if __name__ == "__main__":
    unittest.main()
