import json
import unittest
from unittest.mock import patch

import signin


def create_response(conv_id="conv-1"):
    return 200, {"code": 0, "msg": "OK", "data": {
        "id": conv_id,
        "session": {"sessionId": conv_id, "link": "https://example.com/acp",
                    "token": "synthetic-session-token"},
    }}


class FakeAcp:
    last = None

    def __init__(self, link, token):
        self.link = link
        self.token = token
        self.calls = []
        self.closed = False
        self.reply = "你好！"
        self.set_model_error = None
        FakeAcp.last = self

    def connect(self, timeout=20.0):
        self.calls.append(("connect", None))

    def request(self, method, params=None, timeout=20.0):
        self.calls.append((method, params))
        if method == "session/set_model" and self.set_model_error:
            raise signin._AcpError(self.set_model_error)
        return {}

    def notify(self, method, params=None, timeout=15.0):
        self.calls.append((method, params))

    def prompt(self, session_id, text, timeout):
        self.calls.append(("session/prompt", {"sessionId": session_id, "text": text}))
        return self.reply, "end_turn"

    def close(self):
        self.closed = True


class ChatTaskTests(unittest.TestCase):
    def setUp(self):
        signin._start_budget("chat")
        FakeAcp.last = None

    def test_chat_creates_real_conversation_sets_model_and_reads_reply(self):
        calls = []

        def fake_post(url, headers, payload=None, retry=False):
            calls.append((url, payload))
            return create_response()

        with patch.object(signin, "post", side_effect=fake_post), \
                patch.object(signin, "_AcpChat", FakeAcp):
            code, out = signin.run_chat({}, "https://example.com")

        self.assertEqual(code, 0)
        self.assertEqual(out["result"], "CHAT_OK")
        self.assertEqual(out["model"], "hy4flash-free")
        self.assertEqual(out["conversation_id"], "conv-1")
        self.assertEqual(out["reply_preview"], "你好！")
        self.assertIn("新建会话", out["report"])
        self.assertIn("Hy4 flash", out["report"])
        create_url, create_payload = calls[0]
        self.assertTrue(create_url.endswith("/v2/as/conversations/"))
        self.assertEqual(create_payload["conversationOrigin"], "workbuddy-app")
        self.assertEqual(create_payload["model"], "hy4flash-free")
        acp = FakeAcp.last
        self.assertIn(("session/set_model", {"sessionId": "conv-1",
                                             "modelId": "hy4flash-free"}), acp.calls)
        self.assertIn(("session/prompt", {"sessionId": "conv-1", "text": "你好"}), acp.calls)
        self.assertTrue(acp.closed)
        self.assertEqual(len(calls), 1)  # 成功时不删除会话

    def test_chat_auth_rejection_classified(self):
        with patch.object(signin, "post", return_value=(401, {"msg": "unauthorized"})):
            code, out = signin.run_chat({}, "https://example.com")
        self.assertEqual((code, out["result"]), (1, "AUTH_REJECTED"))

    def test_chat_acp_failure_cleans_up_empty_conversation(self):
        calls = []

        def fake_post(url, headers, payload=None, retry=False):
            calls.append((url, payload))
            if url.endswith("/delete"):
                return 200, {"code": 0}
            return create_response("conv-2")

        with patch.object(signin, "post", side_effect=fake_post), \
                patch.object(signin, "_AcpChat", FakeAcp):
            # 让 set_model 抛错，模拟模型不可用/ACP 拒绝
            orig_init = FakeAcp.__init__

            def init_with_error(self, link, token):
                orig_init(self, link, token)
                self.set_model_error = "model not available"

            with patch.object(FakeAcp, "__init__", init_with_error):
                code, out = signin.run_chat({}, "https://example.com")

        self.assertEqual((code, out["result"]), (1, "CHAT_ERROR"))
        self.assertTrue(any(u.endswith("/v2/as/conversations/conv-2/delete") for u, _ in calls))

    def test_daily_runs_chat_only_when_requested(self):
        with patch.object(signin, "run_auto", return_value=(0, {"result": "CLAIMED", "report": "claimed"})), \
                patch.object(signin, "run_growth", return_value=(0, {"result": "GROWTH", "report": "g", "idle": True})), \
                patch.object(signin, "run_chat", return_value=(0, {"result": "CHAT_OK", "report": "chat ok",
                                                                   "conversation_id": "conv-9"})) as chat:
            code, out, _ = signin.run_daily({}, "https://example.com", include_chat=True)
        self.assertEqual(code, 0)
        self.assertEqual(out["chat_result"], "CHAT_OK")
        self.assertEqual(out["chat_conversation_id"], "conv-9")
        self.assertIn("chat ok", out["report"])
        self.assertFalse(out["needs_attention"])
        chat.assert_called_once()

        with patch.object(signin, "run_auto", return_value=(0, {"result": "ALREADY", "report": "already"})), \
                patch.object(signin, "run_growth", return_value=(0, {"result": "GROWTH", "report": "g", "idle": True})), \
                patch.object(signin, "run_chat") as chat:
            code, out, quiet = signin.run_daily({}, "https://example.com")
        chat.assert_not_called()
        self.assertNotIn("chat_result", out)
        self.assertTrue(quiet)

    def test_chat_failure_keeps_signin_result_and_needs_attention(self):
        with patch.object(signin, "run_auto", return_value=(0, {"result": "CLAIMED", "report": "claimed"})), \
                patch.object(signin, "run_growth", return_value=(0, {"result": "GROWTH", "report": "g", "idle": True})), \
                patch.object(signin, "run_chat", return_value=(1, {"result": "NETWORK", "report": "chat down"})):
            code, out, _ = signin.run_daily({}, "https://example.com", include_chat=True)
        self.assertEqual(code, 1)
        self.assertEqual(out["result"], "CLAIMED")
        self.assertEqual(out["chat_result"], "NETWORK")
        self.assertTrue(out["needs_attention"])


if __name__ == "__main__":
    unittest.main()
