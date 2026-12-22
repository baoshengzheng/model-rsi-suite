"""只在内存中模拟教师 HTTP 服务，验证报文、回执和密钥边界。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi_agent.teacher import diagnose, validate_endpoint


class TestTeacherEndpoint(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.train = Path(tmp)
        self.settings = dict(model="test-model", max_tokens=128, thinking="enabled", timeout=12, concurrency=1)
        self.rows = [dict(task_id=1, sha256="original")]
        self.enterContext(patch("rsi_agent.teacher.tasks", return_value=[dict(task_id=1)]))
        self.enterContext(patch("rsi_agent.teacher.load_trace", return_value={}))
        self.enterContext(patch("rsi.correction.teacher_requests.build_messages", return_value=[]))
        self.enterContext(patch("rsi.correction.teacher_requests.parse_diagnosis", return_value={"step": 1}))
        self.send = self.enterContext(patch("rsi_agent.teacher.send"))
        self.http = self.enterContext(patch("rsi_agent.teacher.HTTPConnection"))
        self.https = self.enterContext(patch("rsi_agent.teacher.HTTPSConnection"))

    def collect(self, key="test-credential"):
        return diagnose(self.train, {"teacher": self.settings}, self.rows, limit=1, key=key)

    def test_existing_deepseek_payload_is_unchanged(self):
        self.send.return_value = dict(status="received", finish="stop", content="{}")
        self.assertEqual(self.collect()["counts"], {"diagnosed": 1})
        self.send.assert_called_once()
        _, body, timeout = self.send.call_args.args
        self.assertEqual(timeout, 12)
        self.assertEqual(json.loads(body)["thinking"], {"type": "enabled"})
        self.http.assert_not_called()
        self.https.assert_not_called()

    def test_local_compatible_service_and_receipts(self):
        self.settings.update(provider="openai_compatible", base_url="http://127.0.0.1:8000/v1/",
                             api_key_env="SHOP_API_KEY")
        connection = self.http.return_value
        response = connection.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(dict(
            choices=[dict(finish_reason="stop", message=dict(content="{}", reasoning_content="private-note"))],
            usage=dict(prompt_tokens=9, completion_tokens=4))).encode()
        self.assertEqual(self.collect()["counts"], {"diagnosed": 1})
        self.collect()
        self.http.assert_called_once_with("127.0.0.1", 8000, timeout=12)
        method, path, body, headers = connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(headers["Authorization"], "Bearer test-credential")
        self.assertNotIn("thinking", json.loads(body))
        self.assertEqual(json.loads(body)["model"], "test-model")
        connection.close.assert_called_once()
        self.send.assert_not_called()
        reply = json.loads((self.train / "teacher/1/reply.json").read_text(encoding="utf-8"))
        self.assertEqual(reply["tokens"], {"prompt_tokens": 9, "completion_tokens": 4})
        for file in self.train.rglob("*.json"):
            self.assertNotRegex(file.read_text(encoding="utf-8"), "test-credential|private-note")

    def test_custom_endpoint_does_not_redirect_or_resend(self):
        self.settings.update(base_url="https://inference.example/v1", api_key_env="SHOP_API_KEY")
        self.https.return_value.getresponse.return_value.status = 302
        with self.assertRaises(RuntimeError):
            self.collect()
        self.assertEqual(self.collect(key=None)["counts"], {"http_error": 1})
        self.https.return_value.request.assert_called_once()
        self.https.return_value.close.assert_called_once()
        self.send.assert_not_called()

    def test_reject_invalid_credentials_and_destinations_before_dispatch(self):
        for override in (dict(provider="other"), dict(api_key_env="HOME"), dict(api_key_env="RSI_AGENT_API_KEY"),
                         dict(base_url="https://custom.example/v1"), dict(base_url="https://api.deepseek.com:8080"),
                         dict(base_url="https://user:secret@api.deepseek.com"), dict(base_url="https://api.deepseek.com?q=secret"),
                         dict(base_url="https://api.deepseek.com/#secret"), dict(base_url="http://api.deepseek.com"),
                         dict(base_url="http://other.example", api_key_env="SHOP_API_KEY")):
            with self.subTest(override=override), self.assertRaises(ValueError) as error:
                validate_endpoint(override)
            self.assertNotIn("secret", str(error.exception))
        self.settings.update(api_key_env="SHOP_API_KEY")
        with self.assertRaisesRegex(ValueError, "SHOP_API_KEY"):
            self.collect(key=None)
        self.assertFalse((self.train / "teacher").exists())
