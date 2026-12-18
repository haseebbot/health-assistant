from __future__ import annotations

import os
import unittest

from fastapi.testclient import TestClient

from app.api.main import app


class TestHealthAssistantAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["LLM_BACKEND"] = "none"
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)

    def test_health_endpoint(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["kb_mode"], "all")

    def test_diseases_endpoint(self):
        res = self.client.get("/api/v1/diseases")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["count"], 41)
        acne = next(d for d in body["diseases"] if d["disease"] == "Acne")
        self.assertEqual(acne["recommended_specialty"], "Dermatologist")

    def test_chat_symptom_referral(self):
        res = self.client.post(
            "/api/v1/chat",
            json={
                "message": "I have skin rash, blackheads and pus-filled pimples",
                "patient_id": "TEST-001",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["recommended_specialty"], "Dermatologist")
        self.assertEqual(body["candidates"][0]["disease"], "Acne")
        self.assertFalse(body["requires_urgent_care"])
        self.assertNotIn("Sources:", body["answer"])
        self.assertNotIn("small educational dataset", body["answer"])
        self.assertTrue(len(body["disclaimer"]) > 0)

    def test_chat_unrelated_query_defaults_safely(self):
        res = self.client.post(
            "/api/v1/chat",
            json={"message": "What is the capital of France?"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["recognized_symptoms"], [])
        self.assertEqual(body["candidates"], [])
        self.assertEqual(body["recommended_specialty"], "General Physician")


if __name__ == "__main__":
    unittest.main()
