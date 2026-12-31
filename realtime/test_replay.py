import json
import unittest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from realtime.replay_gateway import position,router


class ReplayChecks(unittest.TestCase):
    def setUp(self):
        app=FastAPI()
        app.state.release_version="test"
        app.include_router(router)
        self.client=TestClient(app)

    def test_resume_and_end(self):
        res=self.client.get("/api/replay?start=93&after_id=1&speed=100")
        self.assertTrue(res.headers["content-type"].startswith("text/event-stream"))
        self.assertTrue(res.text.startswith("id: 2"))
        rows=[json.loads(s[6:]) for s in res.text.splitlines() if s.startswith("data: ")]
        self.assertEqual([r['frame_id'] for r in rows[:-1]],[1438,1439])
        self.assertEqual(rows[-1],dict(last_frame_id=1439,progress=1))
        self.assertEqual(position(15,95,2),(1,0,1344))

    def test_validation(self):
        for arg in ["start=96","speed=0","date=2026-06-31","head=2","product=unknown","loop=3"]:
            self.assertEqual(self.client.get("/api/replay?"+arg).status_code,422)
        self.assertEqual(self.client.get("/api/replay?expected_version=old").status_code,409)
        self.assertEqual(self.client.get("/api/replay?start=95&after_id=2").status_code,409)
        self.assertEqual(self.client.get("/api/replay/status").json()["source"],"sse")
