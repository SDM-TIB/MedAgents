"""No inference or external network access."""
import asyncio
import json
from unittest.mock import patch
import httpx
from conversation import plan_chat, validate


def test_reject_untrusted_output():
    for value in (None, {}, {"action":"research"}, {"action":"demo","question":"Advice."},
                  {"action":"demo","question":"What next?", "answer":"No"},
                  {"action":"social","kind":"x","language":"en"}):
        assert validate(value) == {}
    assert "social" in validate(dict(action="social",kind="thanks",language="de"))


def test_plan_model():
    async def simulate(self,url,**kwargs):
        data = kwargs["json"]
        assert data["model"]=="qwen/qwen4-35b-a3b"
        user = json.loads(data["messages"][-1]["content"])
        assert user["previous_questions"]==["previous"]
        assert "private" not in str(user)
        if user["message"]=="timeout":
            raise httpx.ReadTimeout("offline")
        content = json.dumps(dict(action="demo",question="Wie funktioniert das Beispiel?")) if user["message"]=="demo" else "invalid"
        return httpx.Response(200,request=httpx.Request("POST",url),json={"choices":[{"message":{"content":content}}]})
    with patch.object(httpx.AsyncClient,"post",simulate):
        for message in ["demo","timeout","invalid"]:
            result=asyncio.run(plan_chat(message,[dict(question="previous",answer="private")],"de"))
            assert result == ({"example":"Wie funktioniert das Beispiel?"} if message=="demo" else {})
