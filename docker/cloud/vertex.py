"""Cloud Run service identity. Use Vertex directly without user API keys."""
import asyncio
import base64
import json
from pathlib import Path
import os
import sys
import httpx

METADATA = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"

def token():
    response = httpx.get(METADATA, headers={"Metadata-Flavor":"Google"},timeout=8,trust_env=False)
    response.raise_for_status()
    return response.json()["access_token"]


def endpoint(method):
    project=os.environ["GOOGLE_CLOUD_PROJECT"]
    model=os.environ["CC_MODEL"]
    return f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/publishers/google/models/{model}:{method}"


async def complete(system, text, max_tokens, json_mode=False):
    cfg = {"maxOutputTokens":max_tokens,"thinkingConfig":{"thinkingLevel":"LOW"}}
    if json_mode:
        cfg["responseMimeType"]="application/json"
    payload = {"systemInstruction":{"parts":[{"text":system}]},
               "contents":[{"role":"user","parts":[{"text":text}]}], "generationConfig":cfg}
    auth = await asyncio.to_thread(token)
    async with httpx.AsyncClient(timeout=44,trust_env=False) as client:
        response=await client.post(endpoint("generateContent"),
                                   headers={"Authorization":"Bearer "+auth},json=payload)
        response.raise_for_status()
        candidate=response.json()["candidates"][0]
        if candidate.get("finishReason")!="STOP":
            return ""
        return "".join(p.get("text","") for p in candidate["content"]["parts"] if not p.get("thought"))


def image(path):
    data=Path(path).read_bytes()
    mime="image/png" if data.startswith(b"\x89PNG") else "image/jpeg" if data.startswith(b"\xff\xd8") else "image/webp"
    return {"inlineData":{"mimeType":mime,"data":base64.b64encode(data).decode()}}


def emit(**event):
    print(json.dumps(event), flush=True)


def run(req):
    from agent.tools.client import ToolClient
    from claim_stream import prefix
    client=ToolClient(req["socket"], client="gemini")
    tools=[]
    for spec in client.list_tools():
        if spec["name"] in req["tools"]:
            tools.append(dict(name=spec["name"],description=spec["description"],parametersJsonSchema=spec["parameters"]))
    contents=[]
    for turn in req.get("history",[]):
        q,a=turn["question"],turn["answer"]
        if turn.get("local") or turn.get("summary"):
            q,a=json.dumps({"previous_exchange":[q,a]}),"[Context only]"
        contents.extend([{"role":"user","parts":[{"text":q}]},{"role":"model","parts":[{"text":a}]}])
    contents.append({"role":"user","parts":[{"text":req["prompt"]}]+[image(p) for p in req["images"]]})
    payload={"contents":contents, "systemInstruction":{"parts":[{"text":req["system_suffix"]}]},
             "tools":[{"functionDeclarations":tools}],
             "generationConfig":{"thinkingConfig":{"thinkingLevel":"LOW"},"maxOutputTokens":8192}}
    with httpx.Client(timeout=150,trust_env=False) as api:
        for _ in range(20):
            parts=[]
            answer=""
            sent=0
            finish=None
            with api.stream("POST",endpoint("streamGenerateContent")+"?alt=sse",
                            headers={"Authorization":"Bearer "+token()},json=payload) as reply:
                if not reply.is_success:
                    print("Vertex status",reply.status_code,file=sys.stderr)
                    reply.raise_for_status()
                for line in reply.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data=json.loads(line[5:])
                    for candidate in data.get("candidates",[]):
                        finish=candidate.get("finishReason",finish)
                        for part in candidate.get("content",{}).get("parts",[]):
                            parts.append(part)
                            if part.get("thought") or not part.get("text"):
                                continue
                            answer+=part["text"]
                            if req.get("live_claims"):
                                claims=prefix(answer)
                                if len(claims)>sent:
                                    emit(type="live_claims",claims=claims)
                                    sent=len(claims)
            if finish!="STOP":
                raise ValueError("Incomplete Vertex response")
            calls=[p["functionCall"] for p in parts if "functionCall" in p]
            if not calls:
                emit(type="done",final_text=answer)
                return
            # Preserve native thought signatures and call IDs for subsequent Vertex requests.
            contents.append({"role":"model","parts":parts})
            responses=[]
            for call in calls:
                name=call["name"]
                if name not in req["tools"]:
                    raise ValueError("Unexpected tool")
                reply=client.call(name,call.get("args",{}))
                texts=[p["text"] for p in reply["content"] if p["type"]=="text"]
                images=[image(p["path"]) for p in reply["content"] if p["type"]=="image"]
                response={"name":name,"response":{"output":"\n".join(texts)}}
                if "id" in call:
                    response["id"]=call["id"]
                if images:
                    response["parts"]=images
                responses.append({"functionResponse":response})
            contents.append({"role":"user","parts":responses})
    raise RuntimeError("Tool budget exceeded")


if __name__=="__main__":
    try:
        run(json.load(sys.stdin))
    except Exception as exc:
        emit(type="error", message=type(exc).__name__)
        sys.exit(1)
