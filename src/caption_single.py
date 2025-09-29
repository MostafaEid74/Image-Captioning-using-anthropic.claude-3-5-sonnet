import os, sys, json, base64, mimetypes
from pathlib import Path
import boto3

REGION = os.environ.get("AWS_REGION", "us-east-1")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")

def caption_image(path, prompt="Write a short, natural caption."):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    mime = mimetypes.guess_type(str(p))[0] or "image/png"   # e.g. image/png
    fmt = mime.split("/")[-1]                                # e.g. png

    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("utf-8")

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "system": "Return only one concise caption.",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": f"image/{fmt}", "data": b64}},
                {"type": "text", "text": prompt}
            ]
        }],
        "max_tokens": 120
    }

    client = boto3.client("bedrock-runtime", region_name=REGION)
    resp = client.invoke_model(modelId=MODEL_ID, body=json.dumps(body))
    out = json.loads(resp["body"].read())
    return out["content"][0]["text"].strip()

if __name__ == "__main__":
    img = sys.argv[1] if len(sys.argv) > 1 else "data/images/example.png"
    print(caption_image(img))
