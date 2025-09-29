import json, boto3, mimetypes, sys, os, base64
from pathlib import Path
from botocore.exceptions import ClientError, NoCredentialsError, NoRegionError

print(">>> START caption_single_debug.py")  # proves this file is executed

REGION = os.environ.get("AWS_REGION", "us-east-1")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/images/example.png"
PROMPT = "Write a short, natural caption."

def main():
    print(f"[info] Region={REGION}", flush=True)
    print(f"[info] ModelId={MODEL_ID}", flush=True)
    print(f"[info] Image={IMG_PATH}", flush=True)

    p = Path(IMG_PATH)
    if not p.exists():
        print(f"[error] File not found: {IMG_PATH}", flush=True)
        sys.exit(1)

    mime = mimetypes.guess_type(str(p))[0] or "image/png"  # e.g., image/png
    fmt = mime.split("/")[-1]                               # e.g., png
    print(f"[info] MIME={mime} -> format={fmt}", flush=True)

    try:
        raw = p.read_bytes()
        print(f"[info] Read {len(raw)} bytes", flush=True)
    except Exception as e:
        print(f"[error] Could not read image: {e}", flush=True)
        sys.exit(1)

    # base64 STRING
    b64 = base64.b64encode(raw).decode("utf-8")

    # Correct Claude messages schema for Bedrock (base64 inline image)
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "system": "You are a helpful assistant that returns just one concise caption.",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",                 # <-- REQUIRED
                        "media_type": f"image/{fmt}",     # e.g., image/png
                        "data": b64
                    }
                },
                { "type": "text", "text": PROMPT }
            ]
        }],
        "max_tokens": 120
    }

    try:
        body_json = json.dumps(body)
        print("[info] JSON body serialized OK", flush=True)

        print("[info] Creating bedrock-runtime client...", flush=True)
        brt = boto3.client("bedrock-runtime", region_name=REGION)
        print("[info] Invoking model...", flush=True)
        resp = brt.invoke_model(modelId=MODEL_ID, body=body_json)
        payload = resp["body"].read()
        print(f"[info] Received {len(payload)} bytes from Bedrock", flush=True)

        try:
            out = json.loads(payload)
        except Exception as e:
            print("[debug] Raw payload (first 500 bytes):", payload[:500], flush=True)
            raise e

        print("[debug] Parsed JSON (first 2k chars):", json.dumps(out, indent=2)[:2000], flush=True)
        content = out["content"][0]["text"].strip()
        print("Caption:", content, flush=True)

    except NoCredentialsError:
        print("[error] No AWS credentials found. Run `aws configure` inside this shell.", flush=True)
        sys.exit(2)
    except NoRegionError:
        print("[error] No AWS region configured. Set AWS_REGION env or `aws configure`.", flush=True)
        sys.exit(2)
    except ClientError as e:
        print("[aws-error]", e, flush=True)
        if getattr(e, "response", None) and "Error" in e.response:
            print("[aws-error-detail]", e.response["Error"], flush=True)
        sys.exit(3)
    except Exception as e:
        print("[unhandled-error]", repr(e), flush=True)
        sys.exit(4)

if __name__ == "__main__":
    main()
