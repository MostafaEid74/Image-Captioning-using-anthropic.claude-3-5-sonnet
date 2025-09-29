import sys, json, mimetypes, boto3

# usage:
#   /Users/mostafaeed/image-captioning/.venv/bin/python -u src/make_manifest_from_s3.py <bucket> <prefix> > data/captions.jsonl

bucket = sys.argv[1]
prefix = sys.argv[2] if len(sys.argv) > 2 else ""

s3 = boto3.client("s3")
paginator = s3.get_paginator("list_objects_v2")
n = 0

for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
    for obj in page.get("Contents", []):
        key = obj["Key"]
        if key.endswith("/"):            # skip pseudo-folders
            continue
        mime, _ = mimetypes.guess_type(key)
        if not mime or not mime.startswith("image/"):
            continue

        model_input = {
            "anthropic_version": "bedrock-2023-05-31",
            "system": "Return only one concise caption.",
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "s3",
                            "media_type": mime,                     # e.g. image/jpeg
                            "s3_uri": "s3://%s/%s" % (bucket, key)
                        }
                    },
                    {"type": "text", "text": "Write a short, natural caption."}
                ]
            }],
            "max_tokens": 120
        }

        line = {
            "recordId": key,              # any unique id; using the S3 key is convenient
            "modelInput": model_input
        }
        print(json.dumps(line, ensure_ascii=False))
        n += 1

sys.stderr.write("// wrote %d lines to stdout\n" % n)
