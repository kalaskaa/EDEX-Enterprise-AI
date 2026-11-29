
import os
import boto3
from dotenv import load_dotenv

load_dotenv()

region = os.getenv("AWS_REGION")
access_key = os.getenv("AWS_ACCESS_KEY_ID")
secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

print("Configured region:", region)
print("Access key loaded:", bool(access_key))
print("Secret key loaded:", bool(secret_key))

session = boto3.Session(
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    region_name=region
)

sts = session.client("sts")
identity = sts.get_caller_identity()

print("\nPython AWS Identity:")
print("Account:", identity["Account"])
print("User ARN:", identity["Arn"])

bedrock = session.client("bedrock-runtime")

print("\nBedrock Configuration:")
print("Region:", bedrock.meta.region_name)
print("Embedding model:", os.getenv("BEDROCK_EMBED_MODEL"))
print("Chat model:", os.getenv("BEDROCK_CHAT_MODEL"))
