import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(
    base_url="http://localhost:11434",
    api_key="ollama",
)

message = client.messages.create(
    model="qwen2.5-coder:7b",
    max_tokens=1024,
    messages = [
        {
            "role": "user",
            "content": "Hello Qwen!, reply in one sentence."
        }
    ]
)

for block in message.content:
    if block.type == "text":
        print(block.text)
