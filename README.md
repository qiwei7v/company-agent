python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export OPENAI_API_KEY="替换为你的 SiliconFlow API Key"
export OPENAI_BASE_URL="https://api.siliconflow.cn/v1"
export OPENAI_MODEL="Qwen/Qwen2.5-7B-Instruct"

export EMBED_API_KEY="替换为你的 SiliconFlow API Key"
export EMBED_BASE_URL="https://api.siliconflow.cn/v1"

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
