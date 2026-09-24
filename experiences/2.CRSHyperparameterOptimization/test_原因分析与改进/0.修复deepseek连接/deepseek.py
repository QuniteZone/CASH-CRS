# 通过服务器B代理访问DeepSeek API
# 服务器B地址: 162.14.108.122
# 请确保服务器B上已启动代理服务: python proxy_server.py

import os
import anthropic

# 通过服务器B的代理访问DeepSeek
# os.environ["ANTHROPIC_BASE_URL"] = "https://api.deepseek.com/anthropic"
os.environ["ANTHROPIC_BASE_URL"] = "http://162.14.108.122:2503/anthropic"
# 使用前设置 ANTHROPIC_API_KEY，SDK 自动从环境变量读取。

client = anthropic.Anthropic()

try:
    message = client.messages.create(
        model="deepseek-v4-flash",
        max_tokens=1000,
        system="You are a helpful assistant.",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Hi, how are you?"
                    }
                ]
            }
        ]
    )
    print(message.content)
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")