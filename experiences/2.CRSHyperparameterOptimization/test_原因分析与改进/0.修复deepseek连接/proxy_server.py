#!/usr/bin/env python3
"""
DeepSeek API 反向代理服务

运行在服务器B上，允许服务器A通过此代理访问DeepSeek API

使用方法：
1. 在服务器B上安装依赖: pip install fastapi uvicorn httpx
2. 启动服务: python proxy_server.py
3. 服务器A的客户端代码将 base_url 设置为: http://162.14.108.122:8000
"""

from fastapi import FastAPI, Request, Response
import httpx
import asyncio

app = FastAPI(title="DeepSeek API Proxy", version="1.0")

# DeepSeek API 的官方地址
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# 允许的路径前缀
ALLOWED_PATHS = ["/v1/", "/anthropic/"]

@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def proxy(request: Request, full_path: str):
    # 构建目标URL
    target_url = f"{DEEPSEEK_BASE_URL}/{full_path}"
    
    # 验证路径是否允许
    is_allowed = any(full_path.startswith(path.strip("/")) for path in ALLOWED_PATHS)
    if not is_allowed:
        return Response(content=f"Path not allowed: {full_path}", status_code=403)
    
    # 获取原始请求头
    headers = dict(request.headers)
    # 移除可能导致问题的头
    headers.pop("host", None)
    headers.pop("content-length", None)
    
    try:
        # 创建HTTP客户端并转发请求
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(60.0),
            follow_redirects=True
        ) as client:
            response = await client.request(
                method=request.method,
                url=target_url,
                headers=headers,
                content=await request.body(),
                stream=True
            )
            
            # 构建响应
            return Response(
                content=response.aiter_bytes(),
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.headers.get("content-type")
            )
    
    except httpx.HTTPError as e:
        return Response(content=f"Proxy error: {str(e)}", status_code=500)
    except Exception as e:
        return Response(content=f"Server error: {str(e)}", status_code=500)

@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "ok", "service": "DeepSeek API Proxy"}

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting DeepSeek API Proxy Server...")
    print(f"📡 Listening on: http://0.0.0.0:8000")
    print(f"🔄 Forwarding to: {DEEPSEEK_BASE_URL}")
    uvicorn.run(app, host="0.0.0.0", port=8000)
