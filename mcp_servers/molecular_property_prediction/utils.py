import logging
from typing import Any, Dict, Optional

import httpx


async def http_request(
    method: str,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
    json: Optional[Dict[str, Any]] = None,
    timeout: int = 10,
) -> httpx.Response | None:
    """
    通用 HTTP 请求方法
    :param method: HTTP 方法 (GET, POST, PUT, DELETE, etc.)
    :param url: 请求的 URL
    :param headers: 请求头
    :param params: 查询参数
    :param data: 表单数据
    :param json: JSON 数据
    :param timeout: 超时时间（秒）
    :return: httpx.Response 对象
    """
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.request(
                method=method,
                url=url,
                headers=headers,
                params=params,
                data=data,
                json=json,
            )

            response.raise_for_status()  # 如果响应状态码不是 2xx，会抛出异常
            return response

    except Exception as e:
        logging.error(f"Request error: {e}")
    return None
