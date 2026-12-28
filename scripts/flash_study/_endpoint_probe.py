#!/usr/bin/env python3 -I
"""一次性端点连通性探测 (不入库). 读 yaml 配置, 向目标端点发极小请求."""
import sys, time, json
def main():
    import importlib.util
    # 手动解析 yaml (避免 venv yaml 污染)
    spec = importlib.util.spec_from_file_location("ydumper", "/data/zhuldz/lunwen/scripts/flash_study/_yaml_lite.py")
    ym = importlib.util.module_from_spec(spec); spec.loader.exec_module(ym)
    cfg = ym.load_provider("/data/zhuldz/lunwen/configs/models_aimp.local.yaml", sys.argv[1])
    import requests
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    t0 = time.time()
    try:
        r = requests.post(url, headers={"Authorization": "Bearer " + cfg["api_key"],
                                        "Content-Type": "application/json"},
            json={"model": cfg["model"],
                  "messages": [{"role": "user", "content": "Reply with exactly: PONG"}],
                  "max_tokens": 20,
                  "chat_template_kwargs": {"thinking": False}},
            timeout=50)
        print("status:", r.status_code, "dt:", round(time.time()-t0,1), "s")
        print("body[:600]:", r.text[:600])
    except Exception as e:
        print("ERR dt:", round(time.time()-t0,1), "s", type(e).__name__, str(e)[:200])

if __name__ == "__main__":
    main()
