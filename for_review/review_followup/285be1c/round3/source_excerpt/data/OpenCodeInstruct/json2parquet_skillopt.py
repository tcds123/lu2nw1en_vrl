# Exact evaluator definitions extracted by export_fixture_sources.py; not a runnable optimizer.

def truncate_test_code(test_code: str, max_pairs: int = 8, max_case_bytes: int = 4096) -> str:
    """截断 test_code 到 max_pairs 个小用例, 控制单题 evaluate 耗时。

    LCB 竞赛题 (网格/矩阵类) 可有 80MB test_code 含数百万字符的 stress 用例,
    evaluator 单题最坏 6s×n用例+30s = 246s, 训练时每 group n=5 采样都 evaluate 同一题
    → 单 step 卡死。截断到小用例后最坏 6×8+30=78s, 实际小用例远快于此。

    策略:
      1. 丢弃 stdin 或 stdout > max_case_bytes 的大用例 (stress 用例, 截断内容会破坏
         stdout 比对语义, 故整对丢弃而非截断)。
      2. 剩余小用例按大小排序取最小的 max_pairs 对 (信息密度高, sample I/O 为主)。
      3. 若全是大用例 (罕见, 全被丢弃), 退化保留最小的 1 对 (截断到 max_case_bytes,
         pass_rate 信号弱但至少不卡死)。

    关键: S_0 预计算与 reward 必须用同一份 (截断后) test_code, delta pass-rate 才可比。
    故截断在数据层 (parquet 生成) 做, S_0 预计算与 reward 都读 parquet/同源 split 的截断版。
    """
    try:
        obj = json.loads(test_code)
    except (json.JSONDecodeError, TypeError):
        return test_code
    stdins = obj.get("stdin") or []
    stdouts = obj.get("stdout") or []
    n_total = min(len(stdins), len(stdouts))
    if n_total == 0:
        return test_code
    pairs = [(str(stdins[i]), str(stdouts[i])) for i in range(n_total)]
    # 1. 丢弃大用例
    small = [p for p in pairs if len(p[0]) <= max_case_bytes and len(p[1]) <= max_case_bytes]
    if small:
        small.sort(key=lambda p: len(p[0]) + len(p[1]))
        chosen = small[:max_pairs]
    else:
        # 全是大用例, 退化保留最小一对 (截断)
        pairs.sort(key=lambda p: len(p[0]) + len(p[1]))
        s, o = pairs[0]
        chosen = [(s[:max_case_bytes], o[:max_case_bytes])]
    return json.dumps({"stdin": [p[0] for p in chosen], "stdout": [p[1] for p in chosen]}, ensure_ascii=False)
