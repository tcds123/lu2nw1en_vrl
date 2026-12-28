"""Prompt templates for the APPS-Plus weekend (A0fix-AR1), verbatim from the task book §3.2."""
DIAG_PROMPT = """阅读当前完整解题技能和训练任务的执行记录。比较同题的成功与失败程序，指出具体改变了哪个算法决策或实现行为，证据来自哪些训练记录。判断当前技能是否缺少操作、表述过于抽象、存在适用条件或规则冲突，或者规则已经存在却没有在程序中体现。区分观察到的事实与尚待验证的原因。对所有程序均失败的情况，不把推测写成正确解法。也找出成功程序支持、值得保护的已有行为。优先说明最值得修订的问题、适用范围、可能副作用和依据。允许保留具体算法、数据结构、复杂度条件和实现技巧。证据不足可明确写未知。本阶段只输出诊断和证据指针。"""

REVISE_PROMPT = """根据给定的父本技能、原始训练执行证据和诊断，生成一份能独立用于新编程题的完整解题技能。自主决定哪些内容保留、纠正、合并、删除、扩展或重排。可以修改局部，也可整体重写。让有依据的操作保留足够明确的适用条件和执行步骤，保护原本正确的行为。避免把不同决策一概改成空泛检查项，或把每道训练题的实现逐条照搬。不得记忆题号、特定答案、偶然常数或隐藏用例。不要改变题目要求的输入输出契约。若没有可信的改动，允许原样保留父本。只输出完整技能正文，供下一次求解直接使用。"""

DIRECT_PROMPT = """根据父本技能和原始训练执行证据直接生成一份可独立用于新题的完整技能。自主决定哪些内容保留、纠正、合并、删除、扩展或重排。可以修改局部，也可整体重写。让有依据的操作保留足够明确的适用条件和执行步骤，保护原本正确的行为。避免把不同决策一概改成空泛检查项，或把每道训练题的实现逐条照搬。不得记忆题号、特定答案、偶然常数或隐藏用例。不要改变题目要求的输入输出契约。若没有可信的改动，允许原样保留父本。只输出完整技能正文，供下一次求解直接使用。"""

DIAG_SYSTEM = "You are an expert analyst of LLM code-generation behavior. You diagnose why a system prompt (skill) succeeds or fails on training executions. Use only the evidence given. Do not propose edits yet; output diagnosis with evidence pointers."
REVISE_SYSTEM = "You are an expert system-prompt engineer for competitive programming (stdin/stdout). You write one complete skill text."
