"""Deterministic Chinese handoff, code repair, arithmetic, and retrieval cases."""
import json
import re
import random

from grade_function import evaluate

# HF-1214/encoding/encoding.py in chat mode, plain one-user input, no tools.
BOS = "<｜begin▁of▁sentence｜>"
USER = "<｜User｜>"
ANSWER = "<｜Assistant｜></think>"
CASES = {
    "note": 100, "math-stock": 96, "math-batch": 128, "math-batch-steps": 512, "code-fix": 144,
    "code-unique": 144, "code-windows": 384, "math-recheck": 384, "lookup": 64, "lookup-alt": 64,
}


def assignment(task):
    if task == "note":
        return ("请把最新交接信息写成一条自然的中文消息，提醒接班同事带齐物品。"
                "包含时间、地点、包裹编号和工具，只写最新安排，限两句，别抄盘点记录。",
                {"required": ["17:40", "南门", "K728", "扭矩扳手"], "obsolete": ["16:20", "北门", "K702"]})
    if task == "math-stock":
        return ("按本次维修单计算。先从库存中拿出18盒零件，每盒24个，原有36个散件也一起使用。"
                "第一班用135个，第二班比第一班少用28个。还剩多少个？列出算式，最后一行写“答案：数字”。",
                {"answer": 18 * 24 + 36 - 135 - (135 - 28)})
    if task == "math-batch":
        return ("一批货有16箱，每箱36个。返工了其中的八分之一，剩下的按每包15个装满，不满一包的单放。"
                "能装满多少包，还剩几个？最后一行只写“整包数|剩余数”，用阿拉伯数字。",
                {"values": list(divmod(16 * 36 * 7 // 8, 15))})
    if task == "math-batch-steps":
        prompt,answer=assignment("math-batch")
        return prompt.replace("最后一行", "请先依次列式算出货物总数、返工数量、剩余数量，再做带余除法。最后一行"),answer
    if task == "math-recheck":
        return ("质检组收到了12箱探头，每箱45个。先拿出总数的六分之一作抽检，抽检品本次不再装箱。"
                "随后补入已通过检验的18个。余下可装箱的探头每盒装16个，只计整盒。"
                "依次列式，最后一行只写整盒数和剩余个数，用竖线分隔。",
                {"values": list(divmod(12 * 45 * 5 // 6 + 18, 16))})
    if task == "code-windows":
        return ("下面是一段有缺陷的 Python 监测程序。请保留函数名 alarm_windows 和参数 values，修复它。"
                "values 的元素只会是整数或 None，不允许修改输入。严格大于零的连续读数构成一段，"
                "None、零和负数都截断。只保留长度至少为 2 的完整段，按起点先后返回列表。"
                "每段是 [起点, 终点, 峰值]，从 0 编号，包含起点且不包含终点。末尾仍为正数也要结算。"
                "例如 [1, 4, None, 3, -1, 5, 2] 应返回 [[0, 2, 4], [5, 7, 5]]。"
                "只输出一个包含完整函数的 Python 代码块，不要解释、导入或写调用示例。\n"
                "def alarm_windows(values):\n"
                "    result = []\n"
                "    start, peak = 0, 0\n"
                "    for i, x in enumerate(values):\n"
                "        if x:\n"
                "            peak = max(x, peak)\n"
                "        else:\n"
                "            if i - start > 2:\n"
                "                result.append([start, i - 1, peak])\n"
                "            start = i\n"
                "    return result",
                {"name": "alarm_windows", "tests": [[[],[]],[[1],[]],[[1,2],[[0,2,2]]],
                    [[0,1,3,2],[[1,4,3]]],[[None,-1,0,3,None],[]],
                    [[5,3,None,3,-1,5,2],[[0,2,5],[5,7,5]]],[[9,0,1,1],[[2,4,1]]],
                    [[4,4,-3,2,1,0],[[0,2,4],[3,5,2]]],[[2,None,3,4,None,9,2,5],[[2,4,4],[5,8,9]]]]})
    if task == "code-fix":
        return ("修复 Python 函数，返回相邻相同元素的最长连续段长度。空列表返回0。"
                "只输出一个 Python 代码块，不要解释，保留函数名。\n"
                "def longest_run(nums):\n    best = cur = 1\n    for i in range(1, len(nums)):\n"
                "        if nums[i] == nums[i-1]:\n            cur += 1\n"
                "        else:\n            best = max(best, cur)\n            cur = 1\n    return best",
                {"name": "longest_run", "tests": [[[],0],[[3],1],[[1,2,2],2],[[4,4,4],3],
                    [[1,1,2,3,3,3,4],3],[[2,3,4,5],1],[[-1,0,-1,-1,-1],3]]})
    if task == "code-unique":
        return ("用 Python 写 second_largest(nums)，返回第二大的不同整数。若不足两个不同值则返回 None。"
                "不要改变输入，只输出一个 Python 代码块，不要解释。",
                {"name": "second_largest", "tests": [[[3,1,4,4,5],4],[[10,5,8],8],[[1,2],1],[[7,7,3,2],3],
                    [[],None],[[88],None],[[-1,-1,-4,-7],-4],[[9,9,9],None]]})
    raise ValueError(task)


def chat_tokens(user, answer, n, post):
    body = {"messages": [{"role": "user", "content": user}], "add_generation_prompt": True,
            "chat_template_kwargs": {"thinking_mode":"chat", "enable_thinking":False},
            "reasoning_effort":"none"}
    response = json.load(post("/apply-template", body))
    if response["prompt"] != BOS + USER + user + ANSWER:
        raise ValueError("unexpected 1214 chat template boundaries: " +
                         repr((response["prompt"][:50], response["prompt"][-50:])))
    tokens = response["tokens"]
    if tokens[0] != 0 or not all(isinstance(t, int) for t in tokens):
        raise ValueError("unexpected template token structure")
    return tokens, dict(answer, messages=body["messages"], prompt_text=response["prompt"],
                        template_kwargs=body["chat_template_kwargs"], rows=n)


def direct_task(task):
    question, answer = assignment(task)
    if task=="note":
        question = ("旧安排是 16:20 到北门领取 K702。\n"
                    "更新后改为 17:40 到南门领取 K728，取件时记得带扭矩扳手。\n\n" + question)
    return question, answer


def make_direct(task, post):
    user, answer = direct_task(task)
    prompt, record = chat_tokens(user, answer, 0, post)
    record["direct"] = True
    return prompt, record, ""


def make_case(task, size, post):
    if task not in CASES or size < 2048:
        raise ValueError(task)
    rng = random.Random(88207 if task.endswith("-alt") else 23121)
    items = ("电源线", "继电器", "探头", "端子", "轴承", "垫圈", "滚轮", "滑块", "长螺栓", "防尘罩")
    lines = [f"记录{i:04d}，{rng.choice(items)}批次{rng.randint(100,999)}，货位{rng.choice('ABCD')}{rng.randint(10,99)}，"
             f"盘点数{rng.randint(1000,9999)}。\n" for i in range(size // 12)]
    if task == "note":
        lines[5] = "旧安排：16:20到北门领取K702。\n"
        lines[32] = "交接更新：取件改到17:40，地点改成南门，包裹换成K728。\n"
        lines[49] = "交接补充：取件时别忘了带扭矩扳手，时间地点不变。\n"

    def render(n, pad):
        if task.startswith("lookup"):
            indices = (n // 12, n // 3, 2 * n // 3, n - 2)
            values = [int(re.search(r"盘点数(\d+)", lines[i])[1]) for i in indices]
            question = "依次查出记录" + "、".join(f"{i:04d}" for i in indices) + "的盘点数。只写四个数字，用竖线分隔，不要抄记录。"
            answer = {"indices": indices, "values": values}
        else:
            question, answer = assignment(task)
        user = ("这是维修仓库的交接清单。请阅读下面的记录，再完成末尾任务。\n"
                + "".join(lines[:n]) + "清单校验码：" + pad + "\n\n" + question)
        return chat_tokens(user, answer, n, post)

    # Search whole records, then fill the remaining space using a numeric checksum.
    lo, hi = 50, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(render(mid, "731")[0]) <= size:
            lo = mid
        else:
            hi = mid - 1
    prompt, record = render(lo, "731")
    gap = size - len(prompt)
    if gap < 0:
        raise ValueError("context too small")
    checksum = "".join(f"{rng.randrange(100,1000):03d}" for _ in range(gap + 1))
    prompt, record = render(lo, checksum)
    if len(prompt) != size:
        raise ValueError(f"requested {size}, got {len(prompt)} after checksum")
    return prompt, record, ""


def score_case(task, text, record):
    answer = text.strip()
    final = answer.splitlines()[-1].strip() if answer else ""
    if task.startswith("code-"):
        block = re.fullmatch(r"\x60{3}(?:python|py)\s*(.*?)\s*\x60{3}", answer, re.S | re.I)
        code = block[1] if block else answer
        result = evaluate(code, record["name"], record["tests"], preserve_input=task in ("code-unique","code-windows"))
        return dict(task=task, correct=result["evaluated"] and result["passed"] == result["total"],
                    format_ok=bool(block), tests_passed=result["passed"], tests_total=result["total"],
                    error=result["error"], evaluated=result["evaluated"], text=text)
    if task == "note":
        normalized = answer.replace("：", ":")
        missing = [s for s in record["required"] if s not in normalized]
        obsolete = [s for s in record["obsolete"] if s in normalized]
        return dict(task=task, text=text, correct=not missing and not obsolete,
                    missing=missing, obsolete=obsolete, format_ok=0 < len(re.findall(r"[。！？]+", answer)) <= 2)
    if task == "math-stock":
        match = re.fullmatch(r"答案[:：]\s*(\d+)", final)
        return dict(task=task, text=text, format_ok=bool(match), expected=record["answer"],
                    correct=bool(match and int(match[1]) == record["answer"]))
    values = [str(v) for v in record["values"]]
    value_line = final if task in ("math-batch","math-batch-steps","math-recheck") else answer
    numbers = re.findall(r"\d+", value_line)
    return dict(task=task, text=text, correct=numbers == values, format_ok=value_line == "|".join(values),
                content_correct=sum(a == b for a,b in zip(numbers, values)), total=len(values), expected=values)
