"""Build a frozen Chinese threshold suite and evaluate it using local Ollama."""

import argparse
import hashlib
import json
import operator
import random
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
API = "http://127.0.0.1:11434"
OPENER = build_opener(ProxyHandler({}))
COMPARISONS = {
    "gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le,
}
FORMS = (
    ("ge", "不少于", "negated"), ("ge", "不低于", "negated"),
    ("ge", "至少", "direct"), ("ge", "≥", "symbolic"),
    ("le", "不多于", "negated"), ("le", "不超过", "negated"),
    ("le", "至多", "direct"), ("le", "≤", "symbolic"),
    ("gt", "超过", "strict"), ("gt", ">", "symbolic"),
    ("lt", "低于", "strict"), ("lt", "<", "symbolic"),
)
MIXED_WORDING = {"不少于", "至少", "≥", "不超过", "至多", "≤"}
FAMILIES = (
    ("校准记录条数", "条", 37, "审核员核对了归档清单。"),
    ("教室的可用座位数", "个", 68, "现场清点已结束。"),
    ("河岸样方内的苗木棵数", "棵", 103, "调查员复核了样方记录。"),
    ("维修用时", "分钟", 247, "工单保存了准确的起止时刻。"),
    ("试验通道内的空气流量", "立方米/小时", 360, "计量员从仪表读取了精确流量。"),
    ("报名系统中的有效申请数", "份", 875, "去重后完成了逐项复核。"),
    ("本批发货箱数", "箱", 1239, "仓管员完成了本批出库盘点。"),
    ("本周仪表校验次数", "次", 7284, "系统汇总了本周全部校验记录。"),
    ("本月实际用电量", "千瓦时", 113700, "抄表员已核对月度读数。"),
    ("本批材料的净重", "克", 247600, "秤重时已扣除容器重量。"),
    ("监测数据文件大小", "字节", 315420, "文件系统报告了精确大小。"),
    ("清查登记的林地面积", "平方米", 528930, "测绘系统给出了本次登记值。"),
)
LABEL_PATTERN = re.compile(r"(?:答案\s*[:：]\s*)?(?:[（(]\s*)?([AB])(?:\s*[）)])?[。．.!！]?\Z", re.I)
MAPPINGS = {
    "ab": ("A", "A=满足，B=不满足"),
    "ba": ("B", "A=不满足，B=满足"),
}


def render_number(value, style):
    if style == "integer":
        return str(value)
    scaled = format(Decimal(value) / Decimal(10000), "f")
    return scaled + "万"


def make_cases(set_name, family, metric, unit, threshold, context,
               comparison, wording, form, notation, requirement):
    for offset in (-1, 0, 1):
        observed = threshold + offset
        number = render_number(observed, notation)
        passes = COMPARISONS[comparison](observed, threshold)
        for mapping, (accept, labels) in MAPPINGS.items():
            expected = accept if passes else ("B" if accept == "A" else "A")
            prompt = (
                "仅判断记录是否满足条款中的这一个数值条件。按精确数值判断。"
                f"只输出一个字母。{labels}。\n"
                f"语境：{context}\n"
                f"记录：{metric}恰好为{number}{unit}。\n"
                f"条件：{requirement}\n"
                "答案："
            )
            yield {
                "set": set_name, "family_id": family, "operator": comparison,
                "wording": wording, "form": form, "offset": offset, "mapping": mapping,
                "notation": notation, "threshold": threshold, "observed": observed,
                "expected": expected, "prompt": prompt,
            }


def controlled_cases():
    for index, (metric, unit, threshold, context) in enumerate(FAMILIES):
        for comparison, wording, form in FORMS:
            requirement = f"{metric}{wording}{threshold}{unit}。"
            family_id = f"controlled-{index + 1:02}"
            args = (family_id, metric, unit, threshold, context, comparison, wording, form)
            yield from make_cases("controlled", *args, "integer", requirement)
            if index >= 8 and wording in MIXED_WORDING:
                yield from make_cases("mixed", *args, "mixed", requirement)


def real_cases():
    clauses = json.loads((HERE / "clauses.json").read_text())
    if len({item["id"] for item in clauses}) != len(clauses):
        raise ValueError("Duplicate natural clause ID.")
    for item in clauses:
        yield from make_cases(
            "real", item["id"], item["metric"], item["unit"], item["threshold"],
            item["context"] or "只考察引文中的这一个数值条件。",
            item["operator"], item["requirement"], "original", "integer", item["requirement"],
        )


def ollama(path, payload=None, *, timeout=90):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def model_details(name):
    entries = [item for item in ollama("/api/tags")["models"] if item["name"] == name]
    if len(entries) != 1:
        raise ValueError(f"Local model {name} is missing or ambiguous.")
    entry = entries[0]
    entry["runtime_version"] = ollama("/api/version")["version"]
    entry["capabilities"] = ollama("/api/show", {"model": name}).get("capabilities", [])
    return entry


def query(name, entry, prompt):
    config = {
        "model": name, "prompt": prompt, "stream": False, "keep_alive": "20m",
        "options": {"temperature": 0, "seed": 42, "num_predict": 8, "num_ctx": entry.get("num_ctx", 2048)},
    }
    if "thinking" in entry["capabilities"]:
        config["think"] = False
    timeout = entry.get("generation_timeout", 90)
    for attempt in range(3):
        try:
            response = ollama("/api/generate", config, timeout=timeout)
            if response.get("error") or response.get("done") is not True or not response.get("done_reason"):
                raise URLError(response.get("error") or "Local generation did not complete.")
            return response
        except (URLError, TimeoutError) as error:
            if attempt == 2 or (getattr(error, "code", 500) or 500) < 500:
                raise
            print(f"Local inference retry {attempt + 1}: {error}", file=sys.stderr, flush=True)
            time.sleep(2 ** attempt)


def artifact_text(cases):
    return "".join(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n" for case in cases)


def register_cases(cases, path):
    data = artifact_text(cases)
    if path.exists() and path.read_text() != data:
        raise ValueError(f"Case suite differs from the frozen file at {path}.")
    if not path.exists():
        path.write_text(data)
    return hashlib.sha256(data.encode()).hexdigest()


def evaluate(cases, entry, output_path, digest, *, before_query=None, max_new=None):
    rows = []
    name = entry["name"]
    metadata = {
        "model": name, "model_digest": entry["digest"],
        "runtime_version": entry["runtime_version"],
        "quantization": entry["details"]["quantization_level"], "suite_sha256": digest,
    }
    if "num_ctx" in entry:
        metadata["num_ctx"] = entry["num_ctx"]
    if output_path.exists():
        rows = [json.loads(line) for line in output_path.read_text().splitlines()]
        for case, old in zip(cases[:len(rows)], rows, strict=True):
            for key, expected in (case | metadata).items():
                if old.get(key) != expected:
                    raise ValueError(f"Resume collision in {output_path}: {key}")
    start = time.monotonic()
    end = len(cases) if max_new is None else min(len(cases), len(rows) + max_new)
    with output_path.open("a") as output:
        for index, case in enumerate(cases[len(rows):end], len(rows) + 1):
            if before_query is not None:
                before_query()
            response = query(name, entry, case["prompt"])
            raw = response["response"]
            parsed = LABEL_PATTERN.fullmatch(raw.strip())
            row = case | metadata | {
                "prediction": parsed.group(1).upper() if parsed else "",
                "raw_prediction": raw, "done_reason": response.get("done_reason"),
                "duration_ns": response.get("total_duration"),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            if index % 48 == 0 or index == end:
                print(f"{name}: {index}/{len(cases)} ({time.monotonic() - start:.1f}s this session)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--suite", choices=("controlled", "real"), default="controlled")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and (not args.model or not args.output):
        parser.error("Evaluation requires --model and --output.")
    cases = list(controlled_cases() if args.suite == "controlled" else real_cases())
    random.Random(84261).shuffle(cases)
    if not cases:
        raise ValueError("Empty evaluation suite.")
    cases_path = HERE / f"cases-{args.suite}.jsonl"
    digest = register_cases(cases, cases_path)
    print(f"{args.suite}: {len(cases)} cases, sha256 {digest}", flush=True)
    if not args.prepare_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        entry = model_details(args.model)
        evaluate(cases, entry, args.output, digest)


if __name__ == "__main__":
    main()
