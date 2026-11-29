"""Build training-only repair examples with independently executable evidence."""

import argparse
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

from corpus import DISALLOWED, Overlap, apps_row, digest, execute, expected_returns, simple_python


BOUNDARIES = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
ARITHMETIC = {ast.Add: ast.Sub, ast.Sub: ast.Add}
CONNECTIVES = {ast.And: ast.Or, ast.Or: ast.And}
CATEGORIES = ('comparison boundary', 'arithmetic operator', 'boolean operator', 'integer constant')
SEED = 92561


def mutate(source):
    tree = ast.parse(source)
    changes = []
    for index, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in BOUNDARIES:
            changes.append((index, node.lineno, CATEGORIES[0]))
        elif isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            changes.append((index, node.lineno, CATEGORIES[1]))
        elif isinstance(node, ast.BoolOp):
            changes.append((index, node.lineno, CATEGORIES[2]))
        elif isinstance(node, ast.Constant) and type(node.value) is int and node.value in (0, 1, 2):
            changes.append((index, node.lineno, CATEGORIES[3]))
    rng = random.Random(SEED ^ int(sha256(source.encode()).hexdigest()[:8], 16))
    rng.shuffle(changes)
    for index, line, category in changes[:8]:
        candidate = ast.parse(source)
        node = list(ast.walk(candidate))[index]
        before = ast.unparse(node)
        if isinstance(node, ast.Compare):
            node.ops[0] = BOUNDARIES[type(node.ops[0])]()
        elif isinstance(node, ast.BinOp):
            node.op = ARITHMETIC[type(node.op)]()
        elif isinstance(node, ast.BoolOp):
            node.op = CONNECTIVES[type(node.op)]()
        else:
            node.value += rng.choice((-1, 1))
        yield ast.unparse(candidate), line, category, ast.unparse(node), before


def observe(program, function, inputs):
    if not function.isidentifier() or not simple_python(program):
        return None
    wrapper = f"""
import json as _repair_json
_entry = {function} if {function!r} in globals() else getattr(Solution(), {function!r})
_inputs = _repair_json.loads({json.dumps(inputs)!r})
print(_repair_json.dumps([_entry(*_arguments) for _arguments in _inputs], allow_nan=False))
"""
    result = execute(program + '\n' + wrapper, '')
    try:
        return json.loads(result)
    except (ValueError, TypeError):
        return None


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def repair(row, fixture):
    function = fixture.get('fn_name')
    if not isinstance(function, str) or len(fixture['inputs']) < 3:
        return None
    inputs = fixture['inputs']
    if not all(isinstance(inputs_for_case, list) for inputs_for_case in inputs):
        return None
    prompt, answer = row['messages']
    reference = ast.unparse(ast.parse(answer['content']))
    if '<|' in prompt['content'] or '<|' in reference:
        return None
    expected = expected_returns(observe(reference, function, inputs), fixture['outputs'])
    if expected is None:
        return None
    for broken, line, category, bad, good in mutate(reference):
        seen = observe(broken, function, inputs)
        if not isinstance(seen, list) or len(seen) != len(expected):
            continue
        failures = [index for index, values in enumerate(zip(seen, expected, strict=True)) if values[0] != values[1]]
        distinct = {compact(inputs[i]): i for i in failures}
        if len(distinct) < 2 or len(failures) == len(inputs):
            continue
        i = min(distinct.values(), key=lambda index: (len(compact(inputs[index])), index))
        observation = compact({'arguments': inputs[i], 'observed': seen[i], 'expected': expected[i]})
        if len(observation) > 384 or '<|' in observation or len(bad) + len(good) > 192:
            continue
        user = (f"Repair this implementation of `{function}` and return the full function as Python code.\n\n"
                f"{prompt['content']}\n\nImplementation with a failing test:\n```python\n{broken}\n```\n\n"
                f"Execution result for one failing input:\n{observation}")
        if len(user) > 4200:
            continue
        reasoning = (f"The observed result differs from the expected output for the supplied argument list. "
                     f"The {category} at line {line} of the implementation reads `{bad}`. "
                     f"Changing it to `{good}` repairs the calculation.")
        return {'id': f'repair-{row["id"]}', 'kind': 'code', 'family': row['family'],
                'source_id': row['id'], 'mutation': category, 'feedback_case': i,
                'independent_failing_inputs': len(distinct) - 1,
                'verified_cases': len(expected), 'answer_sha256': sha256(reference.encode()).hexdigest(),
                'messages': [{'role': 'user', 'content': user},
                             {'role': 'assistant', 'content': reference, 'reasoning_content': reasoning}]}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training', type=Path)
    parser.add_argument('development', type=Path)
    parser.add_argument('apps', type=Path)
    parser.add_argument('overlap', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--limit', type=int, default=120)
    args = parser.parse_args()
    source = args.training.read_bytes()
    training = {row['id']: row for row in map(json.loads, source.splitlines()) if row['kind'] == 'code'}
    overlap = Overlap(args.overlap)
    development = args.development.read_bytes()
    for row in map(json.loads, development.splitlines()):
        if row['kind'] == 'code':
            overlap.add(row['messages'][0]['content'])
    eligible = []
    with args.apps.open() as file:
        for item in map(json.loads, file):
            prompt = item.get('question', '')
            if not (230 <= len(prompt) <= 3000) or DISALLOWED.search(prompt):
                continue
            key = f'apps-{item["id"]}'
            family = item.get('url', '').split('?', 1)[0].rstrip('/') or key
            if int(digest(f'code/{family}')[:12], 16) % 13 == 0:
                continue
            try:
                fixture = json.loads(item['input_output'])
                has_cases = fixture.get('fn_name') and 3 <= len(fixture['inputs']) <= 18
            except (ValueError, TypeError, KeyError):
                continue
            if has_cases and not overlap.reject(prompt + '\n' + item.get('starter_code', '')):
                eligible.append((item, fixture))
    random.Random(SEED).shuffle(eligible)

    def build(record):
        item, fixture = record
        row = training.get(f'apps-{item["id"]}') or apps_row(item, allow_wrapped_returns=True)
        return repair(row, fixture) if row else None

    by_category = {name: deque() for name in CATEGORIES}
    with ThreadPoolExecutor(max_workers=8) as workers:
        for start in range(0, len(eligible), 32):
            for value in workers.map(build, eligible[start:start + 32]):
                if value:
                    by_category[value['mutation']].append(value)
            if all(len(queue) * len(CATEGORIES) >= args.limit for queue in by_category.values()):
                break
    examples = []
    while len(examples) < args.limit and any(by_category.values()):
        for queue in by_category.values():
            if queue and len(examples) < args.limit:
                examples.append(queue.popleft())
    with args.output.open('x') as out:
        for example in examples:
            print(json.dumps(example, ensure_ascii=False), file=out)
    with args.output.open('rb') as result:
        output_sha = sha256(result.read()).hexdigest()
    print(json.dumps({'examples': len(examples), 'eligible': len(eligible),
                      'training_sha256': sha256(source).hexdigest(),
                      'development_sha256': sha256(development).hexdigest(),
                      'overlap_sha256': sha256(args.overlap.read_bytes()).hexdigest(),
                      'output_sha256': output_sha, 'seed': SEED}))


if __name__ == '__main__':
    main()
