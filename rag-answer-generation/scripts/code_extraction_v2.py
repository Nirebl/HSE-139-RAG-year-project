import ast
import hashlib
import re
import textwrap


FENCE = re.compile(r'^([ \t]*)(`{3,}|~{3,})([^\n]*)\n', re.M)
PYTHON = {'', 'python', 'python3', 'py'}
FINAL = re.compile(r'(?:here (?:is|[’\']s) (?:the )?(?:corrected|updated|complete|full) code|(?:^|\n)[\s#*]*(?:corrected code|complete code|full code|code example)\b|example code to)', re.I)
ALTERNATIVE = re.compile(r'\b(?:alternatively|alternative approach|another (?:way|approach)|example using|using `?scipy\.interpolate)\b', re.I)
OPTIONAL = re.compile(r'\b(?:if you (?:also )?want|optionally|optional(?:ly)? step)\b', re.I)
QUOTED = re.compile(r'(?:^|\n)[\s*]*(?:the line:|in your code, the grid is set with:|original code:|current code:)\s*$', re.I)


def blocks(answer):
    result, position, previous_end = [], 0, 0
    while match := FENCE.search(answer, position):
        marker = match[2]
        close = re.compile(r'^[ \t]*' + re.escape(marker[0]) + '{' + str(len(marker)) + r',}[ \t]*(?:\n|$)', re.M).search(answer, match.end())
        end = close.start() if close else len(answer)
        raw = answer[match.end():end]
        code = textwrap.dedent(raw).strip()
        result.append(dict(index=len(result), language=match[3].strip().lower(), code=code,
                           raw_code=raw, start=match.start(), end=close.end() if close else len(answer),
                           complete=close is not None, before=answer[previous_end:match.start()],
                           dedented=raw.strip() != code))
        position = previous_end = result[-1]['end']
        if close is None:
            break
    return result


def signature(code):
    try:
        return ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        return code


def names(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set(), set(), set(), True
    defined, loaded, writes = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (defined if isinstance(node.ctx, ast.Store) else loaded).add(node.id)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update(a.asname or a.name.split('.')[0] for a in node.names)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.While, ast.FunctionDef, ast.ClassDef)):
            writes.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    return defined, loaded, writes, False


def extract_code(answer):
    all_blocks = blocks(answer)
    candidates = [b for b in all_blocks if b['language'] in PYTHON]
    meta = dict(all_blocks=len(all_blocks), python_blocks=len(candidates), selected_blocks=[],
                extraction_status='no_python', extraction_reason='No fenced Python', code=None,
                blocks=all_blocks, policy_version='2.0')
    if not candidates:
        return meta
    if any(not b['complete'] for b in candidates):
        return {**meta, 'extraction_status': 'incomplete_code', 'extraction_reason': 'Unclosed Python fence; no recovery or repair'}
    unique, seen = [], set()
    for block in candidates:
        key = signature(block['code'])
        if key not in seen:
            unique.append(block)
            seen.add(key)
    finals = [b for b in candidates if FINAL.search(b['before'][-700:])]
    if finals:
        selected, reason = [finals[-1]], 'Explicit final or consolidated code example'
    else:
        selected = []
        for block in unique:
            prefix = block['before'][-700:]
            if QUOTED.search(prefix):
                continue
            if selected and (ALTERNATIVE.search(prefix) or OPTIONAL.search(prefix)):
                break
            selected.append(block)
        reason = 'First recommended solution; alternatives and optional extensions excluded'
    if not selected:
        return {**meta, 'extraction_status': 'ambiguous_extraction', 'extraction_reason': 'Only quoted input fragments'}
    if len(selected) > 1:
        writes = set()
        for block in selected:
            defined, loaded, current, invalid = names(block['code'])
            if writes & current:
                return {**meta, 'extraction_status': 'ambiguous_extraction',
                        'extraction_reason': 'Repeated assignments or loops across non-consolidated blocks'}
            writes |= current
        reason = 'Ordered complementary blocks, without conflicting top-level assignments'
    code = '\n\n'.join(b['code'] for b in selected)
    return {**meta, 'code': code, 'selected_blocks': [b['index'] for b in selected],
            'selected_block': selected[-1]['index'], 'extraction_status': 'selected',
            'extraction_reason': reason, 'dedented_blocks': [b['index'] for b in selected if b['dedented']],
            'code_sha256': hashlib.sha256(code.encode()).hexdigest()}
