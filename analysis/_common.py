"""Shared helpers for the analysis extractors in this directory."""
import os
import re

ANALYSIS_DIR = os.path.abspath(
    os.environ.get("PYMT5_ANALYSIS_DIR", os.path.dirname(os.path.abspath(__file__)))
)


def load_js(filename):
    with open(os.path.join(ANALYSIS_DIR, filename), 'r', encoding='utf-8') as f:
        return f.read()


def semi_demin(code):
    """Very basic de-minification for readability."""
    code = code.replace(';', ';\n')
    code = code.replace('{', '{\n')
    code = code.replace('}', '}\n')
    return code


def extract_context(text, pos, before=500, after=1500):
    start = max(0, pos - before)
    end = min(len(text), pos + after)
    return text[start:end]


def extract_around(text, pattern, context=300):
    """Extract code snippets around pattern matches."""
    results = []
    for m in re.finditer(pattern, text):
        start = max(0, m.start() - context)
        end = min(len(text), m.end() + context)
        results.append({
            'match': m.group(),
            'context': text[start:end],
            'pos': m.start()
        })
    return results
