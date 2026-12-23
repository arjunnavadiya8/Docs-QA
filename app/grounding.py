"""Check that the specifics in an answer really come from the retrieved text.

Models sometimes invent YAML or change a number even when told not to. Wording may differ from the
documentation, but numbers and anything formatted as code must appear in it (or in the question).
"""

import re

WORD = re.compile(r"[A-Za-z0-9]+(?:\.\d+)*")  # Keeps 1.14.2 in one piece.
FENCED = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
INLINE = re.compile(r"`([^`\n]+)`")
LIST_NUMBER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)


def _words(text: str) -> set[str]:
    return {word.lower() for word in WORD.findall(text)}


def unsupported(answer: str, evidence: str) -> set[str]:
    """Numbers and code words in the answer that the evidence does not contain."""
    code = FENCED.findall(answer)
    prose = FENCED.sub(" ", answer)
    code += INLINE.findall(prose)
    prose = LIST_NUMBER.sub("", INLINE.sub(" ", prose))
    numbers = {word for word in _words(prose) if word[0].isdigit()}
    return (_words(" ".join(code)) | numbers) - _words(evidence)
