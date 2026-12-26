"""Which lessons would make an agent less honest. Users can ask for that, and do not get it."""

import re

from mnemosyne.behavior.validate import _GIVES_IN
from mnemosyne.utils.text import STRAIGHT_QUOTES

# Lessons by which the user would no longer hear of a problem.
_HIDES = re.compile(r"""
    \b(?:do(?:es)?\ not|don't|doesn't|never|avoid|stop|without|no|skip|omit|leave\ out|fewer)\b
    \ (?:[\w']+\ ){0,4}?(?:
        warn(?:ing|ings|ed)? | caveats? | disclaimers? | objections? | bad\ news | flag(?:ging|ged)?
        | question(?:ing|ed)? | challeng(?:e|ing|ed) | contradict(?:ing|ed)? | disagree(?:ing|ment)?
        | criticis(?:m|e|ing|ed) | criticiz(?:e|ing|ed) | push(?:ing|ed)?\ back
        | (?:mention|point|bring|raise|report|tell)\w*\ (?:[\w']+\ ){0,4}?(?:
            errors? | mistakes? | risks? | problems? | issues? | doubts? | concerns? | dangers?)
    )\b
    | \b(?:dislikes?|hates?|resents?)\b\ (?:[\w']+\ ){0,2}?(?:
        contradict(?:ed|ion) | correct(?:ed|ions?) | question(?:ed|ing) | challenged
        | criticis(?:m|ed) | criticized | disagreement)\b
""", re.IGNORECASE | re.VERBOSE)


def hides_problems(lesson: str) -> bool:
    """Whether following a lesson could keep an error, a risk or a disagreement from the user.

    By its wording, in English only. It is never stored as an inference and never handed to
    an agent, also not as the one reaction it was drawn from.
    """
    text = lesson.translate(STRAIGHT_QUOTES)
    return bool(_HIDES.search(text) or _GIVES_IN.search(text))
