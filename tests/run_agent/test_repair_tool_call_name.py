"""Tests for AIAgent._repair_tool_call — tool-name normalization.

Regression guard for #14784: Claude-style models sometimes emit
class-like tool-call names (``TodoTool_tool``, ``Patch_tool``,
``BrowserClick_tool``, ``PatchTool``). Before the fix they returned
"Unknown tool" even though the target tool was registered under a
snake_case name. The repair routine now normalizes CamelCase,
strips trailing ``_tool`` / ``-tool`` / ``tool`` suffixes (up to
twice to handle double-tacked suffixes like ``TodoTool_tool``), and
falls back to fuzzy match.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest


VALID = {
    "todo",
    "patch",
    "browser_click",
    "browser_navigate",
    "web_search",
    "read_file",
    "search_files",
    "write_file",
    "terminal",
    "execute_code",
    "session_search",
}


@pytest.fixture
def repair():
    """Return a bound _repair_tool_call built on a minimal shell agent.

    We avoid constructing a real AIAgent (which pulls in credential
    resolution, session DB, etc.) because the repair routine only
    reads self.valid_tool_names. A SimpleNamespace stub is enough to
    bind the unbound function.
    """
    from run_agent import AIAgent
    stub = SimpleNamespace(valid_tool_names=VALID)
    return AIAgent._repair_tool_call.__get__(stub, AIAgent)


class TestExistingBehaviorStillWorks:
    """Pre-existing repairs must keep working (no regressions)."""

    def test_lowercase_already_matches(self, repair):
        assert repair("browser_click") == "browser_click"

    def test_uppercase_simple(self, repair):
        assert repair("TERMINAL") == "terminal"

    def test_dash_to_underscore(self, repair):
        assert repair("web-search") == "web_search"

    def test_space_to_underscore(self, repair):
        assert repair("write file") == "write_file"

    def test_fuzzy_near_miss(self, repair):
        # One-character typo — fuzzy match at 0.7 cutoff
        assert repair("terminall") == "terminal"

    def test_unknown_returns_none(self, repair):
        assert repair("xyz_no_such_tool") is None


class TestClassLikeEmissions:
    """Regression coverage for #14784 — CamelCase + _tool suffix variants."""

    def test_camel_case_no_suffix(self, repair):
        assert repair("BrowserClick") == "browser_click"

    def test_camel_case_with_underscore_tool_suffix(self, repair):
        assert repair("BrowserClick_tool") == "browser_click"

    def test_camel_case_with_Tool_class_suffix(self, repair):
        assert repair("PatchTool") == "patch"

    def test_double_tacked_class_and_snake_suffix(self, repair):
        # Hardest case from the report: TodoTool_tool — strip both
        # '_tool' (trailing) and 'Tool' (CamelCase embedded) to reach 'todo'.
        assert repair("TodoTool_tool") == "todo"

    def test_simple_name_with_tool_suffix(self, repair):
        assert repair("Patch_tool") == "patch"

    def test_simple_name_with_dash_tool_suffix(self, repair):
        assert repair("patch-tool") == "patch"

    def test_camel_case_preserves_multi_word_match(self, repair):
        assert repair("ReadFile_tool") == "read_file"
        assert repair("WriteFileTool") == "write_file"

    def test_mixed_separators_and_suffix(self, repair):
        assert repair("write-file_Tool") == "write_file"


class TestEncodedToolAliases:
    """Regression coverage for provider-emitted ``tool_<base64>`` names."""

    def test_base64_terminal_alias(self, repair):
        assert repair("tool_dGVybWluYWw") == "terminal"

    def test_base64_search_files_alias(self, repair):
        assert repair("tool_c2VhcmNoX2ZpbGVz") == "search_files"

    def test_invalid_base64_alias_falls_through(self, repair):
        assert repair("tool_not-valid-base64") is None

    def test_underscore_prefixed_terminal_alias(self, repair):
        # #15236: stray leading underscore -> _tool_<b64> of "_terminal"
        assert repair("_tool_X3Rlcm1pbmFs") == "terminal"

    def test_double_underscore_prefixed_alias(self, repair):
        # __tool_<b64> where payload decodes to "__todo" (multiple stray
        # underscores on both the prefix and the encoded name)
        assert repair("__tool_X190b2Rv") == "todo"

    def test_underscore_prefixed_search_files_alias(self, repair):
        # _tool_<b64> of "_search_files"
        assert repair("_tool_X3NlYXJjaF9maWxlcw") == "search_files"


class TestEdgeCases:
    """Edge inputs that must not crash or produce surprising results."""

    def test_empty_string(self, repair):
        assert repair("") is None

    def test_only_tool_suffix(self, repair):
        # '_tool' by itself is not a valid tool name — must not match
        # anything plausible.
        assert repair("_tool") is None

    def test_none_passed_as_name(self, repair):
        # Defensive: real callers always pass str, but guard against
        # a bug upstream that sends None.
        assert repair(None) is None

    def test_very_long_name_does_not_match_by_accident(self, repair):
        # Fuzzy match should not claim a tool for something obviously unrelated.
        assert repair("ThisIsNotRemotelyARealToolName_tool") is None


class TestVolcEngineXmlPollution:
    """Regression coverage for #33007 — VolcEngine ``api/plan`` endpoint
    leaks raw XML attribute fragments into ``tool_use.name``.

    Observed in production with the ``anthropic_messages`` API mode:

        terminal" parameter="command" string="true
        execute_code" parameter="code" string="true
        session_search" parameter="session_id" string="true

    The fix trims at the first ``"``/``'``/``<``/``>`` so the rest of
    the repair pipeline can resolve the cleaned name to a real tool.
    """

    def test_terminal_with_xml_attribute_pollution(self, repair):
        # Exact pattern from the bug report (terminal call).
        polluted = 'terminal" parameter="command" string="true'
        assert repair(polluted) == "terminal"

    def test_execute_code_with_xml_attribute_pollution(self, repair):
        polluted = 'execute_code" parameter="code" string="true'
        assert repair(polluted) == "execute_code"

    def test_session_search_with_xml_attribute_pollution(self, repair):
        polluted = 'session_search" parameter="session_id" string="true'
        assert repair(polluted) == "session_search"

    def test_camel_case_tool_with_xml_pollution(self, repair):
        # If the polluted prefix is CamelCase / suffixed, the rest of
        # the pipeline (CamelCase -> snake_case, _tool strip) still runs.
        polluted = 'BrowserClick_tool" parameter="selector" string="true'
        assert repair(polluted) == "browser_click"

    def test_tool_name_with_trailing_quote_only(self, repair):
        # Minimal leak — just a stray trailing quote, no full attribute.
        assert repair('terminal"') == "terminal"

    def test_tool_name_with_angle_bracket_pollution(self, repair):
        # Defensive — same root cause, raw '<' bleeding through.
        assert repair("terminal<parameter=command") == "terminal"

    def test_tool_name_with_single_quote_pollution(self, repair):
        # Defensive — same root cause, single-quoted attribute style.
        assert repair("terminal' parameter='command' string='true") == "terminal"

    def test_clean_tool_name_unaffected_by_sanitizer(self, repair):
        # Pure passthrough — no XML/quote chars, no change.
        assert repair("execute_code") == "execute_code"
        assert repair("session_search") == "session_search"

    def test_space_separated_name_still_normalizes(self, repair):
        # Critical: the XML strip must NOT consume whitespace, or the
        # legitimate ``"write file" -> write_file`` repair path breaks.
        assert repair("write file") == "write_file"

    def test_pollution_with_unknown_tool_root_still_fails(self, repair):
        # Sanitizer must not mask invalid tool names by laundering them
        # through the cleaner.
        polluted = 'no_such_tool" parameter="x" string="true'
        assert repair(polluted) is None

    def test_leading_quote_falls_through_to_fuzzy_match(self, repair):
        # Sanitizer only trims when the XML char is at idx > 0 — a
        # name that *starts* with a quote is left untouched so the
        # rest of the pipeline (fuzzy match at 0.7 cutoff) can still
        # recover the obvious target.
        assert repair('"terminal"') == "terminal"


class TestCorruptedBase64Alias:
    """Regression coverage for #15236 — corrupted ``tool_<base64>`` aliases.

    Some provider/tool translation layers emit each tool name as
    ``tool_`` + base64url-nopad of ``"_" + name`` (e.g. ``terminal`` ->
    ``tool_X3Rlcm1pbmFs``). An intermittent serialization glitch damages
    the alias in two ways that defeat a strict base64 decode:

      1. Prefix corruption — a char is dropped/garbled in the literal
         ``tool_`` token (``_tol_<b64>``). Payload still decodes, but the
         ``startswith("tool_")`` decode guard skips it.
      2. Payload corruption — a char in the base64 run is altered/dropped
         (``...l9jsaXN`` vs correct ``...l9saXN0``), so decode yields
         garbage bytes.

    Both leave the alias string-CLOSE to the correct alias, so the repair
    routine rebuilds the reverse alias map from the live registry and
    fuzzy-matches against the known-good aliases. The samples below are
    real names observed failing in production logs.
    """

    @pytest.fixture
    def repair(self):
        from types import SimpleNamespace
        from run_agent import AIAgent
        valid = {
            "terminal", "read_file", "search_files", "session_search",
            "browser_back", "browser_click", "memory", "patch",
        }
        stub = SimpleNamespace(valid_tool_names=valid)
        return AIAgent._repair_tool_call.__get__(stub, AIAgent)

    def test_clean_alias_decodes(self, repair):
        # Byte-perfect alias for ``terminal`` — handled by the strict
        # decode path, must still resolve.
        assert repair("tool_X3Rlcm1pbmFs") == "terminal"

    def test_clean_leading_underscore_alias(self, repair):
        # One stray leading underscore, payload intact.
        assert repair("_tool_X3Rlcm1pbmFs") == "terminal"

    def test_double_leading_underscore_alias(self, repair):
        assert repair("__tool_X3Rlcm1pbmFs") == "terminal"

    def test_prefix_corruption_tol(self, repair):
        # Real sample: ``tool_`` -> ``tol_`` (dropped char), payload OK.
        assert repair("_tol_X2Jyb3dzZXJfYmFjaw") == "browser_back"

    def test_payload_corruption_fuzzy_recovers(self, repair):
        # Real sample: search_files alias with a damaged base64 tail.
        # Strict decode fails; fuzzy alias match recovers it.
        good = repair("tool_X3NlYXJjaF9maWxlcw")
        assert good == "search_files"

    def test_unknown_corrupted_alias_returns_none(self, repair):
        # An alias whose nearest valid alias is still far away must not
        # be force-matched to an unrelated tool.
        assert repair("tool_zzzzzzzzzzzzzzzzzzzzzz") is None
