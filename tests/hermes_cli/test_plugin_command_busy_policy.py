"""Busy-policy contract for plugin slash-command registration."""

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


def test_plugin_command_busy_policy_defaults_reject_and_requires_explicit_dispatch():
    manager = PluginManager()
    context = PluginContext(
        PluginManifest(name="busy-policy-plugin", key="busy-policy-plugin", source="user"),
        manager,
    )

    context.register_command("legacy", lambda raw: raw)
    context.register_command(
        "safe-busy",
        lambda raw: raw,
        busy_policy="dispatch",
    )
    context.register_command(
        "invalid-busy",
        lambda raw: raw,
        busy_policy="interrupt_then_dispatch",
    )

    assert manager._plugin_commands["legacy"]["busy_policy"] == "reject"
    assert manager._plugin_commands["safe-busy"]["busy_policy"] == "dispatch"
    assert manager._plugin_commands["invalid-busy"]["busy_policy"] == "reject"
