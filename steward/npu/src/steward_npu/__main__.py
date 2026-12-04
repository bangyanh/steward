"""Explicit opt-in wrapper around the unchanged Steward command line."""

import argparse
import os
import runpy


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--scenario")
    options, _ = parser.parse_known_args()
    inventory = options.scenario == "inventory"
    if inventory:
        os.environ["STEWARD_ASSEMBLY_PROFILE"] = "off"
    if os.environ.get("STEWARD_RENDER_BACKEND") == "npu_tex":
        from .renderer_tex.__main__ import main as run_tex

        return run_tex()
    if not inventory and os.environ.get("STEWARD_ASSEMBLY_PROFILE") != "toy":
        raise SystemExit("Select --scenario inventory or STEWARD_ASSEMBLY_PROFILE=toy")
    os.environ["STEWARD_RENDER_BACKEND"] = "npu_dynamic"
    os.environ.setdefault("STEWARD_NPU_MATCH_A800_DEPTH", "1")
    from .renderer.dynamic_renderer import install

    install(inventory=inventory)
    runpy.run_module("steward.cli", run_name="__main__")


if __name__ == "__main__":
    main()
