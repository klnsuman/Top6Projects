"""Make `--agent governed_react` work in tau2's worker subprocesses too.

`make setup` drops a one-line .pth file into the venv that imports this module at interpreter start.
It costs nothing until tau2's registry is imported: only then do we register our agent factory.
(Released benchmark runs execute in `python -m tau2.runner.worker` processes, where a registration
done in the parent process would not exist.)
"""
import importlib.abc
import sys

TARGET = "tau2.registry"


class _AfterImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        import importlib.util
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            try:
                from govagent.tau2_plugin import register
                register()
            except Exception as e:  # never break tau2 because of the plugin
                print(f"[govagent] plugin registration failed: {e}", file=sys.stderr)

        spec.loader.exec_module = exec_module
        return spec


if TARGET not in sys.modules and not any(isinstance(f, _AfterImport) for f in sys.meta_path):
    sys.meta_path.insert(0, _AfterImport())
