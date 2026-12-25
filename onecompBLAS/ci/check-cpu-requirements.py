import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


with open(sys.argv[1], "rb") as manifest:
    project = tomllib.load(manifest)["project"]

cpu_packages = {
    "accelerate", "datasets", "hydra-core", "lm-eval", "ortools", "primefac", "pytest",
    "scipy", "torch", "torchaudio", "torchvision", "transformers", "vllm",
}
groups = {"": project["dependencies"]}
for extra in ("cpu", "vllm", "dev"):
    groups[extra] = project["optional-dependencies"][extra]

errors = []
for extra, dependencies in groups.items():
    for dependency in dependencies:
        requirement = Requirement(dependency)
        if canonicalize_name(requirement.name) not in cpu_packages:
            continue
        if requirement.marker and not requirement.marker.evaluate({"extra": extra}):
            continue
        try:
            installed = version(requirement.name)
        except PackageNotFoundError:
            installed = None
        if installed is None or not requirement.specifier.contains(installed):
            errors.append(f"{requirement.name}: installed={installed or 'missing'}, "
                          f"required={requirement.specifier or 'any version'}")
if errors:
    sys.exit("CPU integration requirements mismatch:\n" + "\n".join(errors))