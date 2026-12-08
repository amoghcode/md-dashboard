import platform
import subprocess

import environment as env
from home_tab import package_sections


def fake_run(returncode, stdout=""):
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode, stdout, "")
    return run


def by_name(checks):
    return {c.name: c for c in checks}


def test_all_tools_present(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    checks = by_name(env.system_tool_checks(
        run=fake_run(0, "pip 25.0 from /x/site-packages/pip (python 3.12)"),
        which=lambda name: f"/usr/bin/{name}", reachable=lambda host: True, is_root=False))
    assert [checks[n].status for n in ("pip", "apt-get", "sudo", "Internet")] == ["ready"] * 4
    assert checks["pip"].detail == "pip 25.0"
    assert "Python packages" in checks["Internet"].detail


def test_missing_tools_are_reported_with_advice(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    checks = by_name(env.system_tool_checks(
        run=fake_run(1), which=lambda name: None,
        reachable=lambda host: host == "pypi.org", is_root=False))
    assert checks["pip"].status == "missing" and "python3-pip" in checks["pip"].recommendation
    assert checks["apt-get"].status == "missing"
    assert checks["sudo"].status == "missing"
    assert checks["Internet"].status == "missing"
    assert "ftp.gromacs.org" in checks["Internet"].detail and "pypi.org" not in checks["Internet"].detail


def test_root_needs_no_sudo(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    checks = by_name(env.system_tool_checks(
        run=fake_run(0, "pip 25.0"), which=lambda name: None if name == "sudo" else "/usr/bin/apt-get",
        reachable=lambda host: True, is_root=True))
    assert checks["sudo"].status == "ready" and checks["sudo"].detail == "running as root"


def test_pip_that_cannot_start_counts_as_missing(monkeypatch):
    def broken(cmd, **kwargs):
        raise OSError("no python")
    checks = by_name(env.system_tool_checks(run=broken, which=lambda n: None, reachable=lambda h: True))
    assert checks["pip"].status == "missing"


def test_home_lists_system_tools_first():
    tools = (env.EnvironmentCheck("pip", "ready", "pip 25.0"),)
    report = env.EnvironmentReport(
        operating_system="Linux", python_version="3.12", python_executable="python",
        python_check=env.EnvironmentCheck("Python", "ready", ""), required_packages=(),
        development_packages=(), optional_packages=(),
        gromacs_check=env.EnvironmentCheck("GROMACS", "missing", ""), installation=None,
        configured_command=None, config_path="x", gmxlib=None, gmxdata=None, wsl_check=None,
        system_tools=tools)
    assert package_sections(report)[0] == ("System tools", tools)
