# Compatibility

Which Hermes and Python versions each ColonyMind release qualifies. ColonyMind attaches to stock, unpatched Hermes
through its plugin and memory-provider interfaces; the sidecar (`colonymind`) and the adapter (`colonymind-hermes`)
are released together with the same version.

| ColonyMind | Installer's Hermes range (`hermes-agent`) | Python environments | Qualification |
|---|---|---|---|
| 1.2.x | `>=0.21.3,<0.24` or `==1.1.0` or `==1.1.1` | Sidecar: 3.11, 3.12, 3.13; Hermes: 3.14 from 0.21.7 | Install and first loop on 0.21.3, 0.23.1, 1.1.0 and 1.1.1. Container on 0.21.3. Adapter suite on 0.21.7, 0.23.1, 1.1.0 and 1.1.1. |
| 1.1.x | `>=0.21.3, <0.24` | Sidecar: 3.11, 3.12, 3.13; Hermes: 3.14 from 0.21.7 | Install and first loop: Hermes 0.21.3 from source, Hermes 0.23.1 from Hermes' installer. Container: Hermes 0.21.3. Adapter suite: Hermes 0.21.7 and Hermes 0.23.1. |
| 1.0.x | `>=0.21.3, <0.24` | Sidecar: 3.11, 3.12, 3.13; Hermes: 3.14 from 0.21.7 | Install and first loop: Hermes 0.21.3 from source, Hermes 0.23.1 from Hermes' installer. Container: Hermes 0.21.3. Adapter suite: Hermes 0.21.7 and Hermes 0.23.1. |

3.12 is the recommended sidecar Python: the install guide picks it, and the release artifacts are built and checked on it.

Hermes 0.21.3 is the oldest supported host for installation, the first loop and the container, qualified on
Python 3.11 to 3.13. The session archive requires Hermes 0.21.7 or newer; its second-interpreter tests use Python
3.14. The installer and standalone adapter jobs cover Hermes 0.23.1, 1.1.0 and 1.1.1.

The [official installer matrix](https://github.com/Aevonix/ColonyMind/actions/runs/51647146285)
passed on both 1.1.0 and 0.23.1 with the 1.2.0 wheels. It uses a scripted local model for recall and
the first task loop. On Python 3.14.6, the standalone adapter suite passed 1,799 tests on each of
Hermes 0.21.7, 0.23.1 and 1.1.0. On each host 160 tests required other components and were skipped,
and one latency check had a documented expected failure.

Hermes 0.23.1 has one vault tool, `browser_vault`, with the fill as one of its actions; Hermes 0.21.7 has five,
`browser_vault_fill` among them. The mind reads the one tool as the older tool of its action, so a vault call has
the same effect, the same deny entry and the same grant name on both, and the owner's yes to a payment fill
reaches Hermes' own consent on both.

From Hermes 0.21.7 on, a stock install is complete only on Python 3.14 because its dependencies carry interpreter
markers. Hermes and its adapter then live in a Python 3.14 environment, and the sidecar lives in a separate
Python 3.11 to 3.13 environment.
The hosted adapter checks also install that Hermes on Python 3.11 to 3.13 with
those dependency markers lifted. That is a test setup, not the way a user installs Hermes.

## Installing a supported Hermes

Three ways are checked; the [install guide](INSTALL.md#install) has the commands.

- **Hermes' installer** pinned with `--branch v1.1.1`, `--branch v1.1.0` or `--branch v0.23.1`. Keep `uv` on `PATH` to install
  the adapter in the managed environment. The CI matrix checks install, two upgrades, doctor, uninstall,
  recall across two sessions, the first closed loop and the demo against one Hermes home per release.
- **Hermes 0.22.7 with Hermes' installer** (`--branch v0.22.7`) and `uv` on `PATH`. This way is not part of the
  hosted checks: it was run once in a container for this release, in the same way and with the same result (all
  four steps passed, the first closed loop with 28 of its 28 checks).
- **Hermes 0.21.3 from source with pip**, in a virtual environment. The hosted fresh-install, first-loop and
  container checks install Hermes this way on every change.

Hermes 0.24 is outside the range and is refused.

Hermes' installer gives every Hermes home its own environment. The adapter is installed once per Hermes home, by
`colonymind init --hermes-home <home>`; `colonymind doctor` names a home that is configured without it.

## What the ranges mean

- **Hermes.** `colonymind init` refuses a Hermes outside the release's range, and `colonymind doctor` reports it as a
  failed check. This installer range is not evidence that every version or feature inside it was qualified;
  the qualifications and the session archive's higher floor are stated above.
  The plugin manifest can express only one interval. Its bounds include both supported lines.
  The installer and doctor enforce the narrower selection in the table.
- **Version identification.** [Hermes 1.1.0](https://github.com/NousResearch/hermes-agent/releases/tag/v1.1.0)
  and [Hermes 1.1.1](https://github.com/NousResearch/hermes-agent/releases/tag/v1.1.1) both report
  `1.0.6` in their Python metadata and have identical `pyproject.toml` files. Keep the install stamp
  and the original checkout intact. For a managed installation, `installs/<id>/inputs/.project-root`
  identifies that checkout. The source check recognizes the release commits `064c0c9d` and `4f198968`.
  An export without Git must retain the matching `pyproject.toml` and `hermes_cli/config_defaults.py`.
  Bare `1.0.6` is insufficient. Metadata `0.0.0` requires a valid stamp. The same check runs for
  `init`, `upgrade` and `doctor`. Local versions such as `0.22.2+local.example` use the base release.
- **Python.** The sidecar accepts Python 3.11 to 3.13 and the adapter accepts Python 3.11 to 3.14
  (`requires-python`). Install the adapter into Hermes' own environment.

## Checking your install

An unsupported host fails the installer check before any changes. To check the detected version, run

    colonymind doctor

It reports the Hermes version it found against the supported range, whether the adapter in Hermes' environment
matches the sidecar's version, and `pip check` there: clean, a warning for a conflict among Hermes' own packages,
or a failure for one that involves the adapter.

## How this is kept true

- Every change runs the sidecar suite and a fresh install of Hermes 0.21.3 (install, upgrade twice, uninstall) on Python 3.11 to
  3.13. Adapter tests use Hermes 0.21.7, including the marker adjustment described above on those interpreters.
- CI sets up Hermes 0.23.1, 1.1.0 and 1.1.1 with Hermes' own installer and runs the install checks, recall across
  two sessions, the first closed loop and the demo against it, with the sidecar on Python 3.12.
- CI also runs the adapter tests against Hermes 0.23.1, 1.1.0 and 1.1.1 on Python 3.14, without the sidecar, and
  accounts for every skip.
- A daily job runs the adapter tests against the latest published Hermes release.
- A second daily job runs the adapter tests against Hermes' development branch. It only warns: it shows a change
  coming in a future Hermes release early, and blocks nothing.
