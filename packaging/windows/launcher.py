"""Double-click project wizard; arguments go to the unmodified RADAR CLI."""

from datetime import datetime
from pathlib import Path
import sys

from radar.__main__ import main
from radar.version import __version__


def ask(label: str, default: str) -> str:
    return input(f"{label} [{default}]: ").strip().replace(",", ".") or default


def choose(label: str, options: tuple[str, ...]) -> str:
    while (value := ask(label, options[0])) not in options:
        print("Выберите:", ", ".join(options))
    return value


def new_project(folder: Path) -> int:
    print(f"RADAR {__version__}  |  Спектры на орбите и за алюминиевой защитой")
    print("Enter — принять значение в скобках. Расчёт выполняется локально.\n")
    model = choose("ЕРПЗ: 1 — AE9/AP9 быстро, 2 — AE8/AP8, 3 — AE9/AP9 подробно", ("1", "2", "3"))
    mode = choose("Величина: 1 — флюенс за САС, 2 — максимальный поток в секунду", ("1", "2"))
    project = str(folder / "input.json")
    result = str(folder / "result.json")
    args = [
        "init", project, "--erb-model", "AE8/AP8" if model == "2" else "AE9/AP9",
        "--assessment-mode", "cumulative" if mode == "1" else "peak",
    ]
    if model == "3":
        args.append("--irene-full-mission")
    for option, label, default in (
        ("--perigee-km", "Высота перигея, км", "400"),
        ("--apogee-km", "Высота апогея, км", "400"),
        ("--inclination-deg", "Наклонение, °", "51.6"),
        ("--argument-of-perigee-deg", "Аргумент перигея, °", "0"),
        ("--launch-year", "Год старта", "2026"),
        ("--lifetime-years", "САС, целых лет", "5"),
        ("--kp", "Индекс Kp, целое 0–9", "3"),
        ("--sep-exceedance-probability", "Вероятность превышения потока СКЛ", "0.1"),
    ):
        args.extend([option, ask(label, default)])
    depths = ask("Толщины Al в г/см² через пробел", "0.01 0.1 0.3 0.5 1 3 5 7 10")
    for depth in depths.split():
        args.extend(["--shield-thickness", depth])
    folder.mkdir(parents=True)
    print(f"\nПроект: {folder}")
    status = main(args)
    if status or choose("1 — начать расчёт, 2 — только сохранить входные данные", ("1", "2")) == "2":
        return status
    print("Идёт расчёт. Не закрывайте окно.", flush=True)
    status = main(["run", project, "--output", result])
    if not status:
        status = main(["verify", result])
    if not status:
        status = main(["show", result, "--spectral-coverage", "--tsv", str(folder / "coverage.tsv")])
    print(f"\nПапка проекта: {folder}")
    return status


def start() -> int:
    if len(sys.argv) > 1:
        return main(sys.argv[1:])
    projects = Path(__file__).resolve().parents[1] / "Projects"
    try:
        try:
            return new_project(projects / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f"))
        except OSError as exc:
            print(f"Ошибка при работе с файлами: {exc}")
            return 1
        finally:
            input("\nEnter — закрыть окно.")
    except (EOFError, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    sys.exit(start())
