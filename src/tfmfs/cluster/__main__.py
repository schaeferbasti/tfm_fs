import sys

USAGE = "usage: python -m tfmfs.cluster {run,script,lists,check-reproduction} [options]  (-h after a command for help)"


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        sys.exit(0 if len(sys.argv) >= 2 else 2)
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        from tfmfs.cluster.runner import main as run
    elif cmd == "script":
        from tfmfs.cluster.scripts import main as run
    elif cmd == "lists":
        from tfmfs.cluster.scripts import write_lists

        def run(argv):
            import argparse

            ap = argparse.ArgumentParser(prog="python -m tfmfs.cluster lists")
            ap.add_argument("--ext", action="store_true", help="the extension lists (PACE / Kumo)")
            ap.add_argument("--exp", nargs="+", help="only these experiments")
            ap.add_argument("--force", action="store_true", help="overwrite existing (frozen) lists")
            a = ap.parse_args(argv)
            write_lists(ext=a.ext, only=a.exp, force=a.force)
    elif cmd == "check-reproduction":
        from tfmfs.cluster.reproduction import main as run
    else:
        sys.exit(f"unknown command {cmd!r}\n{USAGE}")
    run(argv)


main()
