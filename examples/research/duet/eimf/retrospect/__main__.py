"""Direct entry to the same sealed historical EIMF readers."""
from argparse import ArgumentParser

from ..records import encode
from . import configure, run


def main():
    parser = ArgumentParser(description=__doc__)
    configure(parser)
    try:
        result = run(parser.parse_args())
        print(encode(result).decode('ascii'))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
