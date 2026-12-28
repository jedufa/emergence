import argparse
import json

from . import check


def main():
    parser = argparse.ArgumentParser(description='Read-only audit of a completed causal birth pilot.')
    parser.add_argument('root')
    args = parser.parse_args()
    try:
        result = check(args.root)
    except ValueError as exc:
        parser.exit(1,f'audit failed: {exc}\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
