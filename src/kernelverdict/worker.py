from .cli import execute, parser

if __name__ == "__main__":
    execute(parser().parse_args())
