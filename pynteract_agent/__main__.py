import asyncio

from .agent import Py


async def amain() -> int:
    async with Py() as py:
        return await py.interact()


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
